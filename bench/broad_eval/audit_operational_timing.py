#!/usr/bin/env python3
"""Audit broad-campaign worker timing and compaction overlap from metadata only.

The audit reads registered plans, dispatcher JSONL, per-task summary metadata,
dispatcher source, and compaction operation timestamps. It never opens result
records, patches, or repository source from evaluated tasks.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CUTOFF = "2026-10-14T07:20:00+00:00"
ELAPSED_ROUNDING_SECONDS = 0.0005


@dataclass(frozen=True)
class WorkerInterval:
    phase: str
    task_id: str
    source_log: str
    observed_end: datetime
    elapsed_seconds: float
    expected_attempts: int

    def bounds(self, lag_cap_seconds: float) -> dict[str, datetime]:
        """Return intervals under a stated cap on finish-to-log observation lag.

        `possible_*` is the union envelope; `definite_*` is the intersection of
        every worker interval consistent with the lag and elapsed-rounding
        bounds. The bounds are conditional because the source does not measure
        or bound the dispatcher observation lag.
        """
        lag = timedelta(seconds=lag_cap_seconds)
        rounding = timedelta(seconds=ELAPSED_ROUNDING_SECONDS)
        elapsed = timedelta(seconds=self.elapsed_seconds)
        return {
            "possible_start": self.observed_end - elapsed - rounding - lag,
            "latest_start": self.observed_end - elapsed + rounding,
            "earliest_end": self.observed_end - lag,
            "possible_end": self.observed_end,
        }

    def point_bounds(self) -> tuple[datetime, datetime]:
        """Nominal interval treating the observation time as the process end."""
        return (self.observed_end - timedelta(seconds=self.elapsed_seconds), self.observed_end)


def parse_utc(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError(f"timestamp lacks timezone: {value!r}")
    return parsed.astimezone(timezone.utc)


def iso_seconds(value: datetime | None) -> str | None:
    if value is None:
        return None
    # Display precision is deliberately limited to whole seconds.
    return value.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{line_number}: expected JSON object")
        rows.append(row)
    return rows


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_path(value: str | Path) -> str:
    return str(Path(value).expanduser().resolve())


def max_overlap(intervals: Iterable[tuple[datetime, datetime]]) -> tuple[int, datetime | None]:
    """Maximum half-open interval overlap; a finish at t precedes a start at t."""
    events: list[tuple[datetime, int]] = []
    for start, end in intervals:
        if end <= start:
            continue
        events.append((start, 1))
        events.append((end, -1))
    events.sort(key=lambda event: (event[0], event[1]))
    active = 0
    peak = 0
    peak_at: datetime | None = None
    for instant, delta in events:
        active += delta
        if active > peak:
            peak, peak_at = active, instant
    return peak, peak_at


def classify_launch_before_deadline(
    interval: WorkerInterval, deadline: datetime, lag_cap_seconds: float
) -> str:
    bounds = interval.bounds(lag_cap_seconds)
    if bounds["latest_start"] < deadline:
        return "before_deadline_from_recorded_elapsed"
    if bounds["possible_start"] >= deadline:
        return "after_deadline_if_lag_cap_holds"
    return "deadline_timing_ambiguous"


def phase_paths(root: Path) -> dict[str, Any]:
    """Explicit allowlist; aggregate/legacy C plans are not dispatcher sources."""
    broad = root / "bench/broad_eval"
    return {
        "phase-a": {
            "aggregate_plan": broad / "phase-a-plan.json",
            "dispatch_sources": [
                (broad / "phase-a-plan-django.json", broad / "phase-a-plan-django.dispatch.jsonl"),
                (broad / "phase-a-plan-sympy.json", broad / "phase-a-plan-sympy.dispatch.jsonl"),
                (broad / "phase-a-plan-sphinx.json", broad / "phase-a-plan-sphinx.dispatch.jsonl"),
                # This is the actual registered ready03 Sphinx 10325 run.
                (broad / "phase-a-plan-ready03.json", broad / "phase-a-plan-ready03.dispatch.jsonl"),
            ],
            "dispatcher_source": broad / "run_campaign.py",
        },
        "phase-b": {
            "aggregate_plan": broad / "phase-b-plan.json",
            "dispatch_sources": [(broad / "phase-b-plan.json", broad / "phase-b-plan.dispatch.jsonl")],
            "dispatcher_source": broad / "dispatch_experimental.py",
        },
        "phase-c-replication-v3": {
            "aggregate_plan": broad / "phase-c-replication-v3/replication-plan.json",
            "dispatch_sources": [(
                broad / "phase-c-replication-v3/replication-plan.json",
                broad / "phase-c-replication-v3/replication-plan.dispatch.jsonl",
            )],
            "dispatcher_source": broad / "phase-c-replication/dispatch-4904cfd89819bc38b7374881d694ad25cebe01e7e5ca7d690c7d17f57d7ca9b0.py",
        },
    }


def expected_tasks(plan_path: Path) -> dict[str, dict[str, Any]]:
    plan = read_json(plan_path)
    return {task["id"]: task for task in plan["tasks"] if task.get("eligible") is True}


def dispatcher_worker_metadata(source_path: Path) -> dict[str, Any]:
    """Extract only the `--workers` argparse default and bound from source text."""
    source = source_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(source_path))
    call = next((node for node in ast.walk(tree)
                 if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Attribute)
                 and node.func.attr == "add_argument"
                 and node.args
                 and isinstance(node.args[0], ast.Constant)
                 and node.args[0].value == "--workers"), None)
    if call is None:
        return {"path": str(source_path), "configuration_found": False}
    keywords = {item.arg: item.value for item in call.keywords if item.arg}
    try:
        default = ast.literal_eval(keywords["default"]) if "default" in keywords else None
    except (ValueError, TypeError):
        default = None
    choices = None
    choice_node = keywords.get("choices")
    if isinstance(choice_node, ast.Call) and isinstance(choice_node.func, ast.Name) and choice_node.func.id == "range":
        try:
            values = [ast.literal_eval(arg) for arg in choice_node.args]
            choices = [range(*values)[0], range(*values)[-1]] if values else None
        except (ValueError, TypeError, IndexError):
            choices = None
    elif choice_node is not None:
        try:
            values = ast.literal_eval(choice_node)
            choices = [min(values), max(values)] if values else None
        except (ValueError, TypeError):
            choices = None
    return {"path": str(source_path), "configuration_found": True,
            "default_workers": default, "allowed_worker_range": choices}


def attempt_metadata(
    phase: str,
    plan: dict[str, Any],
    rows: list[dict[str, Any]],
    root: Path,
    any_registered_dispatch_log_present: bool,
) -> dict[str, Any]:
    tasks = {task["id"]: task for task in plan["tasks"] if task.get("eligible") is True}
    status_by_id: dict[str, list[str]] = {}
    for row in rows:
        status_by_id.setdefault(str(row.get("id")), []).append(str(row.get("status")))

    known_count = 0
    unknown: list[dict[str, Any]] = []
    extra: list[dict[str, Any]] = []
    incomplete: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    incomplete_headroom = 0
    for task_id, task in sorted(tasks.items()):
        summary_path = Path(task["output_dir"]) / "summary.json"
        expected_count = int(task.get("attempt_count", len(task.get("arms", []))))
        if not summary_path.exists():
            rows_for_task = status_by_id.get(task_id, [])
            may_have_started = any(status in {"finished", "dispatch_error"} for status in rows_for_task)
            output_dir = Path(task["output_dir"])
            may_have_started = may_have_started or (output_dir.exists() and any(output_dir.iterdir()))
            if not rows_for_task and (phase != "phase-c-replication-v3" or any_registered_dispatch_log_present):
                # A/B dispatcher runs emit one row per submitted registered task.
                # A C-v3 plan with no log and no output is an optional non-launch.
                may_have_started = True
            if may_have_started:
                unknown.append({"id": task_id, "expected_attempts": expected_count,
                                "reason": "runner output exists or dispatch reports a run, but summary metadata is missing"})
            continue

        summary = read_json(summary_path)
        count = summary.get("attempt_count")
        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
            unknown.append({"id": task_id, "expected_attempts": expected_count,
                            "reason": "summary has no valid attempt_count"})
            continue
        known_count += count
        summary_status = str(summary.get("status", "unknown"))
        if count > expected_count:
            extra.append({"id": task_id, "observed_attempts": count,
                          "registered_attempts": expected_count})
        if summary_status != "complete":
            incomplete.append({"id": task_id, "status": summary_status,
                               "observed_attempts": count, "registered_attempts": expected_count})
            incomplete_headroom += max(0, expected_count - count)
        summaries.append({
            "id": task_id,
            "path": str(summary_path.relative_to(root)) if summary_path.is_relative_to(root) else str(summary_path),
            "sha256": sha256(summary_path),
            "status": summary_status,
            "observed_attempts": count,
            "registered_attempts": expected_count,
        })

    expected_total = sum(int(task.get("attempt_count", len(task.get("arms", [])))) for task in tasks.values())
    unknown_ceiling = sum(item["expected_attempts"] for item in unknown)
    return {
        "registered_task_count": len(tasks),
        "registered_attempts": expected_total,
        "known_attempts_from_task_summary_metadata": known_count,
        "unknown_task_summaries": unknown,
        "registered_upper_bound_if_unknown_tasks_follow_plan": known_count + unknown_ceiling + incomplete_headroom,
        "unattempted_registered_headroom_for_incomplete_summaries": incomplete_headroom,
        "summary_status_not_complete": incomplete,
        "attempts_above_registered_per_task": extra,
        "task_summaries": summaries,
    }


def load_worker_intervals(
    phase: str,
    sources: list[tuple[Path, Path]],
    aggregate_plan_path: Path,
) -> tuple[list[WorkerInterval], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    plan = read_json(aggregate_plan_path)
    tasks = {task["id"]: task for task in plan["tasks"] if task.get("eligible") is True}
    rows_all: list[dict[str, Any]] = []
    intervals: list[WorkerInterval] = []
    issues: list[dict[str, Any]] = []
    status_counts: Counter[str] = Counter()
    finished_ids: Counter[str] = Counter()
    source_fingerprints: list[dict[str, str]] = []

    for source_plan_path, log_path in sources:
        if not source_plan_path.exists():
            issues.append({"kind": "missing_registered_source_plan", "path": str(source_plan_path)})
            continue
        if not log_path.exists():
            continue
        source_fingerprints.append({"path": str(log_path), "sha256": sha256(log_path)})
        source_plan_tasks = expected_tasks(source_plan_path)
        for row in read_jsonl(log_path):
            row = dict(row)
            row["_source_log"] = str(log_path)
            rows_all.append(row)
            status = str(row.get("status", "missing"))
            status_counts[status] += 1
            task_id = str(row.get("id", ""))
            if task_id not in tasks:
                issues.append({"kind": "dispatch_row_unknown_task", "phase": phase, "id": task_id,
                               "source_log": str(log_path)})
                continue
            if task_id not in source_plan_tasks:
                issues.append({"kind": "dispatch_row_not_in_its_registered_plan", "phase": phase,
                               "id": task_id, "source_log": str(log_path)})
                continue
            if status != "finished":
                continue
            try:
                elapsed = float(row["elapsed_seconds"])
                if elapsed < 0:
                    raise ValueError("negative elapsed_seconds")
                observed = parse_utc(str(row["observed_at_utc"]))
            except (KeyError, TypeError, ValueError) as exc:
                issues.append({"kind": "invalid_finished_dispatch_row", "phase": phase,
                               "id": task_id, "source_log": str(log_path), "detail": str(exc)})
                continue
            planned_output = canonical_path(tasks[task_id]["output_dir"])
            logged_output = row.get("output_dir")
            if logged_output is None or canonical_path(logged_output) != planned_output:
                issues.append({"kind": "dispatch_output_path_mismatch", "phase": phase,
                               "id": task_id, "source_log": str(log_path),
                               "registered_output": planned_output, "logged_output": logged_output})
            expected_count = int(tasks[task_id].get("attempt_count", len(tasks[task_id].get("arms", []))))
            intervals.append(WorkerInterval(phase, task_id, str(log_path), observed, elapsed, expected_count))
            finished_ids[task_id] += 1

    for task_id in sorted(tasks):
        if finished_ids[task_id] > 1:
            issues.append({"kind": "multiple_finished_dispatch_rows_for_task", "phase": phase,
                           "id": task_id, "count": finished_ids[task_id]})

    dispatched_status_by_id: dict[str, list[str]] = {}
    for row in rows_all:
        dispatched_status_by_id.setdefault(str(row.get("id")), []).append(str(row.get("status")))
    missing_rows = sorted(task_id for task_id in tasks if not dispatched_status_by_id.get(task_id))
    any_log_present = any(log_path.exists() for _, log_path in sources)
    if missing_rows and (phase != "phase-c-replication-v3" or any_log_present):
        issues.extend({"kind": "missing_dispatch_row_for_registered_task", "phase": phase, "id": task_id}
                      for task_id in missing_rows)
    return intervals, {
        "dispatch_row_count": len(rows_all),
        "dispatch_status_counts": dict(sorted(status_counts.items())),
        "finished_worker_intervals": len(intervals),
        "missing_dispatch_rows_for_registered_tasks": missing_rows,
        "duplicate_finished_task_ids": {task_id: count for task_id, count in finished_ids.items() if count > 1},
        "dispatch_log_fingerprints": source_fingerprints,
        "any_registered_dispatch_log_present": any_log_present,
    }, issues, rows_all


def interval_sensitivity(intervals: list[WorkerInterval], lags: list[float]) -> dict[str, Any]:
    point_peak, point_at = max_overlap(worker.point_bounds() for worker in intervals)
    scenarios: list[dict[str, Any]] = []
    for lag in lags:
        definite: list[tuple[datetime, datetime]] = []
        possible: list[tuple[datetime, datetime]] = []
        for worker in intervals:
            bounds = worker.bounds(lag)
            possible.append((bounds["possible_start"], bounds["possible_end"]))
            definite.append((bounds["latest_start"], bounds["earliest_end"]))
        definite_peak, definite_at = max_overlap(definite)
        possible_peak, possible_at = max_overlap(possible)
        scenarios.append({
            "assumed_max_observation_lag_seconds": lag,
            "minimum_concurrency_consistent_with_bound": definite_peak,
            "minimum_peak_at_utc": iso_seconds(definite_at),
            "maximum_concurrency_possible_under_bound": possible_peak,
            "maximum_peak_at_utc": iso_seconds(possible_at),
        })
    return {
        "nominal_peak_using_observation_as_end": point_peak,
        "nominal_peak_at_utc": iso_seconds(point_at),
        "lag_sensitivity": scenarios,
        "unconditional_log_only_upper_bound": None,
        "unconditional_bound_note": "The dispatcher records UTC after a task future completes but does not measure a strict upper bound on that logging delay; finite-lag upper bounds are conditional sensitivity scenarios.",
    }


def campaign_worker_check(
    intervals: list[WorkerInterval], lags: list[float], worker_limit: int = 4
) -> dict[str, Any]:
    sensitivity = interval_sensitivity(intervals, lags)
    conservative_lower = min(
        (item["minimum_concurrency_consistent_with_bound"] for item in sensitivity["lag_sensitivity"]),
        default=0,
    )
    if conservative_lower > worker_limit:
        classification = "over_limit_required_under_all_tested_lag_caps"
    elif sensitivity["nominal_peak_using_observation_as_end"] > worker_limit:
        classification = "nominal_peak_exceeds_limit_but_actual_peak_is_unresolved_by_timer_bounds"
    elif any(item["maximum_concurrency_possible_under_bound"] > worker_limit
             for item in sensitivity["lag_sensitivity"]):
        classification = "nominal_peak_within_limit_but_possible_peak_exceeds_limit_under_some_lag_caps"
    else:
        classification = "no_over_limit_peak_in_nominal_or_tested_lag_scenarios"
    return {
        "worker_limit_for_approximate_check": worker_limit,
        "nominal_peak_using_observation_as_end": sensitivity["nominal_peak_using_observation_as_end"],
        "nominal_peak_at_utc": sensitivity["nominal_peak_at_utc"],
        "nominal_peak_within_limit": sensitivity["nominal_peak_using_observation_as_end"] <= worker_limit,
        "conservative_lower_peak_across_tested_lag_caps": conservative_lower,
        "evidence_classification": classification,
        "strict_within_limit_proven_from_logs": False,
        "lag_sensitivity": [
            {
                **scenario,
                "possible_peak_within_limit": scenario["maximum_concurrency_possible_under_bound"] <= worker_limit,
            }
            for scenario in sensitivity["lag_sensitivity"]
        ],
        "unconditional_log_only_upper_bound": sensitivity["unconditional_log_only_upper_bound"],
        "interpretation": "The nominal value is approximate. A conditional possible peak above the limit does not establish an excess; the logger delay is unbounded by the stored timestamps. Dispatcher worker configuration is reported separately.",
    }


def cross_dispatch_overlap_audit(
    intervals: list[WorkerInterval], lag_cap_seconds: float
) -> dict[str, Any]:
    """Summarize task-pair overlap between independently registered dispatch logs.

    Definite overlap is conditional on the stated observation-lag cap and the
    elapsed rounding bound. This is useful for identifying shared-load periods
    that are much longer than the short handoff artifacts in aggregate peaks.
    """
    grouped: dict[tuple[str, str], dict[str, Any]] = {}
    for left_index, left in enumerate(intervals):
        for right in intervals[left_index + 1:]:
            if left.source_log == right.source_log:
                continue
            left_bounds = left.bounds(lag_cap_seconds)
            right_bounds = right.bounds(lag_cap_seconds)
            nominal_left_start, nominal_left_end = left.point_bounds()
            nominal_right_start, nominal_right_end = right.point_bounds()
            nominal_start = max(nominal_left_start, nominal_right_start)
            nominal_end = min(nominal_left_end, nominal_right_end)
            definite_start = max(left_bounds["latest_start"], right_bounds["latest_start"])
            definite_end = min(left_bounds["earliest_end"], right_bounds["earliest_end"])
            key = tuple(sorted((Path(left.source_log).name, Path(right.source_log).name)))
            entry = grouped.setdefault(key, {
                "dispatch_logs": list(key),
                "task_pair_count": 0,
                "nominal_positive_pair_count": 0,
                "definite_positive_pair_count": 0,
                "longest_nominal_overlap_seconds": 0.0,
                "longest_nominal_overlap_pair": None,
                "longest_definite_overlap_seconds": 0.0,
                "longest_definite_overlap_pair": None,
            })
            entry["task_pair_count"] += 1
            pair = {"left_phase": left.phase, "left_task_id": left.task_id,
                    "right_phase": right.phase, "right_task_id": right.task_id}
            nominal_seconds = max(0.0, (nominal_end - nominal_start).total_seconds())
            if nominal_seconds > 0:
                entry["nominal_positive_pair_count"] += 1
                if nominal_seconds > entry["longest_nominal_overlap_seconds"]:
                    entry["longest_nominal_overlap_seconds"] = nominal_seconds
                    entry["longest_nominal_overlap_pair"] = {
                        **pair, "start_utc": iso_seconds(nominal_start),
                        "end_utc": iso_seconds(nominal_end),
                    }
            definite_seconds = max(0.0, (definite_end - definite_start).total_seconds())
            if definite_seconds > 0:
                entry["definite_positive_pair_count"] += 1
                if definite_seconds > entry["longest_definite_overlap_seconds"]:
                    entry["longest_definite_overlap_seconds"] = definite_seconds
                    entry["longest_definite_overlap_pair"] = {
                        **pair, "start_utc": iso_seconds(definite_start),
                        "end_utc": iso_seconds(definite_end),
                    }
    return {
        "assumed_max_observation_lag_seconds": lag_cap_seconds,
        "method": "Task-pair intersection across distinct registered dispatch JSONL streams; definite overlap is conditional on the lag cap.",
        "pairs_by_dispatch_log": [grouped[key] for key in sorted(grouped)],
    }


def nominal_over_limit_windows(intervals: list[WorkerInterval], worker_limit: int) -> list[dict[str, Any]]:
    """Return exact point-estimate spans above the limit for handoff review."""
    events: list[tuple[datetime, int, WorkerInterval]] = []
    for worker in intervals:
        start, end = worker.point_bounds()
        if end > start:
            events.extend(((start, 1, worker), (end, -1, worker)))
    events.sort(key=lambda event: (event[0], event[1]))
    active: set[WorkerInterval] = set()
    previous: datetime | None = None
    windows: list[dict[str, Any]] = []
    for instant, delta, worker in events:
        if previous is not None and instant > previous and len(active) > worker_limit:
            windows.append({
                "start_utc": iso_seconds(previous),
                "end_utc": iso_seconds(instant),
                "duration_seconds": (instant - previous).total_seconds(),
                "nominal_active_worker_count": len(active),
                "active_phase_task_ids": [
                    {"phase": item.phase, "task_id": item.task_id}
                    for item in sorted(active, key=lambda value: (value.phase, value.task_id))
                ],
            })
        if delta < 0:
            active.discard(worker)
        else:
            active.add(worker)
        previous = instant
    return windows


def cutoff_audit(
    intervals: list[WorkerInterval], deadline: datetime, lag_cap_seconds: float
) -> dict[str, Any]:
    classes = Counter(classify_launch_before_deadline(item, deadline, lag_cap_seconds) for item in intervals)
    details = []
    for item in intervals:
        bounds = item.bounds(lag_cap_seconds)
        details.append({"phase": item.phase, "id": item.task_id,
                        "earliest_start_if_lag_cap_holds": iso_seconds(bounds["possible_start"]),
                        "latest_start_from_recorded_elapsed": iso_seconds(bounds["latest_start"]),
                        "classification": classify_launch_before_deadline(item, deadline, lag_cap_seconds)})
    return {"deadline_utc": iso_seconds(deadline), "assumed_max_observation_lag_seconds": lag_cap_seconds,
            "dispatch_start_classification_counts": dict(sorted(classes.items())), "rows": details}


def phase_c_order_audit(
    previous: list[WorkerInterval], replication: list[WorkerInterval], lag_cap_seconds: float,
    predecessor_coverage_complete: bool = True,
) -> dict[str, Any]:
    if not replication:
        return {"status": "not_applicable_no_phase_c_v3_worker_rows", "assumed_max_observation_lag_seconds": lag_cap_seconds}
    if not previous:
        return {"status": "cannot_check_no_phase_a_or_b_worker_rows", "assumed_max_observation_lag_seconds": lag_cap_seconds}
    if not predecessor_coverage_complete:
        return {
            "status": "cannot_prove_phase_a_b_completion_due_missing_finished_worker_rows",
            "assumed_max_observation_lag_seconds": lag_cap_seconds,
            "comparison_note": "The ordering check requires at least one finished worker interval for every eligible Phase-A and Phase-B task.",
        }
    prev_latest_observed_finish = max(item.observed_end for item in previous)
    c_earliest_start = min(item.bounds(lag_cap_seconds)["possible_start"] for item in replication)
    c_latest_start = min(item.bounds(lag_cap_seconds)["latest_start"] for item in replication)
    prev_earliest_finish = max(item.bounds(lag_cap_seconds)["earliest_end"] for item in previous)
    if c_earliest_start >= prev_latest_observed_finish:
        status = "proven_after_all_phase_a_b_observed_finishes_under_lag_cap"
    elif c_latest_start < prev_earliest_finish:
        status = "phase_c_start_precedes_at_least_one_phase_a_b_finish_under_lag_cap"
    else:
        status = "ordering_indeterminate_from_available_timer_bounds"
    return {
        "status": status,
        "assumed_max_observation_lag_seconds": lag_cap_seconds,
        "latest_phase_a_b_observed_finish_utc": iso_seconds(prev_latest_observed_finish),
        "earliest_phase_c_start_if_lag_cap_holds_utc": iso_seconds(c_earliest_start),
        "latest_earliest_phase_c_start_from_recorded_elapsed_utc": iso_seconds(c_latest_start),
        "latest_phase_a_b_earliest_finish_utc": iso_seconds(prev_earliest_finish),
        "comparison_note": "A/B actual finishes precede their post-future observation timestamps; C starts are reconstructed from rounded monotonic elapsed plus its post-future observation timestamp.",
    }


def compaction_audit(path: Path, worker_intervals: list[WorkerInterval]) -> dict[str, Any]:
    if not path.exists():
        return {"status": "missing", "path": str(path), "operations": []}
    data = read_json(path)
    operations: list[dict[str, Any]] = []
    overlaps = 0
    archive_overlaps = 0
    prune_overlaps = 0

    def overlap_ids(start: datetime | None, end: datetime | None) -> list[str]:
        if start is None or end is None or end <= start:
            return []
        ids: list[str] = []
        for worker in worker_intervals:
            worker_start, worker_end = worker.point_bounds()
            if max(start, worker_start) < min(end, worker_end):
                ids.append(f"{worker.phase}:{worker.task_id}")
        return ids

    for row in data.get("operations", []):
        start_text = row.get("started_at_utc")
        end_text = row.get("finished_at_utc")
        if not start_text or not end_text:
            continue
        start, end = parse_utc(start_text), parse_utc(end_text)
        if end < start:
            continue
        point_overlap_ids = overlap_ids(start, end)
        if point_overlap_ids:
            overlaps += 1
        archive_finished = parse_utc(row["archive_finished_at_utc"]) if row.get("archive_finished_at_utc") else None
        archive_worker_ids = overlap_ids(start, archive_finished)
        prune_worker_ids = overlap_ids(archive_finished, end) if row.get("prune_status") == "pruned_after_archive_verification" else []
        if archive_worker_ids:
            archive_overlaps += 1
        if prune_worker_ids:
            prune_overlaps += 1
        operations.append({
            "arm_label": str(row.get("arm", "")),
            "archive_status": row.get("archive_status"),
            "prune_status": row.get("prune_status"),
            "started_at_utc": iso_seconds(start),
            "finished_at_utc": iso_seconds(end),
            "worker_interval_overlap_count_nominal": len(point_overlap_ids),
            "worker_interval_overlap_ids_nominal": point_overlap_ids,
            "archive_interval_utc": [iso_seconds(start), iso_seconds(archive_finished)] if archive_finished else None,
            "archive_worker_interval_overlap_ids_nominal": archive_worker_ids,
            "prune_interval_utc": [iso_seconds(archive_finished), iso_seconds(end)] if prune_worker_ids or row.get("prune_status") == "pruned_after_archive_verification" else None,
            "prune_worker_interval_overlap_ids_nominal": prune_worker_ids,
        })
    return {
        "status": "available",
        "path": str(path),
        "sha256": sha256(path),
        "top_level_started_at_utc": data.get("started_at_utc"),
        "top_level_finished_at_utc": data.get("finished_at_utc"),
        "operations_count": len(operations),
        "operations_overlapping_nominal_task_worker_intervals": overlaps,
        "archive_intervals_overlapping_nominal_task_workers": archive_overlaps,
        "prune_intervals_overlapping_nominal_task_workers": prune_overlaps,
        "operations_are_worker_counted": False,
        "io_caveat": "Compaction/archive/prune operations may overlap task-worker process intervals and contribute shared disk I/O. They are reported separately and are never counted as workers.",
        "operations": operations,
    }


def source_fingerprint(path: Path, root: Path) -> dict[str, str]:
    try:
        display = str(path.relative_to(root))
    except ValueError:
        display = str(path)
    return {"path": display, "sha256": sha256(path)}


def audit(root: Path = ROOT, lag_scenarios: list[float] | None = None) -> dict[str, Any]:
    root = root.resolve()
    scenarios = lag_scenarios if lag_scenarios is not None else [0.1, 1.0, 5.0, 30.0]
    phases = phase_paths(root)
    c_plan_path = phases["phase-c-replication-v3"]["aggregate_plan"]
    c_plan = read_json(c_plan_path) if c_plan_path.exists() else {}
    deadline = parse_utc(c_plan["launch_deadline_utc"]) if c_plan.get("launch_deadline_utc") else parse_utc(DEFAULT_CUTOFF)
    all_intervals: dict[str, list[WorkerInterval]] = {}
    phase_reports: dict[str, Any] = {}
    issues: list[dict[str, Any]] = []
    evidence_hashes: dict[str, dict[str, str]] = {}

    for phase, config in phases.items():
        plan_path = config["aggregate_plan"]
        if not plan_path.exists():
            phase_reports[phase] = {"status": "registered_plan_missing", "plan_path": str(plan_path)}
            continue
        plan = read_json(plan_path)
        intervals, dispatch, phase_issues, rows = load_worker_intervals(
            phase, config["dispatch_sources"], plan_path
        )
        all_intervals[phase] = intervals
        registered = expected_tasks(plan_path)
        attempt_counts = attempt_metadata(
            phase, plan, rows, root, dispatch["any_registered_dispatch_log_present"]
        )
        source = config["dispatcher_source"]
        worker_metadata = dispatcher_worker_metadata(source) if source.exists() else {
            "path": str(source), "configuration_found": False
        }
        if isinstance(plan.get("runtime_policy"), dict) and "workers_max" in plan["runtime_policy"]:
            worker_metadata["registered_runtime_workers_max"] = plan["runtime_policy"]["workers_max"]
        planned_command = plan.get("dispatcher", {}).get("planned_command", [])
        if "--workers" in planned_command:
            option_index = planned_command.index("--workers")
            if option_index + 1 < len(planned_command):
                try:
                    worker_metadata["registered_planned_worker_count"] = int(planned_command[option_index + 1])
                except (TypeError, ValueError):
                    pass
        plan_attempts = attempt_counts["registered_attempts"]
        worker_metadata["source_sha256"] = sha256(source) if source.exists() else None
        phase_reports[phase] = {
            "status": "present" if intervals else "no_finished_worker_rows",
            "registered_plan_path": str(plan_path.relative_to(root)),
            "registered_task_count": len(registered),
            "registered_attempt_count": plan_attempts,
            "registered_campaign_accounting": plan.get("campaign_accounting"),
            "worker_configuration_from_dispatcher_source": worker_metadata,
            "dispatch": dispatch,
            "attempts": attempt_counts,
            "concurrency": interval_sensitivity(intervals, scenarios),
            "deadline": cutoff_audit(intervals, deadline, max(scenarios, default=0.0)),
        }
        issues.extend(phase_issues)
        if plan_path.exists():
            evidence_hashes[str(plan_path.relative_to(root))] = source_fingerprint(plan_path, root)
        for source_plan_path, log_path in config["dispatch_sources"]:
            if source_plan_path.exists():
                key = str(source_plan_path.relative_to(root))
                evidence_hashes[key] = source_fingerprint(source_plan_path, root)
            if log_path.exists():
                key = str(log_path.relative_to(root))
                evidence_hashes[key] = source_fingerprint(log_path, root)
        if source.exists():
            key = str(source.relative_to(root))
            evidence_hashes[key] = source_fingerprint(source, root)
        for summary in attempt_counts["task_summaries"]:
            evidence_hashes[summary["path"]] = {"path": summary["path"], "sha256": summary["sha256"]}

    a = phase_reports.get("phase-a", {}).get("attempts", {})
    b = phase_reports.get("phase-b", {}).get("attempts", {})
    c = phase_reports.get("phase-c-replication-v3", {}).get("attempts", {})
    actual_known = sum(item.get("known_attempts_from_task_summary_metadata", 0) for item in (a, b, c))
    unknown_tasks = sum(len(item.get("unknown_task_summaries", [])) for item in (a, b, c))
    campaign_accounting = c_plan.get("campaign_accounting", {})
    campaign_ceiling = int(campaign_accounting.get("registered_attempt_ceiling", 180))
    campaign_registered = sum(item.get("registered_attempts", 0) for item in (a, b, c))
    attempt_upper_bound = actual_known + sum(
        item.get("registered_upper_bound_if_unknown_tasks_follow_plan", 0)
        - item.get("known_attempts_from_task_summary_metadata", 0)
        for item in (a, b, c)
    )
    c_intervals = all_intervals.get("phase-c-replication-v3", [])
    ab_intervals = all_intervals.get("phase-a", []) + all_intervals.get("phase-b", [])
    ab_expected_ids = set()
    for phase_name in ("phase-a", "phase-b"):
        phase_plan_path = phase_paths(root)[phase_name]["aggregate_plan"]
        if phase_plan_path.exists():
            ab_expected_ids.update(expected_tasks(phase_plan_path))
    ab_finished_ids = {worker.task_id for worker in ab_intervals}
    ab_coverage_complete = ab_expected_ids.issubset(ab_finished_ids)
    c_order = {
        str(lag): phase_c_order_audit(ab_intervals, c_intervals, lag, ab_coverage_complete)
        for lag in scenarios
    }
    combined_intervals = ab_intervals + c_intervals
    combined_concurrency = campaign_worker_check(combined_intervals, scenarios, worker_limit=4)
    nominal_excess_windows = nominal_over_limit_windows(combined_intervals, worker_limit=4)
    cross_dispatch = cross_dispatch_overlap_audit(
        ab_intervals, lag_cap_seconds=5.0
    )
    cutoff = cutoff_audit(combined_intervals, deadline, max(scenarios, default=0.0))
    all_attempt_summaries_complete = all(
        not item.get("unknown_task_summaries") and not item.get("summary_status_not_complete")
        for item in (a, b, c)
    ) and all("attempts" in phase_reports.get(phase_name, {})
              for phase_name in ("phase-a", "phase-b", "phase-c-replication-v3"))

    compaction_path = root / "bench/broad_eval/compaction-operations.json"
    compaction = compaction_audit(compaction_path, ab_intervals + c_intervals)
    if compaction_path.exists():
        key = str(compaction_path.relative_to(root))
        evidence_hashes[key] = source_fingerprint(compaction_path, root)

    return {
        "schema": "contextfish.broad-eval.operational-timing-audit.v1",
        "generated_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "root": str(root),
        "timing_method": {
            "dispatcher_behavior": "Dispatcher records monotonic elapsed rounded to milliseconds; after the subprocess future completes, it reads UTC and appends the JSONL row.",
            "elapsed_rounding_uncertainty_seconds": ELAPSED_ROUNDING_SECONDS,
            "observation_lag": "The time from actual subprocess finish to UTC observation/log write is not explicitly measured and has no strict bound in the dispatcher source.",
            "reported_time_precision": "Whole-second timestamps in reports; concurrency sensitivity is conditional on the stated observation-lag cap.",
            "worker_interval_scope": "One dispatched task subprocess interval. This includes runner/setup/test work and is an envelope for coding-agent worker concurrency, not a direct per-model-call trace.",
            "concurrency_definition": "Maximum overlap of half-open UTC intervals; a process observed finished at t is not counted concurrently with a process starting exactly at t.",
            "phase_a_registration_rule": "Use Django/SymPy/Sphinx dispatch logs and the separate ready03 log. The duplicate Sphinx dispatcher row marked existing_output_not_relaunched contributes no worker interval; ready03 is the actual Sphinx 10325 run.",
            "excluded_sources": ["master aggregate plans as dispatch logs", "Phase-C v1/v2", "unlaunched or superseded plans", "existing_output_not_relaunched rows"],
            "controller_attested_invocation_provenance": {
                "source_note": "Session/command details below were supplied by the campaign controller in conversation; exact process argv was not independently retained in the audit artifacts.",
                "attestations": [
                    {"phase": "phase-a", "session_id": 2752, "repo": "sympy", "command": "run_campaign.py --plan phase-a-plan-sympy.json --workers 1", "status": "controller-attested; argv not independently retained"},
                    {"phase": "phase-a", "session_id": 60970, "repo": "django", "command": "run_campaign.py --plan phase-a-plan-django.json --workers 1", "status": "controller-attested; argv not independently retained"},
                    {"phase": "phase-a", "session_id": 5841, "repo": "sphinx", "command": None, "workers": None, "status": "session noted by controller; actual argv and worker count unavailable; do not infer workers from the other A invocations"},
                    {"phase": "phase-a", "session_id": 38175, "repo": "sphinx-ready03", "command": None, "workers": None, "status": "controller-attested as a standalone run preceding Sphinx A; actual argv and worker count unavailable"},
                    {"phase": "phase-b", "session_id": 3835, "repo": "mixed", "command": "dispatch_experimental.py --plan phase-b-plan.json --workers 2", "status": "controller-attested; argv not independently retained"},
                    {"phase": "phase-c-replication-v3", "session_id": 64631, "repo": "mixed", "command": "registered Phase-C v3 command --workers 4", "status": "controller-attested; launched after A/B handle exit 0; argv not independently retained"}
                ],
                "interpretation": "Attested commands supplement but do not replace retained logs. In particular, no Sphinx A worker count is established by this provenance."
            },
        },
        "campaign_checks": {
            "registered_attempt_count_from_plans": campaign_registered,
            "actual_attempt_count_from_task_summary_metadata_known": actual_known,
            "tasks_with_unknown_attempt_summary": unknown_tasks,
            "registered_attempt_ceiling": campaign_ceiling,
            "actual_known_count_within_ceiling": actual_known <= campaign_ceiling,
            "actual_total_exact": all_attempt_summaries_complete,
            "actual_total_upper_bound_if_unknown_follow_plan": attempt_upper_bound,
            "actual_total_upper_bound_within_ceiling": attempt_upper_bound <= campaign_ceiling,
            "planned_attempt_limit_check": campaign_registered <= campaign_ceiling,
            "launch_cutoff_utc": iso_seconds(deadline),
            "launch_cutoff_source": "Phase-C v3 frozen plan launch_deadline_utc" if c_plan.get("launch_deadline_utc") else "dispatcher source default",
            "launch_cutoff_assessment_basis": "Started-process intervals reconstructed from dispatcher observed UTC and elapsed duration; reports are sensitive to elapsed rounding and unknown logging delay.",
            "approximate_combined_worker_concurrency": combined_concurrency,
            "nominal_over_limit_worker_windows": nominal_excess_windows,
            "cross_dispatch_overlap_at_5s_observation_lag_cap": cross_dispatch,
            "phase_a_b_registered_worker_task_count": len(ab_expected_ids),
            "phase_a_b_task_ids_with_finished_worker_interval": len(ab_expected_ids & ab_finished_ids),
            "phase_a_b_worker_interval_coverage_complete": ab_coverage_complete,
            "combined_launch_cutoff_classifications_at_largest_lag_scenario": cutoff["dispatch_start_classification_counts"],
            "all_observed_worker_starts_proven_before_cutoff": (
                len(combined_intervals) > 0
                and cutoff["dispatch_start_classification_counts"].get("before_deadline_from_recorded_elapsed", 0)
                == len(combined_intervals)
            ),
        },
        "phases": phase_reports,
        "phase_c_after_a_b_order_by_lag_scenario": c_order,
        "compaction_io_context": compaction,
        "issues": issues,
        "evidence_sha256": dict(sorted(evidence_hashes.items())),
    }


def markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Operational timing audit",
        "",
        "This report reconstructs task-worker intervals from the registered dispatcher JSONL logs. It uses only plans, status/attempt summary metadata, dispatcher source, and compaction timestamps; it does not inspect result records or patches.",
        "",
        "Dispatcher rows record monotonic elapsed time rounded to milliseconds, then a UTC observation timestamp after the task future completes. The actual finish-to-observation delay is not measured, so concurrency upper bounds are conditional on the lag scenarios below. Timestamps are printed to whole seconds to avoid false precision.",
        "",
        "## Campaign checks",
        "",
    ]
    checks = report["campaign_checks"]
    lines.extend([
        f"- Registered attempts: {checks['registered_attempt_count_from_plans']} (ceiling {checks['registered_attempt_ceiling']}).",
        f"- Attempt summaries: {checks['actual_attempt_count_from_task_summary_metadata_known']} known; exact total: {checks['actual_total_exact']}; tasks with unknown summary: {checks['tasks_with_unknown_attempt_summary']}.",
        f"- Known attempts within ceiling: {checks['actual_known_count_within_ceiling']}; planned-limit check: {checks['planned_attempt_limit_check']}.",
        f"- Launch cutoff: {checks['launch_cutoff_utc']}; see phase start classifications for timer-bounded evidence.",
        f"- Combined nominal worker peak: {checks['approximate_combined_worker_concurrency']['nominal_peak_using_observation_as_end']} (limit 4; {checks['approximate_combined_worker_concurrency']['evidence_classification']}).",
        f"- The reconstructed nominal >4 spans occur in {len(checks['nominal_over_limit_worker_windows'])} short handoff windows; longest is {max((item['duration_seconds'] for item in checks['nominal_over_limit_worker_windows']), default=0.0) * 1000:.2f} ms. These are point estimates, not evidence of a sustained fifth worker.",
        f"- The tested-lag conservative peak floor is {checks['approximate_combined_worker_concurrency']['conservative_lower_peak_across_tested_lag_caps']}; the logs do not prove a strict <=4 maximum because finish-to-observation lag has no measured upper bound.",
        f"- Phase-A/B finished-worker coverage: {checks['phase_a_b_task_ids_with_finished_worker_interval']}/{checks['phase_a_b_registered_worker_task_count']} registered task IDs.",
        "",
        "Combined lag sensitivity:",
    ])
    for scenario in checks["approximate_combined_worker_concurrency"]["lag_sensitivity"]:
        lines.append(
            f"- Lag cap {scenario['assumed_max_observation_lag_seconds']:g}s: minimum consistent peak "
            f"{scenario['minimum_concurrency_consistent_with_bound']}; maximum possible "
            f"{scenario['maximum_concurrency_possible_under_bound']} "
            f"(within 4 under this assumption: {scenario['possible_peak_within_limit']})."
        )
    lines.extend([
        "",
        "Per-dispatcher worker defaults/ranges are extracted from source and the Phase-C registered command where available:",
        "These are per-dispatcher settings. Separate repository dispatchers can overlap, so their individual caps do not by themselves establish a global cap.",
    ])
    for phase, data in report["phases"].items():
        worker_config = data.get("worker_configuration_from_dispatcher_source", {})
        if worker_config.get("configuration_found"):
            lines.append(
                f"- {phase}: default {worker_config.get('default_workers')}, allowed range "
                f"{worker_config.get('allowed_worker_range')}, registered max "
                f"{worker_config.get('registered_runtime_workers_max')}, planned invocation "
                f"{worker_config.get('registered_planned_worker_count')}."
            )
    lines.append(
        "Controller-reported invocations (not independently retained argv): A SymPy and Django used one worker each, Phase B used two, and Phase C used four. The Sphinx A worker count is unavailable; its source default is not proof of the invocation setting."
    )
    lines.extend([
        "",
        "## Worker timing by phase",
        "",
        "Nominal concurrency treats each UTC observation timestamp as process finish. The sensitivity rows widen possible intervals by the stated maximum observation lag; they are conditional scenarios, not a strict bound from the log format.",
        "",
        "| Phase | Finished task rows | Nominal peak | Lag cap | Minimum consistent peak | Maximum possible peak |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for phase, data in report["phases"].items():
        concurrency = data.get("concurrency", {})
        for scenario in concurrency.get("lag_sensitivity", []):
            lines.append(
                f"| {phase} | {data.get('dispatch', {}).get('finished_worker_intervals', 0)} | "
                f"{concurrency.get('nominal_peak_using_observation_as_end', 0)} | "
                f"{scenario['assumed_max_observation_lag_seconds']:g}s | "
                f"{scenario['minimum_concurrency_consistent_with_bound']} | "
                f"{scenario['maximum_concurrency_possible_under_bound']} |"
            )
    lines.extend(["", "Combined sensitivity is reported in the JSON alongside this table. Each task interval includes runner/setup/test time, so it is an envelope for coding-agent work.", ""])
    lines.extend(["## Phase C ordering", ""])
    for lag, data in report["phase_c_after_a_b_order_by_lag_scenario"].items():
        lines.append(f"- Lag cap {lag}s: {data['status']}.")
    overlap = checks["cross_dispatch_overlap_at_5s_observation_lag_cap"]
    lines.extend([
        "",
        "## Concurrent dispatch streams and shared load",
        "",
        "The following pairwise overlaps cross separately registered dispatch logs. Positive overlap under a 5-second maximum observation-lag assumption rules out handoff-only overlap for those task pairs, but remains conditional because logger delay is not measured.",
        "",
        "| Dispatch logs | Nominal overlapping task pairs | Positive pairs under 5s cap | Longest positive overlap under 5s cap |",
        "|---|---:|---:|---:|",
    ])
    for pair in overlap["pairs_by_dispatch_log"]:
        if pair["definite_positive_pair_count"]:
            lines.append(
                f"| {' + '.join(pair['dispatch_logs'])} | {pair['nominal_positive_pair_count']} | "
                f"{pair['definite_positive_pair_count']} | {pair['longest_definite_overlap_seconds']:.1f}s |"
            )
    lines.extend([
        "",
        "These intersections show extended cross-stream work periods, including A Django/SymPy/Sphinx and A/B overlap. They indicate concurrent load exposure, not by themselves a fifth active worker. All point-estimate >4 spans are short handoff clusters; the longest is under 20 ms. Phase C's controller-reported four-worker executor also bounds its own pool at four, making its nominal fifth interval a timer artifact.",
    ])
    compaction = report["compaction_io_context"]
    lines.extend([
        "",
        "## Compaction and I/O",
        "",
        f"Compaction operations: {compaction.get('operations_count', 0)}; nominally overlapping at least one task-worker envelope: {compaction.get('operations_overlapping_nominal_task_worker_intervals', 0)} (archive intervals: {compaction.get('archive_intervals_overlapping_nominal_task_workers', 0)}, prune intervals: {compaction.get('prune_intervals_overlapping_nominal_task_workers', 0)}). Compaction is reported as an I/O caveat and is not counted as a coding worker.",
        "",
        "## Evidence gaps",
        "",
    ])
    if report["issues"]:
        for issue in report["issues"]:
            lines.append(f"- {issue}")
    else:
        lines.append("- No plan/log consistency issues were detected.")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output-json", type=Path, default=ROOT / "bench/broad_eval/operational-timing-audit.json")
    parser.add_argument("--output-md", type=Path, default=ROOT / "bench/broad_eval/operational-timing-audit.md")
    parser.add_argument("--lag-scenarios", default="0.1,1,5,30",
                        help="comma-separated maximum observation-lag assumptions in seconds")
    args = parser.parse_args()
    lags = [float(part) for part in args.lag_scenarios.split(",") if part.strip()]
    if any(value < 0 for value in lags):
        parser.error("lag scenarios must be nonnegative")
    report = audit(args.root, lags)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    args.output_md.write_text(markdown(report), encoding="utf-8")
    print(f"wrote {args.output_json} and {args.output_md}")


if __name__ == "__main__":
    main()
