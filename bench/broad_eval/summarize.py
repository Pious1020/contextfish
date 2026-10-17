"""Audit and summarize preregistered broad native-agent evaluation runs.

This reducer is deliberately outcome agnostic: it reconstructs the expected
attempt roster first, then keeps every observed result and emits explicit
missing rows for launches that never produced a record.  It reads benchmark
metadata, attempt records, and Codex runner logs only; it never opens patches.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import statistics
import sys
from typing import Any, Mapping, Sequence


SCHEMA = "contextfish.broad-native-evaluation-summary.v1"
REPORT_JSON = "broad-eval-summary.json"
REPORT_MARKDOWN = "broad-eval-summary.md"
TOKEN_FIELDS = (
    "input_tokens",
    "cached_input_tokens",
    "uncached_input_tokens",
    "output_tokens",
    "total_tokens",
)
TIME_FIELDS = (
    "agent_wall_seconds",
    "attempt_elapsed_seconds",
    "pack_total_seconds",
    "retrieval_seconds",
    "evaluation_seconds",
)
METRIC_FIELDS = TOKEN_FIELDS + TIME_FIELDS + ("pack_tokens",)


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _parse_codex_jsonl(stdout: str) -> dict[str, Any]:
    """Use the benchmark's parser, keeping this report in step with its usage rules."""
    source = str(_project_root() / "src")
    if source not in sys.path:
        sys.path.insert(0, source)
    from contextfish.runner import parse_codex_jsonl

    return parse_codex_jsonl(stdout)


def _is_count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _count(value: Any) -> int | None:
    return value if _is_count(value) else None


def _number(value: Any) -> float | int | None:
    return value if _is_number(value) else None


def _object_at(value: Any, *keys: str) -> Mapping[str, Any]:
    current: Any = value
    for key in keys:
        current = current.get(key) if isinstance(current, Mapping) else None
    return current if isinstance(current, Mapping) else {}


def _add_error(
    errors: list[dict[str, Any]],
    code: str,
    message: str,
    *,
    task_id: str | None = None,
    arm: str | None = None,
    attempt: int | None = None,
    path: str | None = None,
) -> None:
    error: dict[str, Any] = {"code": code, "message": message}
    if task_id is not None:
        error["task_id"] = task_id
    if arm is not None:
        error["arm"] = arm
    if attempt is not None:
        error["attempt"] = attempt
    if path is not None:
        error["path"] = path
    errors.append(error)


def _load_json(path: Path, errors: list[dict[str, Any]], *, code: str, task_id: str | None = None) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        _add_error(errors, code, "required JSON file is missing", task_id=task_id, path=str(path))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        _add_error(errors, code, f"cannot read JSON: {exc}", task_id=task_id, path=str(path))
    return None


def _load_jsonl(
    path: Path,
    errors: list[dict[str, Any]],
    *,
    task_id: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        with path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    value = json.loads(line)
                except json.JSONDecodeError as exc:
                    _add_error(
                        errors,
                        "invalid_results_jsonl_line",
                        f"line {line_number} is invalid JSON: {exc}",
                        task_id=task_id,
                        path=f"{path}:{line_number}",
                    )
                    continue
                if not isinstance(value, dict):
                    _add_error(
                        errors,
                        "invalid_results_jsonl_record",
                        f"line {line_number} is not a JSON object",
                        task_id=task_id,
                        path=f"{path}:{line_number}",
                    )
                    continue
                rows.append(value)
    except FileNotFoundError:
        _add_error(errors, "missing_results_jsonl", "results.jsonl is missing", task_id=task_id, path=str(path))
    except (OSError, UnicodeError) as exc:
        _add_error(errors, "unreadable_results_jsonl", f"cannot read results.jsonl: {exc}", task_id=task_id, path=str(path))
    return rows


def _identity(row: Mapping[str, Any]) -> tuple[str, int, str] | None:
    task_id, attempt, arm = row.get("task_id"), row.get("attempt"), row.get("arm")
    if (
        not isinstance(task_id, str)
        or not task_id
        or not _is_count(attempt)
        or attempt < 1
        or not isinstance(arm, str)
        or not arm
    ):
        return None
    return task_id, attempt, arm


def _repo_name(task: Mapping[str, Any]) -> str:
    repo = task.get("repo")
    if isinstance(repo, str) and repo:
        return repo
    task_id = task.get("id")
    return task_id.split("__", 1)[0] if isinstance(task_id, str) else "unknown"


def _planned_attempt_numbers(task: Mapping[str, Any], plan: Mapping[str, Any]) -> list[int]:
    listed = task.get("attempt_numbers")
    if isinstance(listed, list) and listed and all(_is_count(n) and n >= 1 for n in listed):
        if len(listed) != len(set(listed)):
            raise ValueError(f"duplicate attempt number in task {task.get('id')}")
        return sorted(listed)
    count = task.get("attempts_per_task", plan.get("attempts_per_task", 1))
    if not _is_count(count) or count < 1:
        raise ValueError(f"attempts_per_task must be a positive integer for task {task.get('id')}")
    return list(range(1, count + 1))


def _read_task_records(
    task_root: Path,
    task_id: str,
    errors: list[dict[str, Any]],
) -> tuple[dict[tuple[str, int, str], dict[str, Any]], dict[tuple[str, int, str], dict[str, Any]], dict[tuple[str, int, str], Path]]:
    """Load JSONL and nested records separately; callers audit their agreement."""
    results_path = task_root / "results.jsonl"
    if not task_root.is_dir():
        _add_error(errors, "missing_task_output_directory", "planned task output directory is missing", task_id=task_id, path=str(task_root))

    jsonl_rows = _load_jsonl(results_path, errors, task_id=task_id)
    jsonl: dict[tuple[str, int, str], dict[str, Any]] = {}
    for row in jsonl_rows:
        ident = _identity(row)
        if ident is None:
            _add_error(errors, "invalid_record_identity", "results.jsonl record lacks a valid task_id/attempt/arm", task_id=task_id, path=str(results_path))
            continue
        if ident in jsonl:
            _add_error(errors, "duplicate_results_record", f"duplicate results.jsonl identity {ident}", task_id=task_id, arm=ident[2], attempt=ident[1], path=str(results_path))
            continue
        jsonl[ident] = row

    nested: dict[tuple[str, int, str], dict[str, Any]] = {}
    nested_paths: dict[tuple[str, int, str], Path] = {}
    attempts_root = task_root / "attempts"
    nested_paths_found = []
    if attempts_root.is_dir():
        for directory, children, filenames in os.walk(attempts_root, followlinks=False):
            children[:] = [name for name in children if name not in ("workspace", "grader_checkout")]
            if "record.json" in filenames:
                nested_paths_found.append(Path(directory) / "record.json")
        nested_paths_found.sort()
    if not nested_paths_found:
        _add_error(errors, "missing_nested_records", "no attempts/**/record.json files found", task_id=task_id, path=str(attempts_root))
    for record_path in nested_paths_found:
        value = _load_json(record_path, errors, code="unreadable_nested_record", task_id=task_id)
        if not isinstance(value, dict):
            continue
        ident = _identity(value)
        if ident is None:
            _add_error(errors, "invalid_nested_record_identity", "nested record lacks a valid task_id/attempt/arm", task_id=task_id, path=str(record_path))
            continue
        if ident in nested:
            _add_error(errors, "duplicate_nested_record", f"duplicate nested record identity {ident}", task_id=task_id, arm=ident[2], attempt=ident[1], path=str(record_path))
            continue
        nested[ident] = value
        nested_paths[ident] = record_path

    return jsonl, nested, nested_paths


def _raw_usage_projection(record: Mapping[str, Any]) -> dict[str, Any]:
    """Cross-check normalized usage against its raw provider counters."""
    errors: list[str] = []
    usage = record.get("usage") if isinstance(record.get("usage"), Mapping) else {}
    agent = record.get("agent") if isinstance(record.get("agent"), Mapping) else {}
    agent_usage = agent.get("usage") if isinstance(agent.get("usage"), Mapping) else None
    raw = usage.get("raw") if isinstance(usage.get("raw"), Mapping) else None
    adapter = agent.get("adapter")
    raw_totals = raw.get("totals") if isinstance(raw, Mapping) and isinstance(raw.get("totals"), Mapping) else {}

    if agent_usage is not None and raw is not None and dict(agent_usage) != dict(raw):
        errors.append("normalized usage.raw differs from agent.usage")

    if isinstance(raw, Mapping):
        is_codex = raw.get("source") == "codex_jsonl"
        raw_input = _count(raw_totals.get("input_tokens")) if is_codex else _count(raw.get("input_tokens"))
        raw_cached = _count(raw_totals.get("cached_input_tokens")) if is_codex else _count(raw.get("cached_input_tokens"))
        raw_output = _count(raw_totals.get("output_tokens")) if is_codex else _count(raw.get("output_tokens"))
        raw_total = (
            raw_input + raw_output if raw_input is not None and raw_output is not None
            else _count(raw.get("total_tokens"))
        )
        for name, expected in (
            ("input_tokens", raw_input),
            ("cached_input_tokens", raw_cached),
            ("output_tokens", raw_output),
            ("total_tokens", raw_total),
        ):
            actual = _count(usage.get(name))
            if actual != expected:
                errors.append(f"usage.{name}={usage.get(name)!r} does not match raw-derived {expected!r}")
        uncached = None
        if raw_input is not None and raw_cached is not None and raw_cached <= raw_input:
            uncached = raw_input - raw_cached
    else:
        raw_input = raw_cached = raw_output = raw_total = uncached = None
        if adapter in ("codex", "codex_cli") and agent_usage is not None:
            errors.append("Codex agent usage is missing its parsed raw counters")

    return {
        "status": "match" if not errors else "mismatch",
        "errors": errors,
        "raw_source": raw.get("source") if isinstance(raw, Mapping) else None,
        "raw_totals": dict(raw_totals) if raw_totals else None,
        "projected": {
            "input_tokens": raw_input,
            "cached_input_tokens": raw_cached,
            "uncached_input_tokens": uncached,
            "output_tokens": raw_output,
            "total_tokens": raw_total,
        },
    }


def _codex_log_audit(
    record: Mapping[str, Any],
    record_path: Path | None,
    task_root: Path,
) -> dict[str, Any]:
    agent = record.get("agent") if isinstance(record.get("agent"), Mapping) else {}
    if agent.get("adapter") not in ("codex", "codex_cli"):
        return {"status": "not_applicable"}
    log_name = agent.get("raw_event_log")
    if not isinstance(log_name, str) or not log_name:
        return {"status": "missing_log_reference", "matches_agent_usage": None}

    artifact_dir: Path | None = record_path.parent if record_path is not None else None
    if artifact_dir is None:
        raw_artifact_dir = record.get("artifact_dir")
        if isinstance(raw_artifact_dir, str) and raw_artifact_dir:
            candidate = Path(raw_artifact_dir)
            if not candidate.is_absolute():
                candidate = task_root / candidate
            artifact_dir = candidate
    if artifact_dir is None:
        return {"status": "missing_artifact_directory", "matches_agent_usage": None}
    log_path = (artifact_dir / log_name).resolve()
    task_root = task_root.resolve()
    try:
        log_path.relative_to(task_root)
    except ValueError:
        return {"status": "log_outside_task_directory", "matches_agent_usage": None}
    try:
        raw_stdout = log_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {"status": "missing_log", "path": str(log_path), "matches_agent_usage": None}
    except (OSError, UnicodeError) as exc:
        return {"status": "unreadable_log", "path": str(log_path), "error": str(exc), "matches_agent_usage": None}

    try:
        parsed = _parse_codex_jsonl(raw_stdout)
    except Exception as exc:  # parser import/runtime failure must remain visible in the audit
        return {"status": "parser_error", "path": str(log_path), "error": str(exc), "matches_agent_usage": None}
    agent_usage = agent.get("usage")
    matches = isinstance(agent_usage, Mapping) and dict(agent_usage) == parsed
    return {
        "status": "mismatch" if not matches else (
            "malformed_lines" if parsed.get("malformed_line_count", 0) else "match"
        ),
        "path": str(log_path),
        "matches_agent_usage": matches,
        "parsed_event_count": parsed.get("event_count"),
        "parsed_turn_completed_count": parsed.get("turn_completed_count"),
        "parsed_malformed_line_count": parsed.get("malformed_line_count"),
        "parsed_totals": parsed.get("totals", {}),
    }


def _compact_attempt(
    record: Mapping[str, Any],
    *,
    task_root: Path,
    nested_path: Path | None,
    projection_match: bool | None,
) -> dict[str, Any]:
    usage = record.get("usage") if isinstance(record.get("usage"), Mapping) else {}
    agent = record.get("agent") if isinstance(record.get("agent"), Mapping) else {}
    independent_test = record.get("independent_test") if isinstance(record.get("independent_test"), Mapping) else {}
    pack = record.get("pack") if isinstance(record.get("pack"), Mapping) else None
    pack_metadata = _object_at(pack, "metadata")
    pack_stats = _object_at(pack_metadata, "stats") or _object_at(pack, "stats")

    input_tokens = _count(usage.get("input_tokens"))
    cached_tokens = _count(usage.get("cached_input_tokens"))
    uncached_tokens = input_tokens - cached_tokens if (
        input_tokens is not None and cached_tokens is not None and cached_tokens <= input_tokens
    ) else None
    output_tokens = _count(usage.get("output_tokens"))
    total_tokens = _count(usage.get("total_tokens"))
    if total_tokens is None and input_tokens is not None and output_tokens is not None:
        total_tokens = input_tokens + output_tokens
    agent_timed_out = agent.get("timed_out") is True or agent.get("status") == "timeout"
    solved = record.get("solved") is True
    pack_tokens = _count(pack.get("tokens")) if pack is not None else None
    elapsed = _number(record.get("elapsed_seconds"))
    wall = _number(agent.get("duration_seconds"))

    return {
        "task_id": record.get("task_id"),
        "repository": None,
        "arm": record.get("arm"),
        "attempt": record.get("attempt"),
        "record_status": record.get("status", "recorded"),
        "solved": solved,
        "agent_status": agent.get("status"),
        "agent_timed_out": agent_timed_out,
        "test_status": independent_test.get("status"),
        "apply_status": _object_at(record, "independent_apply").get("status"),
        "error": record.get("error"),
        "input_tokens": input_tokens,
        "cached_input_tokens": cached_tokens,
        "uncached_input_tokens": uncached_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "usage_missing": input_tokens is None and output_tokens is None and total_tokens is None,
        "agent_wall_seconds": wall,
        "attempt_elapsed_seconds": elapsed,
        "pack_present": pack is not None,
        "pack_tokens": pack_tokens,
        "pack_total_seconds": _number(pack_stats.get("total_seconds")),
        "retrieval_seconds": _number(pack_stats.get("retrieval_seconds")),
        "evaluation_seconds": _number(pack_stats.get("evaluation_seconds")),
        "pack_text_sha256": pack.get("text_sha256") if pack is not None else None,
        "candidate_pool_sha256": pack_metadata.get("candidate_pool_sha256"),
        "candidate_problem_sha256": pack_metadata.get("candidate_problem_sha256"),
        "raw_token_projection": _raw_usage_projection(record),
        "codex_log_audit": _codex_log_audit(record, nested_path, task_root),
        "record_sources": [],
        "record_projection_match": projection_match,
        "nested_record_path": str(nested_path) if nested_path is not None else None,
    }


def _metric(values: Sequence[Any], planned_count: int) -> dict[str, Any]:
    observed = [value for value in values if _is_number(value)]
    total = sum(observed) if observed else None
    complete = len(observed) == planned_count
    return {
        "planned_attempt_count": planned_count,
        "observed_count": len(observed),
        "missing_count": planned_count - len(observed),
        "sum_observed": total,
        "sum_if_complete": total if complete else None,
        "mean_per_planned_attempt_observed": total / planned_count if total is not None and planned_count else None,
        "median_observed": statistics.median(observed) if observed else None,
        "min_observed": min(observed) if observed else None,
        "max_observed": max(observed) if observed else None,
    }


def _arm_metrics(rows: Sequence[Mapping[str, Any]], planned_count: int, planned_task_count: int) -> dict[str, Any]:
    solved_rows = [row for row in rows if row.get("solved") is True]
    solved_tasks = len({row.get("task_id") for row in solved_rows if isinstance(row.get("task_id"), str)})
    metric_values = {
        name: _metric([row.get(name) for row in rows], planned_count)
        for name in METRIC_FIELDS
    }
    pack_not_applicable = sum(
        1 for row in rows if row.get("pack_present") is False and row.get("arm") == "ordinary"
    )
    pack_tokens = metric_values["pack_tokens"]
    pack_seconds = metric_values["pack_total_seconds"]
    for metric in (pack_tokens, pack_seconds):
        metric["not_applicable_attempt_count"] = pack_not_applicable
        metric["missing_count"] = max(0, planned_count - metric["observed_count"] - pack_not_applicable)
        metric["sum_if_complete"] = (
            metric["sum_observed"]
            if metric["observed_count"] + pack_not_applicable == planned_count
            else None
        )

    total = metric_values["total_tokens"]
    total_complete = total["observed_count"] == planned_count
    return {
        "planned_task_count": planned_task_count,
        "planned_attempt_count": planned_count,
        "recorded_attempt_count": sum(row.get("record_status") != "missing" for row in rows),
        "solved_attempt_count": len(solved_rows),
        "solved_task_count": solved_tasks,
        "solved_task_rate_all_planned_tasks": solved_tasks / planned_task_count if planned_task_count else None,
        "solved_attempt_rate_all_planned_attempts": len(solved_rows) / planned_count if planned_count else None,
        "timeout_count": sum(row.get("agent_timed_out") is True for row in rows),
        "agent_failure_count": sum(row.get("agent_status") in ("failed", "invalid_output", "error") for row in rows),
        "infrastructure_error_count": sum(row.get("record_status") == "infrastructure_error" for row in rows),
        "error_count": sum(row.get("error") is not None or row.get("record_status") == "infrastructure_error" for row in rows),
        "independent_test_pass_count": sum(row.get("test_status") == "passed" for row in rows),
        "independent_test_fail_count": sum(row.get("test_status") == "failed" for row in rows),
        "independent_test_not_run_count": sum(row.get("test_status") in (None, "not_run") for row in rows),
        "usage_missing_attempt_count": sum(row.get("usage_missing") is True for row in rows) + max(0, planned_count - len(rows)),
        "tokens_per_solved_task": total["sum_observed"] / solved_tasks if total_complete and solved_tasks else None,
        "solved_tasks_per_1m_total_tokens": solved_tasks / total["sum_observed"] * 1_000_000
            if total_complete and total["sum_observed"] else None,
        "per_attempt_metrics": metric_values,
        "accounting": {
            "token_metric_coverage_complete": total_complete,
            "cached_input_is_subset_of_input": True,
            "tokens_per_solved_task_denominator": "sum of total input plus output tokens over every planned attempt; reported only when usage is complete",
            "solved_task_rate_denominator": "all eligible preregistered tasks for this arm",
        },
    }


def _pair_record(
    task_id: str,
    repo: str,
    attempt: int,
    arm_a: str,
    arm_b: str,
    rows_by_key: Mapping[tuple[str, int, str], Mapping[str, Any]],
) -> dict[str, Any]:
    a = rows_by_key.get((task_id, attempt, arm_a))
    b = rows_by_key.get((task_id, attempt, arm_b))
    a_solved, b_solved = a.get("solved") is True if a else False, b.get("solved") is True if b else False
    both_present = a is not None and b is not None
    a_tokens = _count(a.get("total_tokens")) if a else None
    b_tokens = _count(b.get("total_tokens")) if b else None
    token_delta = b_tokens - a_tokens if both_present and a_tokens is not None and b_tokens is not None else None
    token_change = (100 * (b_tokens / a_tokens - 1)) if token_delta is not None and a_tokens else None
    return {
        "task_id": task_id,
        "repository": repo,
        "attempt": attempt,
        "arm_a": arm_a,
        "arm_b": arm_b,
        "arm_a_recorded": a is not None,
        "arm_b_recorded": b is not None,
        "both_records_present": both_present,
        "arm_a_solved": a_solved if a is not None else None,
        "arm_b_solved": b_solved if b is not None else None,
        "both_solved": bool(a_solved and b_solved) if both_present else None,
        "solved_by_arm_a_only": bool(a_solved and not b_solved) if both_present else None,
        "solved_by_arm_b_only": bool(b_solved and not a_solved) if both_present else None,
        "arm_a_total_tokens": a_tokens,
        "arm_b_total_tokens": b_tokens,
        "total_token_delta_b_minus_a": token_delta,
        "total_token_change_percent_b_vs_a": token_change,
    }


def _comparison_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    pair_keys = sorted({(str(row["arm_a"]), str(row["arm_b"])) for row in rows})
    summaries: dict[str, Any] = {}
    for arm_a, arm_b in pair_keys:
        selected = [row for row in rows if row["arm_a"] == arm_a and row["arm_b"] == arm_b]
        complete_pairs = [row for row in selected if row.get("both_records_present") is True]
        changes = [row["total_token_change_percent_b_vs_a"] for row in complete_pairs
                   if _is_number(row.get("total_token_change_percent_b_vs_a"))]
        both_solved = [row for row in complete_pairs if row.get("both_solved") is True]
        conditional_changes = [row["total_token_change_percent_b_vs_a"] for row in both_solved
                               if _is_number(row.get("total_token_change_percent_b_vs_a"))]
        key = f"{arm_a}__vs__{arm_b}"
        summaries[key] = {
            "arm_a": arm_a,
            "arm_b": arm_b,
            "planned_task_attempt_pair_count": len(selected),
            "both_records_present_count": len(complete_pairs),
            "missing_pair_record_count": len(selected) - len(complete_pairs),
            "solved_by_arm_a_only_count": sum(row.get("solved_by_arm_a_only") is True for row in complete_pairs),
            "solved_by_arm_b_only_count": sum(row.get("solved_by_arm_b_only") is True for row in complete_pairs),
            "both_solved_count": len(both_solved),
            "neither_solved_count": sum(row.get("arm_a_solved") is False and row.get("arm_b_solved") is False for row in complete_pairs),
            "all_pair_total_token_change_percent_b_vs_a": {
                "observed_count": len(changes),
                "missing_count": len(selected) - len(changes),
                "median_observed": statistics.median(changes) if changes else None,
                "sum_observed": sum(changes) if changes else None,
            },
            "both_solved_conditional_secondary_total_token_change_percent_b_vs_a": {
                "observed_count": len(conditional_changes),
                "missing_count": len(both_solved) - len(conditional_changes),
                "median_observed": statistics.median(conditional_changes) if conditional_changes else None,
                "sum_observed": sum(conditional_changes) if conditional_changes else None,
                "label": "secondary; conditioned on both arms solving the same task",
            },
            "interpretation": "Single attempts per task are descriptive; no confidence intervals or significance claims are computed.",
        }
    return summaries


def _summary_projection_errors(
    task_summary: Mapping[str, Any],
    task_id: str,
    planned_arms: Sequence[str],
    expected_attempt_count: int,
    rows: Sequence[Mapping[str, Any]],
    errors: list[dict[str, Any]],
    summary_path: Path,
) -> None:
    if task_summary.get("status") != "complete":
        _add_error(errors, "incomplete_task_summary", f"task summary status is {task_summary.get('status')!r}, expected 'complete'", task_id=task_id, path=str(summary_path))
    if _count(task_summary.get("attempt_count")) != expected_attempt_count:
        _add_error(errors, "task_summary_attempt_count_mismatch", f"summary attempt_count={task_summary.get('attempt_count')!r}; planned={expected_attempt_count}", task_id=task_id, path=str(summary_path))
    summary_task_ids = task_summary.get("task_ids")
    if not isinstance(summary_task_ids, list) or task_id not in summary_task_ids:
        _add_error(errors, "task_summary_task_id_mismatch", "summary task_ids does not include this planned task", task_id=task_id, path=str(summary_path))
    observed_arms = task_summary.get("arms")
    if not isinstance(observed_arms, list) or set(observed_arms) != set(planned_arms) or len(observed_arms) != len(set(observed_arms)):
        _add_error(errors, "task_summary_arm_mismatch", f"summary arms {observed_arms!r} differ from planned arms {list(planned_arms)!r}", task_id=task_id, path=str(summary_path))

    groups = task_summary.get("summary_by_arm")
    if not isinstance(groups, Mapping):
        _add_error(errors, "task_summary_missing_arm_metrics", "summary_by_arm is missing or is not an object", task_id=task_id, path=str(summary_path))
        return
    task_rows_by_arm = {arm: [row for row in rows if row.get("arm") == arm] for arm in planned_arms}
    for arm in planned_arms:
        summary = groups.get(arm)
        if not isinstance(summary, Mapping):
            _add_error(errors, "task_summary_missing_arm", f"summary_by_arm lacks {arm}", task_id=task_id, arm=arm, path=str(summary_path))
            continue
        arm_rows = task_rows_by_arm[arm]
        usage_by_row = [row.get("usage") if isinstance(row.get("usage"), Mapping) else {} for row in arm_rows]
        input_values = [_count(usage.get("input_tokens")) for usage in usage_by_row]
        cached_values = [_count(usage.get("cached_input_tokens")) for usage in usage_by_row]
        output_values = [_count(usage.get("output_tokens")) for usage in usage_by_row]
        total_values = [_count(usage.get("total_tokens")) for usage in usage_by_row]
        elapsed_values = [_number(row.get("elapsed_seconds")) for row in arm_rows]
        def observed_sum(values: Sequence[int | None]) -> int | None:
            observed_values = [value for value in values if value is not None]
            return sum(observed_values) if observed_values else None

        projections: dict[str, Any] = {
            "attempts": len(arm_rows),
            "solved": sum(row.get("solved") is True for row in arm_rows),
            "test_failures": sum(_object_at(row, "independent_test").get("status") == "failed" for row in arm_rows),
            "timeouts": sum(_object_at(row, "agent").get("timed_out") is True for row in arm_rows),
            "input_tokens_sum": sum(v for v in input_values if v is not None) if input_values and all(v is not None for v in input_values) else None,
            "input_tokens_sum_observed": observed_sum(input_values),
            "input_tokens_complete": bool(input_values) and all(v is not None for v in input_values),
            "cached_input_tokens_sum_observed": observed_sum(cached_values),
            "output_tokens_sum": sum(v for v in output_values if v is not None) if output_values and all(v is not None for v in output_values) else None,
            "output_tokens_sum_observed": observed_sum(output_values),
            "output_tokens_complete": bool(output_values) and all(v is not None for v in output_values),
            "total_tokens_sum": sum(v for v in total_values if v is not None) if total_values and all(v is not None for v in total_values) else None,
            "total_tokens_sum_observed": observed_sum(total_values),
            "total_tokens_complete": bool(total_values) and all(v is not None for v in total_values),
            "usage_observed_attempts": sum(usage.get("input_tokens") is not None or usage.get("output_tokens") is not None for usage in usage_by_row),
            "usage_missing_attempts": sum(usage.get("input_tokens") is None and usage.get("output_tokens") is None for usage in usage_by_row),
            "median_attempt_elapsed_seconds": round(statistics.median([v for v in elapsed_values if v is not None]), 6)
                if any(v is not None for v in elapsed_values) else None,
        }
        for name, expected in projections.items():
            if summary.get(name) != expected:
                _add_error(errors, "task_summary_projection_mismatch", f"{arm}.{name}: summary={summary.get(name)!r}, record-derived={expected!r}", task_id=task_id, arm=arm, path=str(summary_path))
    infrastructure_errors = sum(row.get("status") == "infrastructure_error" for row in rows)
    if task_summary.get("infrastructure_failure_count") != infrastructure_errors:
        _add_error(errors, "task_summary_projection_mismatch", f"infrastructure_failure_count: summary={task_summary.get('infrastructure_failure_count')!r}, record-derived={infrastructure_errors!r}", task_id=task_id, path=str(summary_path))


def build_report(output_root: str | Path, roster_path: str | Path) -> dict[str, Any]:
    """Build the complete audit report from a frozen plan and task output root.

    ``roster_path`` is the preregistered phase plan. ``output_root`` contains
    one benchmark run directory per planned task, keyed by task ID.
    """
    output_root = Path(output_root).expanduser().resolve()
    roster_path = Path(roster_path).expanduser().resolve()
    errors: list[dict[str, Any]] = []
    plan = _load_json(roster_path, errors, code="missing_or_invalid_roster")
    if not isinstance(plan, Mapping):
        return {
            "schema": SCHEMA,
            "complete": False,
            "preregistration": {"path": str(roster_path), "sha256": None},
            "output_root": str(output_root),
            "eligible_task_count": 0,
            "planned_attempt_count": 0,
            "recorded_attempt_count": 0,
            "audit_errors": errors,
            "records": [],
        }

    tasks = plan.get("tasks")
    if not isinstance(tasks, list):
        _add_error(errors, "invalid_roster_tasks", "preregistered plan must contain a tasks array", path=str(roster_path))
        tasks = []
    declared_task_count = plan.get("task_count")
    if declared_task_count is not None and _count(declared_task_count) != len(tasks):
        _add_error(errors, "roster_task_count_mismatch", f"plan task_count={declared_task_count!r}; tasks array has {len(tasks)} rows", path=str(roster_path))
    seen_task_ids: set[str] = set()
    task_definitions: dict[str, Mapping[str, Any]] = {}
    eligibility_rows: list[dict[str, Any]] = []
    expected_specs: list[dict[str, Any]] = []
    planned_arms: set[str] = set()
    valid_arms_by_task: dict[str, list[str]] = {}
    attempt_numbers_by_task: dict[str, list[int]] = {}

    for index, task in enumerate(tasks):
        if not isinstance(task, Mapping):
            _add_error(errors, "invalid_roster_task", f"task row {index} is not an object", path=str(roster_path))
            continue
        task_id = task.get("id")
        if not isinstance(task_id, str) or not task_id:
            _add_error(errors, "invalid_roster_task_id", f"task row {index} has no non-empty id", path=str(roster_path))
            continue
        if task_id in seen_task_ids:
            _add_error(errors, "duplicate_roster_task", f"task {task_id} appears more than once", task_id=task_id, path=str(roster_path))
            continue
        seen_task_ids.add(task_id)
        task_definitions[task_id] = task
        eligible = task.get("eligible") is True
        eligibility_rows.append({
            "task_id": task_id,
            "repository": _repo_name(task),
            "eligible": eligible,
            "status": task.get("status"),
            "reason": task.get("reason"),
        })
        if task.get("eligible") not in (True, False):
            _add_error(errors, "invalid_eligibility_flag", "eligible must be boolean", task_id=task_id, path=str(roster_path))
        if not eligible:
            continue
        arms = task.get("arms")
        if not isinstance(arms, list) or not arms or not all(isinstance(arm, str) and arm for arm in arms):
            _add_error(errors, "invalid_planned_arms", "eligible task must have a non-empty array of arm names", task_id=task_id, path=str(roster_path))
            continue
        if len(arms) != len(set(arms)):
            _add_error(errors, "duplicate_planned_arm", "eligible task contains duplicate arm names", task_id=task_id, path=str(roster_path))
            continue
        valid_arms_by_task[task_id] = list(arms)
        planned_arms.update(arms)
        try:
            attempt_numbers = _planned_attempt_numbers(task, plan)
        except ValueError as exc:
            _add_error(errors, "invalid_planned_attempts", str(exc), task_id=task_id, path=str(roster_path))
            continue
        attempt_numbers_by_task[task_id] = attempt_numbers
        for attempt in attempt_numbers:
            for arm in arms:
                expected_specs.append({
                    "task_id": task_id,
                    "repository": _repo_name(task),
                    "attempt": attempt,
                    "arm": arm,
                })

    records: list[dict[str, Any]] = []
    raw_records_by_key: dict[tuple[str, int, str], Mapping[str, Any]] = {}
    task_dir_by_id: dict[str, Path] = {}
    expected_by_task: dict[str, list[dict[str, Any]]] = {}
    for spec in expected_specs:
        expected_by_task.setdefault(spec["task_id"], []).append(spec)

    for task_id, task in task_definitions.items():
        if task.get("eligible") is not True:
            continue
        task_root = output_root / task_id
        task_dir_by_id[task_id] = task_root
        declared_output_dir = task.get("output_dir")
        if isinstance(declared_output_dir, str) and declared_output_dir:
            declared_path = Path(declared_output_dir).expanduser()
            if not declared_path.is_absolute():
                declared_path = _project_root() / declared_path
            if declared_path.resolve() != task_root.resolve():
                _add_error(errors, "planned_output_root_mismatch", f"plan output_dir {str(declared_path.resolve())} does not match CLI task path {str(task_root.resolve())}", task_id=task_id, path=str(roster_path))
        jsonl, nested, nested_paths = _read_task_records(task_root, task_id, errors)
        summary_path = task_root / "summary.json"
        task_summary = _load_json(summary_path, errors, code="missing_or_invalid_task_summary", task_id=task_id)

        task_plan_arms = valid_arms_by_task.get(task_id, [])
        task_specs = expected_by_task.get(task_id, [])
        task_expected_count = len(task_specs)
        for source_name, source_map in (("results.jsonl", jsonl), ("nested record.json", nested)):
            for ident, record in source_map.items():
                if ident[0] != task_id:
                    _add_error(errors, "record_task_id_mismatch", f"record task id {ident[0]!r} is stored under {task_id}", task_id=task_id, arm=ident[2], attempt=ident[1])
                if ident not in {(s["task_id"], s["attempt"], s["arm"]) for s in task_specs}:
                    _add_error(errors, "unexpected_attempt", f"observed {source_name} record is not in the preregistered attempt roster: {ident}", task_id=task_id, arm=ident[2], attempt=ident[1])

        for spec in task_specs:
            ident = (task_id, spec["attempt"], spec["arm"])
            from_jsonl = jsonl.get(ident)
            from_nested = nested.get(ident)
            if from_jsonl is None and from_nested is None:
                record_projection = {
                    "task_id": task_id,
                    "repository": spec["repository"],
                    "arm": spec["arm"],
                    "attempt": spec["attempt"],
                    "record_status": "missing",
                    "solved": False,
                    "agent_status": None,
                    "agent_timed_out": False,
                    "test_status": None,
                    "apply_status": None,
                    "error": {"type": "MissingAttemptRecord", "message": "no results.jsonl row or nested record.json"},
                    "input_tokens": None,
                    "cached_input_tokens": None,
                    "uncached_input_tokens": None,
                    "output_tokens": None,
                    "total_tokens": None,
                    "usage_missing": True,
                    "agent_wall_seconds": None,
                    "attempt_elapsed_seconds": None,
                    "pack_present": None,
                    "pack_tokens": None,
                    "pack_total_seconds": None,
                    "retrieval_seconds": None,
                    "evaluation_seconds": None,
                    "pack_text_sha256": None,
                    "candidate_pool_sha256": None,
                    "candidate_problem_sha256": None,
                    "raw_token_projection": {"status": "not_available", "errors": []},
                    "codex_log_audit": {"status": "not_available"},
                    "record_sources": [],
                    "results_jsonl_present": False,
                    "nested_record_present": False,
                    "record_projection_match": None,
                    "nested_record_path": None,
                }
                records.append(record_projection)
                continue

            if from_jsonl is None or from_nested is None:
                _add_error(
                    errors,
                    "missing_record_store_projection",
                    "planned attempt is present in only one of results.jsonl and nested record.json",
                    task_id=task_id,
                    arm=spec["arm"],
                    attempt=spec["attempt"],
                    path=str(nested_paths.get(ident, task_root / "results.jsonl")),
                )

            projection_match = from_jsonl == from_nested if from_jsonl is not None and from_nested is not None else None
            if projection_match is False:
                _add_error(errors, "record_projection_mismatch", "results.jsonl and nested record.json differ", task_id=task_id, arm=spec["arm"], attempt=spec["attempt"], path=str(nested_paths.get(ident, task_root / "results.jsonl")))
            source = "nested record.json" if from_nested is not None else "results.jsonl"
            record = from_nested if from_nested is not None else from_jsonl
            assert record is not None
            raw_records_by_key[ident] = record
            compact = _compact_attempt(
                record,
                task_root=task_root,
                nested_path=nested_paths.get(ident),
                projection_match=projection_match,
            )
            compact["repository"] = spec["repository"]
            compact["record_sources"] = (
                (["results.jsonl"] if from_jsonl is not None else [])
                + (["nested record.json"] if from_nested is not None else [])
            )
            compact["results_jsonl_present"] = from_jsonl is not None
            compact["nested_record_present"] = from_nested is not None
            records.append(compact)

        if isinstance(task_summary, Mapping):
            task_rows = [raw_records_by_key[key] for key in raw_records_by_key if key[0] == task_id]
            _summary_projection_errors(
                task_summary,
                task_id,
                task_plan_arms,
                task_expected_count,
                task_rows,
                errors,
                summary_path,
            )
            recorded_count = len(jsonl)
            if recorded_count != task_expected_count:
                _add_error(errors, "task_results_count_mismatch", f"results.jsonl contains {recorded_count} records; preregistered count is {task_expected_count}", task_id=task_id, path=str(task_root / "results.jsonl"))

    planned_task_ids = set(task_definitions)
    # Replication plans register dispatcher logs alongside task directories.
    # Exempt only the exact registered direct child, never an arbitrary name.
    registered_log_directory = None
    dispatcher = plan.get("dispatcher")
    if isinstance(dispatcher, Mapping):
        log_directory = dispatcher.get("stdout_stderr_directory")
        if isinstance(log_directory, str) and log_directory:
            candidate = Path(log_directory).expanduser()
            if not candidate.is_absolute():
                candidate = _project_root() / candidate
            candidate = candidate.resolve()
            if candidate.parent == output_root and candidate.name not in planned_task_ids:
                registered_log_directory = candidate
    if output_root.is_dir():
        for child in output_root.iterdir():
            if child.is_dir() and child.name not in planned_task_ids and child.resolve() != registered_log_directory:
                _add_error(errors, "unexpected_task_output_directory", "output root contains a directory absent from the preregistered task roster", path=str(child))

    # The two stores mirror one attempt. Retain all unexpected identities as
    # extra rows rather than silently discarding them from the audit.
    for task_id, task_root in task_dir_by_id.items():
        jsonl, nested, nested_paths = _read_task_records(task_root, task_id, [])
        task_plan_keys = {
            (spec["task_id"], spec["attempt"], spec["arm"])
            for spec in expected_by_task.get(task_id, [])
        }
        extra_keys = (set(jsonl) | set(nested)) - task_plan_keys
        for ident in sorted(extra_keys):
            record = nested.get(ident) or jsonl.get(ident)
            if record is None:
                continue
            projection_match = jsonl.get(ident) == nested.get(ident) if ident in jsonl and ident in nested else None
            compact = _compact_attempt(
                record,
                task_root=task_root,
                nested_path=nested_paths.get(ident),
                projection_match=projection_match,
            )
            compact["repository"] = _repo_name(task_definitions[task_id])
            compact["unexpected"] = True
            compact["record_sources"] = (
                (["results.jsonl"] if ident in jsonl else [])
                + (["nested record.json"] if ident in nested else [])
            )
            compact["results_jsonl_present"] = ident in jsonl
            compact["nested_record_present"] = ident in nested
            records.append(compact)

    # Preserve records that arrived only in either store even if another source
    # had a duplicate identity. Such duplicates are audit errors above.
    rows_by_key: dict[tuple[str, int, str], Mapping[str, Any]] = {}
    for row in records:
        ident = _identity(row)
        if ident is not None and row.get("record_status") != "missing" and not row.get("unexpected"):
            rows_by_key[ident] = row

    task_comparisons: list[dict[str, Any]] = []
    for task_id, task in task_definitions.items():
        if task.get("eligible") is not True:
            continue
        arms = valid_arms_by_task.get(task_id, [])
        for attempt in attempt_numbers_by_task.get(task_id, []):
            for arm_a, arm_b in itertools.combinations(arms, 2):
                task_comparisons.append(_pair_record(task_id, _repo_name(task), attempt, arm_a, arm_b, rows_by_key))

    arm_names = sorted(planned_arms)
    by_arm: dict[str, Any] = {}
    by_repository_and_arm: dict[str, dict[str, Any]] = {}
    for arm in arm_names:
        arm_specs = [spec for spec in expected_specs if spec["arm"] == arm]
        arm_rows = [row for row in records if row.get("arm") == arm and not row.get("unexpected")]
        by_arm[arm] = _arm_metrics(arm_rows, len(arm_specs), len({spec["task_id"] for spec in arm_specs}))
    repositories = sorted({_repo_name(task) for task in task_definitions.values()})
    for repo in repositories:
        by_repository_and_arm[repo] = {}
        for arm in arm_names:
            repo_specs = [spec for spec in expected_specs if spec["repository"] == repo and spec["arm"] == arm]
            if not repo_specs:
                continue
            repo_rows = [row for row in records if row.get("repository") == repo and row.get("arm") == arm and not row.get("unexpected")]
            by_repository_and_arm[repo][arm] = _arm_metrics(
                repo_rows,
                len(repo_specs),
                len({spec["task_id"] for spec in repo_specs}),
            )

    raw_token_mismatch_count = sum(
        1 for row in records
        if row.get("raw_token_projection", {}).get("status") == "mismatch"
    )
    codex_log_mismatch_count = sum(
        1 for row in records
        if row.get("codex_log_audit", {}).get("status") == "mismatch"
    )
    codex_log_issue_count = sum(
        1 for row in records
        if row.get("codex_log_audit", {}).get("status") not in ("match", "not_applicable", "not_available")
    )
    projection_mismatch_count = sum(row.get("record_projection_match") is False for row in records)
    record_store_issue_count = sum(
        row.get("record_status") != "missing"
        and not row.get("unexpected")
        and (row.get("record_projection_match") is False or len(row.get("record_sources", [])) != 2)
        for row in records
    )
    for row in records:
        token_projection = row.get("raw_token_projection")
        if isinstance(token_projection, Mapping) and token_projection.get("status") == "mismatch":
            _add_error(
                errors,
                "raw_token_projection_mismatch",
                "; ".join(token_projection.get("errors", [])),
                task_id=row.get("task_id"),
                arm=row.get("arm"),
                attempt=row.get("attempt"),
            )
        log_audit = row.get("codex_log_audit")
        if isinstance(log_audit, Mapping) and log_audit.get("status") not in ("not_applicable", "match", "not_available"):
            _add_error(
                errors,
                "codex_log_parse_mismatch",
                f"Codex runner log audit status: {log_audit.get('status')}",
                task_id=row.get("task_id"),
                arm=row.get("arm"),
                attempt=row.get("attempt"),
                path=log_audit.get("path"),
            )
    planned_attempt_count = len(expected_specs)
    observed_expected_count = sum(
        row.get("record_status") != "missing" and not row.get("unexpected")
        for row in records
    )
    eligible_count = sum(row["eligible"] for row in eligibility_rows)
    complete = (
        not errors
        and observed_expected_count == planned_attempt_count
        and len(eligibility_rows) == len(tasks)
    )
    report = {
        "schema": SCHEMA,
        "phase": plan.get("phase", plan.get("name")),
        "complete": complete,
        "output_root": str(output_root),
        "preregistration": {
            "path": str(roster_path),
            "sha256": hashlib.sha256(roster_path.read_bytes()).hexdigest() if roster_path.is_file() else None,
            "schema": plan.get("schema"),
        },
        "eligibility": {
            "roster_task_count": len(eligibility_rows),
            "eligible_task_count": eligible_count,
            "ineligible_task_count": len(eligibility_rows) - eligible_count,
            "tasks": eligibility_rows,
        },
        "planned_arm_names": arm_names,
        "planned_attempt_count": planned_attempt_count,
        "recorded_expected_attempt_count": observed_expected_count,
        "missing_expected_attempt_count": planned_attempt_count - observed_expected_count,
        "raw_token_projection_mismatch_count": raw_token_mismatch_count,
        "codex_log_parse_mismatch_count": codex_log_mismatch_count,
        "codex_log_audit_issue_count": codex_log_issue_count,
        "record_store_projection_mismatch_count": projection_mismatch_count,
        "record_store_projection_issue_count": record_store_issue_count,
        "by_arm": by_arm,
        "by_repository_and_arm": by_repository_and_arm,
        "matched_task_comparisons": {
            "records": task_comparisons,
            "summary": _comparison_summary(task_comparisons),
            "both_solved_token_comparison_is_secondary": True,
        },
        "records": records,
        "audit_errors": errors,
        "interpretation_notes": [
            "All planned eligible attempts remain in solve and token denominators; a missing result is not treated as a solved attempt or zero token usage.",
            "Cached input is a subset of input and is never added to total tokens again.",
            "Token totals equal input plus output when both are observed; missing usage is reported, not imputed.",
            "Both-solved token comparisons are secondary and conditional on both arms solving the task.",
            "Single attempts per task are descriptive; this report computes no confidence intervals, significance tests, or general solve-equivalence claims.",
            "Model tokens, pack tokens, elapsed time, and measured dollar cost are distinct quantities.",
            "This auditor reads summaries, record.json, results.jsonl, and Codex runner.stdout.log only; it does not open implementation patches.",
        ],
    }
    return report


def render_markdown(report: Mapping[str, Any]) -> str:
    eligibility = report.get("eligibility", {})
    lines = [
        "# Broad native evaluation audit",
        "",
        f"- Complete: **{report.get('complete')}**",
        f"- Eligible tasks: **{eligibility.get('eligible_task_count', 0)}/{eligibility.get('roster_task_count', 0)}**",
        f"- Planned attempts: **{report.get('planned_attempt_count', 0)}**; recorded: **{report.get('recorded_expected_attempt_count', 0)}**; missing: **{report.get('missing_expected_attempt_count', 0)}**",
        f"- Audit errors: **{len(report.get('audit_errors', []))}**; raw token projection mismatches: **{report.get('raw_token_projection_mismatch_count', 0)}**; Codex log parse mismatches: **{report.get('codex_log_parse_mismatch_count', 0)}**; Codex log audit issues: **{report.get('codex_log_audit_issue_count', 0)}**",
        "",
        "All-attempt results by repository and arm:",
        "",
        "| Repository | Arm | Solved tasks / planned tasks | Total tokens observed / planned attempts | Tokens per solved task | Agent wall seconds (median) | Pack tokens (observed sum) | Pack seconds (median) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    repo_summary = report.get("by_repository_and_arm", {})
    if isinstance(repo_summary, Mapping):
        for repo, arms in repo_summary.items():
            if not isinstance(arms, Mapping):
                continue
            for arm, item in arms.items():
                metrics = item.get("per_attempt_metrics", {})
                total = metrics.get("total_tokens", {})
                wall = metrics.get("agent_wall_seconds", {})
                pack_tokens = metrics.get("pack_tokens", {})
                pack_seconds = metrics.get("pack_total_seconds", {})
                solved = f"{item.get('solved_task_count')}/{item.get('planned_task_count')}"
                total_text = f"{total.get('sum_observed')} / {item.get('planned_attempt_count')} ({total.get('observed_count')} observed)"
                tokens_per_solve = item.get("tokens_per_solved_task")
                if tokens_per_solve is None:
                    tokens_per_solve_text = "n/a (0 solved)" if item.get("solved_task_count") == 0 else "incomplete"
                else:
                    tokens_per_solve_text = str(tokens_per_solve)
                lines.append(
                    f"| {repo} | {arm} | {solved} | {total_text} | {tokens_per_solve_text} | "
                    f"{wall.get('median_observed')} | {pack_tokens.get('sum_observed')} | {pack_seconds.get('median_observed')} |"
                )
    lines.extend(["", "Pairwise solve counts include tasks solved by only one arm. Both-solved-only token deltas are secondary. Single observations per task are descriptive, without confidence intervals or significance claims.", ""])
    errors = report.get("audit_errors", [])
    if errors:
        lines.extend(["Audit errors:", ""])
        for error in errors[:50]:
            lines.append(f"- `{error.get('code')}`: {error.get('message')}" + (f" ({error.get('task_id')})" if error.get("task_id") else ""))
        if len(errors) > 50:
            lines.append(f"- … and {len(errors) - 50} more; see JSON report.")
        lines.append("")
    return "\n".join(lines)


def write_report(output_root: str | Path, roster_path: str | Path) -> tuple[Path, Path, dict[str, Any]]:
    output_root = Path(output_root).expanduser().resolve()
    report = build_report(output_root, roster_path)
    output_root.mkdir(parents=True, exist_ok=True)
    json_path = output_root / REPORT_JSON
    markdown_path = output_root / REPORT_MARKDOWN
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    markdown_path.write_text(render_markdown(report), encoding="utf-8")
    return json_path, markdown_path, report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_root", type=Path, help="phase output root containing <task-id>/ task run directories")
    parser.add_argument("roster", type=Path, help="immutable preregistered phase plan JSON")
    args = parser.parse_args()
    json_path, markdown_path, report = write_report(args.output_root, args.roster)
    print(json.dumps({
        "json": str(json_path),
        "markdown": str(markdown_path),
        "complete": report["complete"],
        "planned_attempts": report["planned_attempt_count"],
        "recorded_attempts": report["recorded_expected_attempt_count"],
        "audit_errors": len(report["audit_errors"]),
    }, indent=2))
    return 0 if report["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
