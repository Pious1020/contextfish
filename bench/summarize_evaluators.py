"""Summarize source-evidence evaluator comparison reports.

The summary preserves every planned task, including failed or missing arms.
Paired treatment deltas compare each evaluator with baseline under the same
retriever, selector, and task. This measures source-evidence selection, not
coding success.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
from typing import Any, Mapping, Sequence


SUMMARY_SCHEMA = "contextfish.evaluator-comparison-summary.v1"


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _validated_count(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _evidence_metrics(row: Mapping[str, Any], field: str, *, required: bool = False) -> dict[str, Any] | None:
    raw = row.get(field)
    if raw is None:
        if required:
            raise ValueError(f"successful result omitted {field}")
        return None
    if not isinstance(raw, Mapping):
        raise ValueError(f"{field} must be an object or null")
    matched = _validated_count(raw.get("matched_requirements"), f"{field}.matched_requirements")
    count = _validated_count(raw.get("requirement_count"), f"{field}.requirement_count")
    if matched > count:
        raise ValueError(f"{field}.matched_requirements exceeds requirement_count")
    weighted = raw.get("weighted_recall")
    if not _is_number(weighted) or float(weighted) < 0 or float(weighted) > 1:
        raise ValueError(f"{field}.weighted_recall must be between 0 and 1")
    identifiers: list[str] = []
    missed: list[str] = []
    details = raw.get("requirements", [])
    if details is not None:
        if not isinstance(details, list):
            raise ValueError(f"{field}.requirements must be an array")
        for item in details:
            if not isinstance(item, Mapping):
                raise ValueError(f"{field}.requirements entries must be objects")
            ident = item.get("id")
            if isinstance(ident, str) and ident:
                identifiers.append(ident)
                if item.get("matched") is False:
                    missed.append(ident)
    ids = raw.get("matched_ids")
    missed_ids = raw.get("missed_ids")
    if isinstance(ids, list) and all(isinstance(item, str) for item in ids):
        identifiers = sorted(set(identifiers) | set(ids))
    if isinstance(missed_ids, list) and all(isinstance(item, str) for item in missed_ids):
        missed = sorted(set(missed) | set(missed_ids))
    return {
        "matched": matched,
        "count": count,
        "weighted_recall": float(weighted),
        "ids": sorted(set(identifiers)),
        "missed_ids": sorted(set(missed)),
    }


def _metric_distribution(values: Sequence[Any]) -> dict[str, Any]:
    observed = [float(value) for value in values if _is_number(value)]
    return {
        "observed_count": len(observed),
        "missing_count": len(values) - len(observed),
        "mean": statistics.fmean(observed) if observed else None,
        "median": statistics.median(observed) if observed else None,
        "min": min(observed) if observed else None,
        "max": max(observed) if observed else None,
        "sum_observed": sum(observed) if observed else None,
    }


def _task_ids(report: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> list[str]:
    plan = report.get("plan", {})
    tasks = plan.get("tasks", []) if isinstance(plan, Mapping) else []
    if tasks:
        if not isinstance(tasks, list):
            raise ValueError("plan.tasks must be an array")
        ids = [task.get("id") for task in tasks if isinstance(task, Mapping)]
        if len(ids) != len(tasks) or any(not isinstance(item, str) or not item for item in ids):
            raise ValueError("plan.tasks entries need string IDs")
    else:
        ids = [row.get("task_id") for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("planned task IDs must be unique")
    return ids


def _selector_names(report: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> list[str]:
    plan = report.get("plan", {})
    names: list[str] = []
    if isinstance(plan, Mapping):
        selectors = plan.get("selectors", [])
        if selectors:
            if not isinstance(selectors, list) or not all(isinstance(item, str) for item in selectors):
                raise ValueError("plan.selectors must be an array of strings")
            names.extend(selectors)
        stockfish = plan.get("stockfish_selector")
        if isinstance(stockfish, str) and stockfish:
            names.append(stockfish)
    names.extend(str(row.get("selector")) for row in rows if row.get("selector") is not None)
    return list(dict.fromkeys(names))


def _evaluator_names(report: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> list[str]:
    plan = report.get("plan", {})
    names: list[str] = []
    if isinstance(plan, Mapping):
        evaluators = plan.get("evaluators", [])
        if evaluators:
            if not isinstance(evaluators, list) or not all(isinstance(item, str) for item in evaluators):
                raise ValueError("plan.evaluators must be an array of strings")
            names.extend(evaluators)
    names.extend(str(row.get("evaluator")) for row in rows if row.get("evaluator") is not None)
    return list(dict.fromkeys(names))


def _retriever_name(row: Mapping[str, Any]) -> str:
    # Round-one reports predate retriever policies and represent the baseline.
    name = row.get("retriever", "baseline")
    if not isinstance(name, str) or not name:
        raise ValueError("each result retriever must be a non-empty string")
    return name


def _retriever_names(report: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> list[str]:
    plan = report.get("plan", {})
    names: list[str] = []
    if isinstance(plan, Mapping):
        retrievers = plan.get("retrievers", [])
        if retrievers:
            if not isinstance(retrievers, list) or not all(isinstance(item, str) and item for item in retrievers):
                raise ValueError("plan.retrievers must be an array of non-empty strings")
            names.extend(retrievers)
    names.extend(_retriever_name(row) for row in rows)
    if not names:
        names.append("baseline")
    return list(dict.fromkeys(names))


def _task_profiles(rows: Sequence[Mapping[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    # Evidence denominators are task facts, but pool availability belongs to a
    # retrieval policy. Keeping one profile per policy/task prevents a stronger
    # pool from masking an unavailable requirement under another retriever.
    profiles: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        task_id = row.get("task_id")
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("each result needs a task_id")
        retriever = _retriever_name(row)
        profile = profiles.setdefault((retriever, task_id), {
            "positive_count": None,
            "positive_ids": set(),
            "negative_count": None,
            "negative_ids": set(),
            "pool_positive_weighted": None,
            "pool_positive_matched": None,
            "pool_positive_count": None,
            "pool_negative_weighted": None,
        })
        status = row.get("status")
        successful = status == "ok"
        positive = _evidence_metrics(row, "positive_evidence", required=successful)
        pool_positive = _evidence_metrics(row, "candidate_pool_evidence_availability")
        negative = _evidence_metrics(row, "negative_evidence")
        pool_negative = _evidence_metrics(row, "candidate_pool_negative_evidence_availability")
        for label, metric, count_key, ids_key in (
            ("positive", positive, "positive_count", "positive_ids"),
            ("negative", negative, "negative_count", "negative_ids"),
        ):
            if metric is None:
                continue
            previous = profile[count_key]
            if previous is not None and previous != metric["count"]:
                raise ValueError(f"{label} evidence denominator changed for {retriever}/{task_id}")
            profile[count_key] = metric["count"]
            profile[ids_key].update(metric["ids"])
        for label, metric, value_key, hits_key in (
            ("positive", pool_positive, "pool_positive_weighted", "pool_positive_matched"),
            ("negative", pool_negative, "pool_negative_weighted", None),
        ):
            if metric is None:
                continue
            previous = profile[value_key]
            current = metric["weighted_recall"]
            if previous is not None and not math.isclose(previous, current, abs_tol=1e-12):
                raise ValueError(f"{label} pool availability changed for {retriever}/{task_id}")
            profile[value_key] = current
            if hits_key:
                if profile[hits_key] is not None and profile[hits_key] != metric["matched"]:
                    raise ValueError(f"positive pool hits changed for {retriever}/{task_id}")
                profile[hits_key] = metric["matched"]
                if profile["pool_positive_count"] is not None and profile["pool_positive_count"] != metric["count"]:
                    raise ValueError(f"positive pool denominator changed for {retriever}/{task_id}")
                profile["pool_positive_count"] = metric["count"]
    return profiles


def _case_record(
    task_id: str,
    retriever: str,
    row: Mapping[str, Any] | None,
    profile: Mapping[str, Any],
) -> dict[str, Any]:
    status = str(row.get("status", "unknown")) if row is not None else "missing"
    is_success = status == "ok"
    positive = _evidence_metrics(row, "positive_evidence", required=is_success) if row is not None else None
    negative = _evidence_metrics(row, "negative_evidence") if row is not None else None
    pool_positive = _evidence_metrics(row, "candidate_pool_evidence_availability") if row is not None else None
    pool_negative = _evidence_metrics(row, "candidate_pool_negative_evidence_availability") if row is not None else None
    positive_misses = positive["missed_ids"] if positive is not None else []
    negative_misses = negative["missed_ids"] if negative is not None else []
    return {
        "task_id": task_id,
        "retriever": retriever,
        "status": status,
        "record_present": row is not None,
        "error_type": row.get("error_type") if row is not None else None,
        "error": row.get("error") if row is not None else None,
        "positive_weighted_recall": positive["weighted_recall"] if positive is not None else (0.0 if not is_success else None),
        "positive_required_hits": positive["matched"] if positive is not None else 0,
        "positive_required_count": positive["count"] if positive is not None else profile.get("positive_count"),
        "positive_missed_ids": positive_misses,
        "inferred_unhit_positive_ids": sorted(profile.get("positive_ids", set())) if not is_success else [],
        "negative_weighted_capture": negative["weighted_recall"] if negative is not None else (0.0 if not is_success else None),
        "negative_missed_ids": negative_misses,
        "inferred_unhit_negative_ids": sorted(profile.get("negative_ids", set())) if not is_success else [],
        "pool_availability_ceiling": pool_positive["weighted_recall"] if pool_positive is not None else profile.get("pool_positive_weighted"),
        "pool_availability_required_hits": pool_positive["matched"] if pool_positive is not None else profile.get("pool_positive_matched"),
        "pool_availability_required_count": pool_positive["count"] if pool_positive is not None else profile.get("pool_positive_count"),
        "pool_negative_capture_ceiling": pool_negative["weighted_recall"] if pool_negative is not None else profile.get("pool_negative_weighted"),
        "tokens": row.get("tokens") if is_success and row is not None and _is_number(row.get("tokens")) else None,
        "evaluation_seconds": row.get("evaluation_seconds") if is_success and row is not None and _is_number(row.get("evaluation_seconds")) else None,
        "pack_total_seconds": row.get("pack_total_seconds") if is_success and row is not None and _is_number(row.get("pack_total_seconds")) else None,
        "retrieval_seconds": row.get("retrieval_seconds") if row is not None and _is_number(row.get("retrieval_seconds")) else None,
        "planned_retrieval_seconds": row.get("planned_retrieval_seconds") if row is not None and _is_number(row.get("planned_retrieval_seconds")) else None,
        "harness_total_seconds": row.get("harness_total_seconds") if row is not None and _is_number(row.get("harness_total_seconds")) else None,
    }


def _group_summary(
    retriever: str,
    evaluator: str,
    selector: str,
    task_ids: Sequence[str],
    rows_by_task: Mapping[str, Mapping[str, Any]],
    profiles: Mapping[tuple[str, str], Mapping[str, Any]],
) -> dict[str, Any]:
    cases = [
        _case_record(task_id, retriever, rows_by_task.get(task_id), profiles.get((retriever, task_id), {}))
        for task_id in task_ids
    ]
    positive_scores = [float(case["positive_weighted_recall"] or 0.0) for case in cases]
    positive_hits = sum(int(case["positive_required_hits"] or 0) for case in cases)
    known_positive_count = sum(
        int(case["positive_required_count"])
        for case in cases
        if isinstance(case["positive_required_count"], int)
    )
    known_positive_tasks = sum(isinstance(case["positive_required_count"], int) for case in cases)
    pool_values = [case["pool_availability_ceiling"] for case in cases if _is_number(case["pool_availability_ceiling"])]
    pool_hits = sum(
        int(case["pool_availability_required_hits"])
        for case in cases
        if isinstance(case["pool_availability_required_hits"], int)
    )
    pool_count = sum(
        int(case["pool_availability_required_count"])
        for case in cases
        if isinstance(case["pool_availability_required_count"], int)
    )
    negative_cases = [
        case for case in cases
        if profiles.get((retriever, case["task_id"]), {}).get("negative_count") is not None
    ]
    negative_scores = [float(case["negative_weighted_capture"] or 0.0) for case in negative_cases]
    negative_hits = 0
    negative_count = 0
    for case in negative_cases:
        row = rows_by_task.get(case["task_id"])
        negative = _evidence_metrics(row, "negative_evidence") if row is not None else None
        if negative is not None:
            negative_hits += negative["matched"]
        count = profiles.get((retriever, case["task_id"]), {}).get("negative_count")
        if isinstance(count, int):
            negative_count += count
    planned_count = len(task_ids)
    errors = [case for case in cases if case["status"] != "ok"]
    return {
        "retriever": retriever,
        "evaluator": evaluator,
        "selector": selector,
        "planned_task_count": planned_count,
        "recorded_task_count": sum(bool(case["record_present"]) for case in cases),
        "success_count": sum(case["status"] == "ok" for case in cases),
        "error_count": sum(case["status"] == "error" for case in cases),
        "missing_count": sum(case["status"] == "missing" for case in cases),
        "other_non_success_count": sum(case["status"] not in {"ok", "error", "missing"} for case in cases),
        "weighted_macro_recall": {
            "value": sum(positive_scores) / planned_count if planned_count else None,
            "task_count": planned_count,
            "task_count_with_known_denominator": known_positive_tasks,
            "unscored_task_ids": [case["task_id"] for case in cases if case["positive_required_count"] is None],
        },
        "raw_required_hits": {
            "matched": positive_hits,
            "required": known_positive_count,
            "recall": positive_hits / known_positive_count if known_positive_count else None,
            "task_count_with_known_denominator": known_positive_tasks,
            "planned_task_count": planned_count,
        },
        "candidate_pool_availability_ceiling": {
            "weighted_macro_recall": sum(float(value) for value in pool_values) / len(pool_values) if pool_values else None,
            "task_count_with_pool_measure": len(pool_values),
            "matched": pool_hits,
            "required": pool_count,
            "recall": pool_hits / pool_count if pool_count else None,
        },
        "negative_evidence_capture": {
            "weighted_macro_recall": sum(negative_scores) / len(negative_scores) if negative_scores else None,
            "task_count_with_negative_evidence": len(negative_cases),
            "matched": negative_hits,
            "required": negative_count,
            "recall": negative_hits / negative_count if negative_count else None,
        },
        "tokens": _metric_distribution([case["tokens"] for case in cases]),
        "evaluation_seconds": _metric_distribution([case["evaluation_seconds"] for case in cases]),
        "pack_total_seconds": _metric_distribution([case["pack_total_seconds"] for case in cases]),
        "retrieval_seconds": _metric_distribution([case["retrieval_seconds"] for case in cases]),
        "planned_retrieval_seconds": _metric_distribution([case["planned_retrieval_seconds"] for case in cases]),
        "harness_total_seconds": _metric_distribution([case["harness_total_seconds"] for case in cases]),
        "non_success_cases": errors,
        "cases": cases,
    }


def _paired_summary(
    treatment: Mapping[str, Any],
    baseline: Mapping[str, Any] | None,
    task_ids: Sequence[str],
    profiles: Mapping[tuple[str, str], Mapping[str, Any]],
) -> dict[str, Any]:
    retriever = treatment["retriever"]
    selector = treatment["selector"]
    evaluator = treatment["evaluator"]
    treatment_cases = {case["task_id"]: case for case in treatment["cases"]}
    baseline_cases = {case["task_id"]: case for case in baseline["cases"]} if baseline else {}
    pairs: list[dict[str, Any]] = []
    metric_names = (
        "weighted_recall_delta",
        "required_hits_delta",
        "negative_capture_delta",
        "pool_availability_delta",
        "tokens_delta",
        "evaluation_seconds_delta",
        "pack_total_seconds_delta",
        "retrieval_seconds_delta",
    )
    for task_id in task_ids:
        treatment_case = treatment_cases.get(task_id)
        baseline_case = baseline_cases.get(task_id)
        profile = profiles.get((retriever, task_id), {})
        treatment_case = treatment_case or _case_record(task_id, retriever, None, profile)
        baseline_case = baseline_case or _case_record(task_id, retriever, None, profile)

        def delta(key: str) -> float | None:
            left, right = treatment_case.get(key), baseline_case.get(key)
            if _is_number(left) and _is_number(right):
                return float(left) - float(right)
            return None

        pos_count_known = profile.get("positive_count") is not None
        neg_count_known = profile.get("negative_count") is not None
        delta_values: dict[str, float | None] = {
            "weighted_recall_delta": delta("positive_weighted_recall") if pos_count_known else None,
            "required_hits_delta": delta("positive_required_hits") if pos_count_known else None,
            "negative_capture_delta": delta("negative_weighted_capture") if neg_count_known else None,
            "pool_availability_delta": delta("pool_availability_ceiling"),
            "tokens_delta": delta("tokens"),
            "evaluation_seconds_delta": delta("evaluation_seconds"),
            "pack_total_seconds_delta": delta("pack_total_seconds"),
            "retrieval_seconds_delta": delta("retrieval_seconds"),
        }
        pairs.append({
            "task_id": task_id,
            "retriever": retriever,
            "baseline_status": baseline_case["status"],
            "treatment_status": treatment_case["status"],
            "baseline_record_present": baseline_case["record_present"],
            "treatment_record_present": treatment_case["record_present"],
            "baseline_error_type": baseline_case["error_type"],
            "baseline_error": baseline_case["error"],
            "treatment_error_type": treatment_case["error_type"],
            "treatment_error": treatment_case["error"],
            "baseline_positive_missed_ids": baseline_case["positive_missed_ids"],
            "treatment_positive_missed_ids": treatment_case["positive_missed_ids"],
            "baseline_inferred_unhit_positive_ids": baseline_case["inferred_unhit_positive_ids"],
            "treatment_inferred_unhit_positive_ids": treatment_case["inferred_unhit_positive_ids"],
            "baseline_negative_missed_ids": baseline_case["negative_missed_ids"],
            "treatment_negative_missed_ids": treatment_case["negative_missed_ids"],
            **delta_values,
        })
    observed_baseline = [case for case in pairs if case["baseline_record_present"]]
    observed_treatment = [case for case in pairs if case["treatment_record_present"]]
    return {
        "retriever": retriever,
        "baseline_evaluator": "baseline",
        "treatment_evaluator": evaluator,
        "selector": selector,
        "planned_pair_count": len(pairs),
        "both_records_present_count": sum(
            case["baseline_record_present"] and case["treatment_record_present"] for case in pairs
        ),
        "missing_baseline_count": len(pairs) - len(observed_baseline),
        "missing_treatment_count": len(pairs) - len(observed_treatment),
        "delta_distributions": {
            key: _metric_distribution([pair[key] for pair in pairs])
            for key in metric_names
        },
        "cases": pairs,
    }


def summarize(report: Mapping[str, Any], *, label: str | None = None) -> dict[str, Any]:
    """Build aggregate and paired metrics without dropping failed/missing arms."""

    if not isinstance(report, Mapping):
        raise ValueError("comparison report must be an object")
    rows = report.get("results")
    if not isinstance(rows, list) or any(not isinstance(row, Mapping) for row in rows):
        raise ValueError("comparison report results must be an array of objects")
    plan = report.get("plan", {})
    if not isinstance(plan, Mapping):
        raise ValueError("comparison report plan must be an object")
    task_ids = _task_ids(report, rows)
    evaluators = _evaluator_names(report, rows)
    selectors = _selector_names(report, rows)
    retrievers = _retriever_names(report, rows)
    identity_rows: dict[tuple[str, str, str, str], Mapping[str, Any]] = {}
    for row in rows:
        task_id, evaluator, selector = row.get("task_id"), row.get("evaluator"), row.get("selector")
        if not all(isinstance(item, str) and item for item in (task_id, evaluator, selector)):
            raise ValueError("each result needs task_id, evaluator, and selector strings")
        if task_id not in task_ids:
            raise ValueError(f"result task {task_id} is absent from the frozen task roster")
        retriever = _retriever_name(row)
        if retriever not in retrievers:
            raise ValueError(f"result retriever {retriever} is absent from the planned retriever roster")
        key = (retriever, task_id, evaluator, selector)
        if key in identity_rows:
            raise ValueError(f"duplicate result record for {retriever}/{task_id}/{evaluator}/{selector}")
        identity_rows[key] = row
    profiles = _task_profiles(rows)

    stockfish_ids = plan.get("stockfish_task_ids", [])
    if not isinstance(stockfish_ids, list) or not all(isinstance(item, str) for item in stockfish_ids):
        raise ValueError("plan.stockfish_task_ids must be an array of strings")
    groups: list[dict[str, Any]] = []
    group_by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    for retriever in retrievers:
        for evaluator in evaluators:
            for selector in selectors:
                expected = [task_id for task_id in task_ids if selector != "stockfish" or task_id in stockfish_ids]
                has_rows = any(
                    key[0] == retriever and key[2] == evaluator and key[3] == selector
                    for key in identity_rows
                )
                if not expected and not has_rows:
                    continue
                group_rows = {
                    task_id: identity_rows[(retriever, task_id, evaluator, selector)]
                    for task_id in expected
                    if (retriever, task_id, evaluator, selector) in identity_rows
                }
                # Keep unexpected stockfish coverage visible even if the plan list is stale.
                unexpected = [
                    row.get("task_id") for key, row in identity_rows.items()
                    if key[0] == retriever and key[2] == evaluator and key[3] == selector
                    and row.get("task_id") not in expected
                ]
                if unexpected:
                    raise ValueError(f"{selector} results contain tasks outside the planned selector roster: {unexpected}")
                if not expected and group_rows:
                    expected = list(group_rows)
                summary = _group_summary(retriever, evaluator, selector, expected, group_rows, profiles)
                groups.append(summary)
                group_by_key[(retriever, evaluator, selector)] = summary

    paired = [
        _paired_summary(group, group_by_key.get((group["retriever"], "baseline", group["selector"])),
                        [case["task_id"] for case in group["cases"]], profiles)
        for group in groups
        if group["evaluator"] != "baseline"
    ]
    split = plan.get("split")
    default_label = (
        "exploratory-development" if split == "development"
        else "generated-confirmation-not-real-heldout" if split == "confirmation"
        else "unlabeled-comparison"
    )
    return {
        "schema": SUMMARY_SCHEMA,
        "label": label or default_label,
        "source_report_schema": report.get("schema"),
        "split": split,
        "generated_confirmation_not_real_heldout": bool(
            report.get("generated_confirmation_not_real_heldout")
            or plan.get("generated_confirmation_not_real_heldout")
        ),
        "planned_task_count": len(task_ids),
        "result_record_count": len(rows),
        "reported_error_count": sum(row.get("status") == "error" for row in rows),
        "evaluators": evaluators,
        "selectors": selectors,
        "retrievers": retrievers,
        "groups": groups,
        "paired_case_deltas_vs_baseline": paired,
        "interpretation": [
            "Weighted macro recall averages per-task weighted source-evidence recall; error and missing attempts score zero, with their status and errors retained.",
            "Raw required hits count matched evidence requirements; its denominator is the frozen requirement total learned from available successful arms and missing denominator tasks are listed.",
            "Pool availability is a retrieval ceiling and is read once per task from the fixed candidate pool, not credited as a selected hit.",
            "Negative evidence capture measures selection of the declared decoy evidence; it is not treated as positive evidence.",
            "Latency and token distributions include successful pack calls only; missing/error attempts remain visible in counts and case records.",
            "This report measures source-evidence selection, not downstream coding success or token savings.",
        ],
    }


def summarize_file(path: str | Path, *, label: str | None = None) -> dict[str, Any]:
    source = Path(path)
    raw = source.read_bytes()
    try:
        report = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"comparison report is not valid UTF-8 JSON: {source}") from exc
    result = summarize(report, label=label)
    result["source_report_path"] = str(source.resolve())
    result["source_report_sha256"] = hashlib.sha256(raw).hexdigest()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="evaluator_compare report.json")
    parser.add_argument("--output", type=Path, help="write summary JSON here; default prints to stdout")
    parser.add_argument("--label", help="explicit label such as exploratory-development")
    args = parser.parse_args()
    result = summarize_file(args.report, label=args.label)
    serialized = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized, encoding="utf-8")
        print(f"wrote {args.output}: {result['result_record_count']} rows, {result['reported_error_count']} errors")
    else:
        print(serialized, end="")


if __name__ == "__main__":
    main()
