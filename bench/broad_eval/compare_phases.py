"""Canonical cross-phase, all-attempt comparisons for the broad agent campaign.

This is a report-only companion to ``summarize.py``. It consumes the phase
plans and the compact audit reports built from ``results.jsonl``, nested
``record.json`` files, and Codex usage logs. It never opens implementation
patches or changes evaluator/runtime code.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Any, Mapping, Sequence


SCHEMA = "contextfish.broad-native-cross-phase-comparison.v1"
REPORT_JSON = "cross-phase-comparison.json"
REPORT_MARKDOWN = "cross-phase-comparison.md"
CANONICAL_ARM_ORDER = (
    "ordinary",
    "greedy-structure",
    "greedy-focus-global",
    "greedy-spans_v3",
    "greedy-semantic_v3",
)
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
PAIR_METRICS = TOKEN_FIELDS + ("pack_tokens",) + TIME_FIELDS
PACK_ONLY_FIELDS = {"pack_tokens", "pack_total_seconds", "retrieval_seconds", "evaluation_seconds"}
STRUCTURE_SCORER_VERSION = "contextfish.evaluator.structure.v1"
PROTECTED_CANDIDATE_FIELDS = (
    "path", "start_line", "end_line", "text", "sha256", "kind", "symbols",
    "fallback", "partial", "window", "window_count", "role", "cost", "mandatory", "conflicts",
)


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _is_count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_arm_sort_key(arm: str) -> tuple[int, str]:
    try:
        return CANONICAL_ARM_ORDER.index(arm), arm
    except ValueError:
        return len(CANONICAL_ARM_ORDER), arm


def canonical_arm_pair(arm_a: str, arm_b: str) -> tuple[str, str]:
    """Return one stable arm ordering independent of each task's rotated plan."""
    return tuple(sorted((arm_a, arm_b), key=_canonical_arm_sort_key))  # type: ignore[return-value]


def canonical_pair_key(arm_a: str, arm_b: str) -> str:
    left, right = canonical_arm_pair(arm_a, arm_b)
    return f"{left}__vs__{right}"


def _attempt_numbers(task: Mapping[str, Any], plan: Mapping[str, Any]) -> list[int]:
    listed = task.get("attempt_numbers")
    if isinstance(listed, list) and listed and all(_is_count(item) and item >= 1 for item in listed):
        if len(listed) != len(set(listed)):
            raise ValueError(f"duplicate attempt number in task {task.get('id')}")
        return sorted(listed)
    count = task.get("attempts_per_task", plan.get("attempts_per_task", 1))
    if not _is_count(count) or count < 1:
        raise ValueError(f"attempts_per_task must be positive for task {task.get('id')}")
    return list(range(1, count + 1))


def _plan_tasks(plan: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    tasks = plan.get("tasks")
    if not isinstance(tasks, list):
        raise ValueError("phase plan must contain a tasks list")
    for raw in tasks:
        if not isinstance(raw, Mapping):
            continue
        task_id = raw.get("id")
        if not isinstance(task_id, str) or not task_id:
            continue
        if task_id in result:
            raise ValueError(f"duplicate task in phase plan: {task_id}")
        arms = raw.get("arms") if isinstance(raw.get("arms"), list) else []
        result[task_id] = {
            "id": task_id,
            "repository": raw.get("repo"),
            "eligible": raw.get("eligible") is True,
            "status": raw.get("status"),
            "arms": [arm for arm in arms if isinstance(arm, str)],
            "planned_manifest_sha256": raw.get("manifest_sha256") if isinstance(raw.get("manifest_sha256"), str) else None,
            "planned_manifest_path": raw.get("manifest_path") if isinstance(raw.get("manifest_path"), str) else None,
            "planned_config_sha256": raw.get("config_sha256") if isinstance(raw.get("config_sha256"), str) else None,
            "attempt_numbers": _attempt_numbers(raw, plan) if raw.get("eligible") is True else [],
        }
    return result


def _record_map(report: Mapping[str, Any]) -> dict[tuple[str, int, str], Mapping[str, Any]]:
    result: dict[tuple[str, int, str], Mapping[str, Any]] = {}
    rows = report.get("records")
    if not isinstance(rows, list):
        return result
    for row in rows:
        if not isinstance(row, Mapping) or row.get("unexpected") is True:
            continue
        task_id, attempt, arm = row.get("task_id"), row.get("attempt"), row.get("arm")
        if isinstance(task_id, str) and _is_count(attempt) and attempt >= 1 and isinstance(arm, str):
            result[(task_id, attempt, arm)] = row
    return result


def _project_pack_provenance(
    row: Mapping[str, Any], output_root: str | Path | None
) -> dict[str, Any]:
    """Read only pack metadata from one nested attempt record.

    The nested JSON also contains other fields, including patch metadata. This
    projection deliberately accesses only ``pack.metadata`` and the record
    identity; it never reads a patch file or returns unrelated record fields.
    """
    nested_path = row.get("nested_record_path")
    if not isinstance(nested_path, str) or not nested_path:
        return {"status": "not_available"}
    if output_root is None:
        return {"status": "output_root_not_available"}

    root = Path(output_root).expanduser().resolve()
    path = Path(nested_path).expanduser()
    if not path.is_absolute():
        path = (Path.cwd() / path).resolve()
    else:
        path = path.resolve()
    try:
        path.relative_to(root)
    except ValueError:
        return {"status": "record_path_outside_phase_root"}
    if not path.is_file():
        return {"status": "record_file_missing"}
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return {"status": "record_file_unreadable"}
    if not isinstance(record, Mapping):
        return {"status": "record_not_object"}

    expected_identity = (row.get("task_id"), row.get("attempt"), row.get("arm"))
    actual_identity = (record.get("task_id"), record.get("attempt"), record.get("arm"))
    identity_matches = actual_identity == expected_identity
    pack = record.get("pack") if isinstance(record.get("pack"), Mapping) else None
    metadata = pack.get("metadata") if isinstance(pack, Mapping) else None
    if not isinstance(metadata, Mapping):
        return {"status": "pack_metadata_missing", "identity_matches": identity_matches}

    evaluator = metadata.get("evaluator") if isinstance(metadata.get("evaluator"), Mapping) else {}
    scorer = metadata.get("scorer") if isinstance(metadata.get("scorer"), Mapping) else {}
    base_scorer = scorer.get("base_scorer") if isinstance(scorer.get("base_scorer"), Mapping) else {}
    compact_pool = row.get("candidate_pool_sha256")
    compact_problem = row.get("candidate_problem_sha256")
    pool = metadata.get("candidate_pool_sha256")
    problem = metadata.get("candidate_problem_sha256")
    compact_metadata_matches = (
        compact_pool == pool and compact_problem == problem
    )
    pack_json_status = "not_declared"
    candidate_id_costs: dict[str, Any] | None = None
    selected_field_hashes: dict[str, dict[str, str]] | None = None
    json_path = pack.get("json_path") if isinstance(pack.get("json_path"), str) else None
    if json_path:
        pack_path = Path(json_path).expanduser()
        if not pack_path.is_absolute():
            pack_path = path.parent / pack_path
        pack_path = pack_path.resolve()
        try:
            pack_path.relative_to(root)
        except ValueError:
            pack_json_status = "pack_json_outside_phase_root"
        else:
            if not pack_path.is_file():
                pack_json_status = "pack_json_missing"
            else:
                try:
                    pack_value = json.loads(pack_path.read_text(encoding="utf-8"))
                except (OSError, UnicodeError, json.JSONDecodeError):
                    pack_json_status = "pack_json_unreadable"
                else:
                    if isinstance(pack_value, Mapping):
                        selection_problem = pack_value.get("selection_problem")
                        pool_candidates = (
                            selection_problem.get("candidates")
                            if isinstance(selection_problem, Mapping) else None
                        )
                        selected_candidates = pack_value.get("selected")
                        if isinstance(pool_candidates, list) and isinstance(selected_candidates, list):
                            candidate_id_costs = {
                                candidate["id"]: candidate.get("cost")
                                for candidate in pool_candidates
                                if isinstance(candidate, Mapping) and isinstance(candidate.get("id"), str)
                            }
                            selected_field_hashes = {}
                            for candidate in selected_candidates:
                                if not isinstance(candidate, Mapping) or not isinstance(candidate.get("id"), str):
                                    continue
                                selected_field_hashes[candidate["id"]] = {
                                    field: hashlib.sha256(
                                        json.dumps(
                                            {"present": field in candidate, "value": candidate.get(field)},
                                            sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                                        ).encode("utf-8")
                                    ).hexdigest()
                                    for field in PROTECTED_CANDIDATE_FIELDS
                                }
                            pack_json_status = "ok"
                        else:
                            pack_json_status = "candidate_arrays_missing"
                    else:
                        pack_json_status = "pack_json_not_object"

    return {
        "status": "ok",
        "record_path": str(path.relative_to(root)),
        "identity_matches": identity_matches,
        "pack_present": True,
        "candidate_pool_sha256": pool if isinstance(pool, str) else None,
        "candidate_problem_sha256": problem if isinstance(problem, str) else None,
        "compact_projection_matches": compact_metadata_matches,
        "evaluator_name": evaluator.get("name") if isinstance(evaluator.get("name"), str) else None,
        "evaluator_version": evaluator.get("version") if isinstance(evaluator.get("version"), str) else None,
        "fixed_pool": evaluator.get("fixed_pool") if isinstance(evaluator.get("fixed_pool"), bool) else None,
        "scorer_name": scorer.get("name") if isinstance(scorer.get("name"), str) else None,
        "scorer_version": scorer.get("version") if isinstance(scorer.get("version"), str) else None,
        "scorer_base_version": (
            scorer.get("base_scorer_version") if isinstance(scorer.get("base_scorer_version"), str)
            else base_scorer.get("version") if isinstance(base_scorer.get("version"), str)
            else scorer.get("retrieval_version") if isinstance(scorer.get("retrieval_version"), str)
            else None
        ),
        "experimental_source_sha256": (
            scorer.get("experimental_source_sha256")
            if isinstance(scorer.get("experimental_source_sha256"), str) else None
        ),
        "experimental_manifest_sha256": (
            scorer.get("experimental_manifest_sha256")
            if isinstance(scorer.get("experimental_manifest_sha256"), str) else None
        ),
        "pack_json_status": pack_json_status,
        "pool_candidate_count": len(candidate_id_costs) if candidate_id_costs is not None else None,
        "selected_candidate_count": len(selected_field_hashes) if selected_field_hashes is not None else None,
        "_candidate_id_costs": candidate_id_costs,
        "_selected_candidate_field_hashes": selected_field_hashes,
    }


def _project_task_manifest(output_root: str | Path | None, task_id: str) -> dict[str, Any]:
    if output_root is None:
        return {"status": "output_root_not_available"}
    root = Path(output_root).expanduser().resolve()
    path = (root / task_id / "summary.json").resolve()
    try:
        path.relative_to(root)
    except ValueError:
        return {"status": "summary_path_outside_phase_root"}
    if not path.is_file():
        return {"status": "task_summary_missing"}
    try:
        summary = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return {"status": "task_summary_unreadable"}
    if not isinstance(summary, Mapping):
        return {"status": "task_summary_not_object"}
    manifest_hash = summary.get("manifest_sha256")
    return {
        "status": "ok" if isinstance(manifest_hash, str) else "manifest_hash_missing",
        "manifest_sha256": manifest_hash if isinstance(manifest_hash, str) else None,
        "manifest_path": summary.get("manifest_path") if isinstance(summary.get("manifest_path"), str) else None,
        "runner_config_sha256": summary.get("runner_config_sha256") if isinstance(summary.get("runner_config_sha256"), str) else None,
    }


def _phase_data(name: str, plan: Mapping[str, Any], report: Mapping[str, Any]) -> dict[str, Any]:
    records = _record_map(report)
    output_root = report.get("output_root") if isinstance(report.get("output_root"), str) else None
    tasks = _plan_tasks(plan)
    pack_provenance = {
        identity: _project_pack_provenance(row, output_root)
        for identity, row in records.items()
    }
    task_manifests = {
        task_id: _project_task_manifest(output_root, task_id)
        for task_id in tasks
    }
    return {
        "name": name,
        "plan": plan,
        "tasks": tasks,
        "records": records,
        "pack_provenance": pack_provenance,
        "task_manifests": task_manifests,
        "audit": report,
    }


def _task_attempts(task: Mapping[str, Any] | None, arm: str) -> list[int]:
    if task is None or task.get("eligible") is not True or arm not in task.get("arms", []):
        return []
    return list(task.get("attempt_numbers", []))


def _record_present(record: Mapping[str, Any] | None) -> bool:
    return record is not None and record.get("record_status") != "missing"


def _side_projection(
    dataset: Mapping[str, Any],
    task_id: str,
    arm: str,
    attempt: int | None,
    planned: bool,
) -> dict[str, Any]:
    record = dataset["records"].get((task_id, attempt, arm)) if planned and attempt is not None else None
    present = _record_present(record)
    task = dataset["tasks"].get(task_id, {})
    actual_manifest = dataset["task_manifests"].get(task_id, {"status": "not_available"})
    planned_manifest_hash = task.get("planned_manifest_sha256") if isinstance(task, Mapping) else None
    actual_manifest_hash = actual_manifest.get("manifest_sha256") if isinstance(actual_manifest, Mapping) else None
    plan_actual_status = (
        "match" if isinstance(planned_manifest_hash, str) and planned_manifest_hash == actual_manifest_hash
        else "mismatch" if isinstance(planned_manifest_hash, str) and isinstance(actual_manifest_hash, str)
        else "unavailable"
    )
    provenance = (
        dataset["pack_provenance"].get((task_id, attempt, arm), {"status": "not_available"})
        if present and attempt is not None else {"status": "not_available"}
    )
    public_provenance = {key: value for key, value in provenance.items() if not key.startswith("_")}
    if not planned:
        status = "not_planned"
    elif record is None or record.get("record_status") == "missing":
        status = "missing"
    else:
        status = record.get("record_status", "recorded")
    fields = (
        "solved", "agent_status", "agent_timed_out", "test_status", "apply_status", "error",
        "input_tokens", "cached_input_tokens", "uncached_input_tokens", "output_tokens", "total_tokens",
        "usage_missing", "agent_wall_seconds", "attempt_elapsed_seconds", "pack_present", "pack_tokens",
        "pack_total_seconds", "retrieval_seconds", "evaluation_seconds", "pack_text_sha256",
        "candidate_pool_sha256", "candidate_problem_sha256", "record_projection_match",
    )
    values = {key: record.get(key) if present and record is not None else None for key in fields}
    values.update({
        "phase": dataset["name"],
        "arm": arm,
        "attempt": attempt,
        "task_manifest": {
            "planned_sha256": planned_manifest_hash,
            "actual_sha256": actual_manifest_hash,
            "actual_status": actual_manifest.get("status") if isinstance(actual_manifest, Mapping) else None,
            "planned_vs_actual_status": plan_actual_status,
        },
        "record_status": status,
        "record_present": present,
        "raw_token_projection": (
            record.get("raw_token_projection") if present and record is not None else {"status": "not_available"}
        ),
        "codex_log_audit": (
            record.get("codex_log_audit") if present and record is not None else {"status": "not_available"}
        ),
        "record_sources": record.get("record_sources", []) if present and record is not None else [],
        "pack_provenance": public_provenance,
        "_pack_comparison": provenance,
    })
    return values


def _public_comparison_row(row: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(row)
    for side in ("a", "b"):
        value = result.get(side)
        if isinstance(value, Mapping):
            result[side] = {key: item for key, item in value.items() if key != "_pack_comparison"}
    return result


def _comparison_task_ids(left: Mapping[str, Any], right: Mapping[str, Any]) -> list[str]:
    left_tasks, right_tasks = left["tasks"], right["tasks"]
    return list(dict.fromkeys([*left_tasks.keys(), *right_tasks.keys()]))


def _compare_pair_rows(
    left_dataset: Mapping[str, Any],
    right_dataset: Mapping[str, Any],
    left_arm: str,
    right_arm: str,
    *,
    comparison: str,
    fixed_orientation: bool = False,
) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    if not fixed_orientation and left_arm != right_arm:
        canonical_left, canonical_right = canonical_arm_pair(left_arm, right_arm)
        if canonical_left != left_arm:
            left_dataset, right_dataset = right_dataset, left_dataset
            left_arm, right_arm = right_arm, left_arm
    key = canonical_pair_key(left_arm, right_arm)
    if left_arm == right_arm and comparison == "phase-a-primary-vs-replication":
        key = f"{left_arm}__primary__vs__replication"

    rows: list[dict[str, Any]] = []
    left_tasks, right_tasks = left_dataset["tasks"], right_dataset["tasks"]
    for task_id in _comparison_task_ids(left_dataset, right_dataset):
        left_task, right_task = left_tasks.get(task_id), right_tasks.get(task_id)
        left_attempts = _task_attempts(left_task, left_arm)
        right_attempts = _task_attempts(right_task, right_arm)
        if not left_attempts and not right_attempts:
            continue
        repository = (
            (left_task or {}).get("repository")
            or (right_task or {}).get("repository")
            or task_id.split("__", 1)[0]
        )
        for ordinal in range(max(len(left_attempts), len(right_attempts))):
            left_planned = ordinal < len(left_attempts)
            right_planned = ordinal < len(right_attempts)
            left_attempt = left_attempts[ordinal] if left_planned else None
            right_attempt = right_attempts[ordinal] if right_planned else None
            side_a = _side_projection(left_dataset, task_id, left_arm, left_attempt, left_planned)
            side_b = _side_projection(right_dataset, task_id, right_arm, right_attempt, right_planned)
            manifest_a = side_a["task_manifest"].get("actual_sha256")
            manifest_b = side_b["task_manifest"].get("actual_sha256")
            manifest_status = (
                "same" if isinstance(manifest_a, str) and manifest_a == manifest_b
                else "different" if isinstance(manifest_a, str) and isinstance(manifest_b, str)
                else "unavailable"
            )
            rows.append({
                "comparison": comparison,
                "pair_key": key,
                "task_id": task_id,
                "repository": repository,
                "attempt_ordinal": ordinal + 1,
                "arm_a": left_arm,
                "arm_b": right_arm,
                "phase_a": left_dataset["name"],
                "phase_b": right_dataset["name"],
                "phase_a_eligible": bool((left_task or {}).get("eligible")),
                "phase_b_eligible": bool((right_task or {}).get("eligible")),
                "planned_a": left_planned,
                "planned_b": right_planned,
                "planned_pair": left_planned and right_planned,
                "attempt_a": left_attempt,
                "attempt_b": right_attempt,
                "task_manifest_comparison": manifest_status,
                "a": side_a,
                "b": side_b,
            })
    return key, rows, {
        "arm_a": left_arm,
        "arm_b": right_arm,
        "phase_a": left_dataset["name"],
        "phase_b": right_dataset["name"],
    }


def _complete_pair_rows(rows: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [row for row in rows if row.get("planned_pair") is True]


def _prototype_version_check(
    provenance: Mapping[str, Any], expected: Mapping[str, Any] | None
) -> dict[str, Any]:
    if not expected:
        return {"status": "not_checked"}
    if provenance.get("status") != "ok":
        return {"status": "unavailable", "pack_metadata_status": provenance.get("status")}
    fields = {
        "evaluator_version": expected.get("version"),
        "scorer_version": expected.get("version"),
        "experimental_source_sha256": expected.get("module_sha256"),
        "experimental_manifest_sha256": expected.get("manifest_sha256"),
    }
    if isinstance(expected.get("name"), str):
        fields["evaluator_name"] = expected["name"]
    checked = {field: want for field, want in fields.items() if want is not None}
    mismatches = {
        field: {"expected": want, "observed": provenance.get(field)}
        for field, want in checked.items()
        if provenance.get(field) != want
    }
    integrity: list[str] = []
    if provenance.get("identity_matches") is False:
        integrity.append("nested_record_identity_mismatch")
    if provenance.get("compact_projection_matches") is False:
        integrity.append("pack_fingerprint_projection_mismatch")
    if integrity:
        mismatches["record_integrity"] = {"issues": integrity}
    return {
        "status": "match" if not mismatches else "mismatch",
        "expected": checked,
        "observed": {field: provenance.get(field) for field in checked},
        "mismatches": mismatches,
    }


def _fixed_pool_pack_audit(
    rows: Sequence[Mapping[str, Any]],
    pair: Mapping[str, Any],
    expected_versions: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Check same-task pack provenance only for structure vs Phase B rerankers."""
    arm_a, arm_b = pair.get("arm_a"), pair.get("arm_b")
    if arm_a != "greedy-structure" or arm_b not in {"greedy-spans_v3", "greedy-semantic_v3"}:
        raise ValueError("fixed-pool audit is only defined for structure vs Phase B fixed-pool arms")
    arm_a_expected = expected_versions.get(arm_a)
    arm_b_expected = expected_versions.get(arm_b)
    planned = _complete_pair_rows(rows)
    projections = []
    pool_equal = pool_different = pool_unavailable = 0
    problem_equal = problem_different = problem_unavailable = 0
    version_match_pairs = version_mismatch_pairs = version_unavailable_pairs = 0
    fixed_contract_verified = fixed_contract_mismatch = fixed_contract_unavailable = 0
    manifest_same = manifest_different = manifest_unavailable = 0
    composition_available = composition_unavailable = 0
    pool_candidate_count_a = pool_candidate_count_b = 0
    pool_common_id_count = pool_only_a_count = pool_only_b_count = pool_cost_diff_count = 0
    selected_common_count = selected_only_a_count = selected_only_b_count = 0
    selected_field_diff_counts = {field: 0 for field in PROTECTED_CANDIDATE_FIELDS}
    for row in planned:
        a, b = row.get("a", {}), row.get("b", {})
        ap = a.get("_pack_comparison", {}) if isinstance(a, Mapping) else {}
        bp = b.get("_pack_comparison", {}) if isinstance(b, Mapping) else {}
        ap = ap if isinstance(ap, Mapping) else {}
        bp = bp if isinstance(bp, Mapping) else {}
        a_pool, b_pool = ap.get("candidate_pool_sha256"), bp.get("candidate_pool_sha256")
        if isinstance(a_pool, str) and isinstance(b_pool, str):
            pool_status = "same" if a_pool == b_pool else "different"
            pool_equal += pool_status == "same"
            pool_different += pool_status == "different"
        else:
            pool_status = "unavailable"
            pool_unavailable += 1
        a_problem, b_problem = ap.get("candidate_problem_sha256"), bp.get("candidate_problem_sha256")
        if isinstance(a_problem, str) and isinstance(b_problem, str):
            problem_status = "same" if a_problem == b_problem else "different"
            problem_equal += problem_status == "same"
            problem_different += problem_status == "different"
        else:
            problem_status = "unavailable"
            problem_unavailable += 1
        manifest_status = row.get("task_manifest_comparison", "unavailable")
        if manifest_status == "same":
            manifest_same += 1
        elif manifest_status == "different":
            manifest_different += 1
        else:
            manifest_unavailable += 1
        a_version = _prototype_version_check(ap, arm_a_expected)
        b_version = _prototype_version_check(bp, arm_b_expected)
        if a_version.get("status") == "match" and b_version.get("status") == "match":
            version_pair_status = "match"
            version_match_pairs += 1
        elif a_version.get("status") == "mismatch" or b_version.get("status") == "mismatch":
            version_pair_status = "mismatch"
            version_mismatch_pairs += 1
        else:
            version_pair_status = "unavailable"
            version_unavailable_pairs += 1
        a_fixed, b_fixed = ap.get("fixed_pool"), bp.get("fixed_pool")
        integrity_ok = (
            ap.get("identity_matches") is True
            and bp.get("identity_matches") is True
            and ap.get("compact_projection_matches") is True
            and bp.get("compact_projection_matches") is True
        )
        integrity_mismatch = any(
            provenance.get("status") == "ok"
            and (
                provenance.get("identity_matches") is False
                or provenance.get("compact_projection_matches") is False
            )
            for provenance in (ap, bp)
        )
        if pool_status == "same" and a_fixed is True and b_fixed is True and integrity_ok:
            contract_status = "verified"
            fixed_contract_verified += 1
        elif pool_status == "different" or a_fixed is False or b_fixed is False or integrity_mismatch:
            contract_status = "mismatch"
            fixed_contract_mismatch += 1
        else:
            contract_status = "unavailable"
            fixed_contract_unavailable += 1
        a_id_costs = ap.get("_candidate_id_costs") if isinstance(ap.get("_candidate_id_costs"), Mapping) else None
        b_id_costs = bp.get("_candidate_id_costs") if isinstance(bp.get("_candidate_id_costs"), Mapping) else None
        a_selected = ap.get("_selected_candidate_field_hashes") if isinstance(ap.get("_selected_candidate_field_hashes"), Mapping) else None
        b_selected = bp.get("_selected_candidate_field_hashes") if isinstance(bp.get("_selected_candidate_field_hashes"), Mapping) else None
        if a_id_costs is not None and b_id_costs is not None and a_selected is not None and b_selected is not None:
            composition_available += 1
            pool_candidate_count_a += len(a_id_costs)
            pool_candidate_count_b += len(b_id_costs)
            pool_ids_a, pool_ids_b = set(a_id_costs), set(b_id_costs)
            pool_common = pool_ids_a & pool_ids_b
            pool_only_a = pool_ids_a - pool_ids_b
            pool_only_b = pool_ids_b - pool_ids_a
            pool_cost_diff = {candidate_id for candidate_id in pool_common if a_id_costs[candidate_id] != b_id_costs[candidate_id]}
            pool_common_id_count += len(pool_common)
            pool_only_a_count += len(pool_only_a)
            pool_only_b_count += len(pool_only_b)
            pool_cost_diff_count += len(pool_cost_diff)
            selected_ids_a, selected_ids_b = set(a_selected), set(b_selected)
            selected_common = selected_ids_a & selected_ids_b
            selected_common_count += len(selected_common)
            selected_only_a_count += len(selected_ids_a - selected_ids_b)
            selected_only_b_count += len(selected_ids_b - selected_ids_a)
            per_pair_field_diffs = {field: 0 for field in PROTECTED_CANDIDATE_FIELDS}
            for candidate_id in selected_common:
                source_fields_a = a_selected[candidate_id]
                source_fields_b = b_selected[candidate_id]
                if not isinstance(source_fields_a, Mapping) or not isinstance(source_fields_b, Mapping):
                    continue
                for field in PROTECTED_CANDIDATE_FIELDS:
                    if source_fields_a.get(field) != source_fields_b.get(field):
                        per_pair_field_diffs[field] += 1
                        selected_field_diff_counts[field] += 1
            composition_status = (
                "same_pool_ids_and_costs" if not pool_only_a and not pool_only_b and not pool_cost_diff
                else "pool_id_or_cost_difference"
            )
        else:
            composition_unavailable += 1
            per_pair_field_diffs = None
            composition_status = "pack_json_unavailable"
        projections.append({
            "task_id": row.get("task_id"),
            "attempt_ordinal": row.get("attempt_ordinal"),
            "planned_pair": row.get("planned_pair"),
            "record_present_a": a.get("record_present") is True if isinstance(a, Mapping) else False,
            "record_present_b": b.get("record_present") is True if isinstance(b, Mapping) else False,
            "candidate_pool_sha256_a": a_pool,
            "candidate_pool_sha256_b": b_pool,
            "candidate_pool_status": pool_status,
            "candidate_problem_sha256_a": a_problem,
            "candidate_problem_sha256_b": b_problem,
            "candidate_problem_status": problem_status,
            "candidate_problem_hash_interpretation": "may differ after rescoring; pool fingerprint is the fixed-candidate-set check",
            "task_manifest_comparison": manifest_status,
            "task_manifest_sha256_a": a.get("task_manifest", {}).get("actual_sha256") if isinstance(a, Mapping) else None,
            "task_manifest_sha256_b": b.get("task_manifest", {}).get("actual_sha256") if isinstance(b, Mapping) else None,
            "pack_json_composition_status": composition_status,
            "selection_problem_candidate_count_a": len(a_id_costs) if a_id_costs is not None else None,
            "selection_problem_candidate_count_b": len(b_id_costs) if b_id_costs is not None else None,
            "selection_problem_common_candidate_id_count": len(pool_common) if a_id_costs is not None and b_id_costs is not None else None,
            "selection_problem_only_a_id_count": len(pool_only_a) if a_id_costs is not None and b_id_costs is not None else None,
            "selection_problem_only_b_id_count": len(pool_only_b) if a_id_costs is not None and b_id_costs is not None else None,
            "selection_problem_common_id_cost_difference_count": len(pool_cost_diff) if a_id_costs is not None and b_id_costs is not None else None,
            "selected_candidate_count_a": len(a_selected) if a_selected is not None else None,
            "selected_candidate_count_b": len(b_selected) if b_selected is not None else None,
            "selected_common_id_count": len(selected_common) if a_selected is not None and b_selected is not None else None,
            "selected_only_a_id_count": len(selected_ids_a - selected_ids_b) if a_selected is not None and b_selected is not None else None,
            "selected_only_b_id_count": len(selected_ids_b - selected_ids_a) if a_selected is not None and b_selected is not None else None,
            "selected_common_protected_field_diff_counts": per_pair_field_diffs,
            "version_check_a": a_version,
            "version_check_b": b_version,
            "version_pair_status": version_pair_status,
            "fixed_pool_contract_status": contract_status,
            "evaluator_a": {
                "name": ap.get("evaluator_name"), "version": ap.get("evaluator_version"),
                "scorer_name": ap.get("scorer_name"), "scorer_version": ap.get("scorer_version"),
                "status": ap.get("status"),
            },
            "evaluator_b": {
                "name": bp.get("evaluator_name"), "version": bp.get("evaluator_version"),
                "scorer_name": bp.get("scorer_name"), "scorer_version": bp.get("scorer_version"),
                "status": bp.get("status"),
            },
        })
    return {
        "phase_a_arm": arm_a,
        "phase_b_arm": arm_b,
        "planned_attempt_pair_count": len(planned),
        "candidate_pool_fingerprint": {
            "same_count": pool_equal,
            "different_count": pool_different,
            "unavailable_count": pool_unavailable,
            "interpretation": "same SHA-256 verifies the indexed candidate pool for the matched task attempt; mismatches require review",
        },
        "candidate_problem_fingerprint": {
            "same_count": problem_equal,
            "different_count": problem_different,
            "unavailable_count": problem_unavailable,
            "interpretation": "problem fingerprints include values/covers and may differ when an evaluator rescales; this is reported separately from candidate-pool equivalence",
        },
        "task_manifest_control": {
            "same_actual_manifest_count": manifest_same,
            "different_actual_manifest_count": manifest_different,
            "actual_manifest_unavailable_count": manifest_unavailable,
            "same_manifest_and_candidate_pool_count": sum(
                item.get("task_manifest_comparison") == "same" and item.get("candidate_pool_status") == "same"
                for item in projections
            ),
            "interpretation": "a Phase A/Phase B pair with different actual manifest hashes is not a controlled same-task-input comparison",
        },
        "pack_json_candidate_composition": {
            "pair_count_with_both_pack_json": composition_available,
            "pair_count_unavailable": composition_unavailable,
            "selection_problem_candidate_count_a_sum": pool_candidate_count_a,
            "selection_problem_candidate_count_b_sum": pool_candidate_count_b,
            "common_candidate_id_count_sum": pool_common_id_count,
            "only_a_candidate_id_count_sum": pool_only_a_count,
            "only_b_candidate_id_count_sum": pool_only_b_count,
            "common_id_cost_difference_count_sum": pool_cost_diff_count,
            "selected_common_id_count_sum": selected_common_count,
            "selected_only_a_id_count_sum": selected_only_a_count,
            "selected_only_b_id_count_sum": selected_only_b_count,
            "selected_common_protected_field_difference_counts": selected_field_diff_counts,
            "protected_fields_checked": ["id", *PROTECTED_CANDIDATE_FIELDS],
            "interpretation": "pack.json exposes full protected source fields only for selected candidates; the full selection_problem candidate array exposes id/cost/value/covers/mandatory/conflicts. No patch files or source text were emitted by this audit.",
        },
        "version_checks": {
            "both_sides_match_expected_count": version_match_pairs,
            "any_side_mismatch_count": version_mismatch_pairs,
            "unavailable_count": version_unavailable_pairs,
            "expected_a": dict(arm_a_expected) if arm_a_expected else None,
            "expected_b": dict(arm_b_expected) if arm_b_expected else None,
        },
        "fixed_pool_contract": {
            "verified_count": fixed_contract_verified,
            "mismatch_count": fixed_contract_mismatch,
            "unavailable_count": fixed_contract_unavailable,
        },
        "records": projections,
        "focus_global_note": "greedy-focus-global is omitted from this equality audit because it uses a different global retrieval pool",
    }


def _metric_is_not_applicable(row: Mapping[str, Any], field: str) -> bool:
    if field not in PACK_ONLY_FIELDS:
        return False
    a, b = row.get("a", {}), row.get("b", {})
    if not isinstance(a, Mapping) or not isinstance(b, Mapping):
        return False
    return (
        a.get("record_present") is True
        and b.get("record_present") is True
        and (a.get("pack_present") is False or b.get("pack_present") is False)
    )


def _metric_summary(rows: Sequence[Mapping[str, Any]], field: str) -> dict[str, Any]:
    planned = _complete_pair_rows(rows)
    not_applicable = [row for row in planned if _metric_is_not_applicable(row, field)]
    observed: list[tuple[Mapping[str, Any], float, float]] = []
    for row in planned:
        if _metric_is_not_applicable(row, field):
            continue
        a, b = row.get("a", {}), row.get("b", {})
        av = a.get(field) if isinstance(a, Mapping) else None
        bv = b.get(field) if isinstance(b, Mapping) else None
        if _is_number(av) and _is_number(bv):
            observed.append((row, float(av), float(bv)))
    sum_a = sum(item[1] for item in observed) if observed else None
    sum_b = sum(item[2] for item in observed) if observed else None
    aggregate_ratio = sum_b / sum_a if sum_a not in (None, 0) and sum_b is not None else None

    by_task: dict[str, list[Mapping[str, Any]]] = {}
    for row in planned:
        by_task.setdefault(str(row.get("task_id")), []).append(row)
    complete_task_deltas: list[float] = []
    complete_task_percent: list[float] = []
    complete_task_ratios: list[float] = []
    incomplete_task_count = 0
    zero_denominator_task_count = 0
    for task_rows in by_task.values():
        values: list[tuple[float, float]] = []
        for row in task_rows:
            if _metric_is_not_applicable(row, field):
                continue
            a, b = row.get("a", {}), row.get("b", {})
            av = a.get(field) if isinstance(a, Mapping) else None
            bv = b.get(field) if isinstance(b, Mapping) else None
            if _is_number(av) and _is_number(bv):
                values.append((float(av), float(bv)))
        expected_metric_rows = sum(not _metric_is_not_applicable(row, field) for row in task_rows)
        if len(values) != expected_metric_rows or expected_metric_rows == 0:
            incomplete_task_count += 1
            continue
        task_sum_a = sum(item[0] for item in values)
        task_sum_b = sum(item[1] for item in values)
        complete_task_deltas.append(task_sum_b - task_sum_a)
        if task_sum_a == 0:
            zero_denominator_task_count += 1
        else:
            ratio = task_sum_b / task_sum_a
            complete_task_ratios.append(ratio)
            complete_task_percent.append((ratio - 1.0) * 100.0)

    missing_pair_count = len(planned) - len(observed) - len(not_applicable)
    return {
        "planned_pair_count": len(planned),
        "observed_complete_pair_count": len(observed),
        "missing_pair_count": max(0, missing_pair_count),
        "not_applicable_pair_count": len(not_applicable),
        "sum_a_on_complete_pair_subset": sum_a,
        "sum_b_on_complete_pair_subset": sum_b,
        "aggregate_ratio_b_over_a_on_complete_pair_subset": aggregate_ratio,
        "aggregate_percent_change_b_vs_a_on_complete_pair_subset": (
            (aggregate_ratio - 1.0) * 100.0 if aggregate_ratio is not None else None
        ),
        "median_per_task_delta_b_minus_a": statistics.median(complete_task_deltas) if complete_task_deltas else None,
        "median_per_task_ratio_b_over_a": statistics.median(complete_task_ratios) if complete_task_ratios else None,
        "median_per_task_percent_change_b_vs_a": statistics.median(complete_task_percent) if complete_task_percent else None,
        "complete_task_count_for_metric": len(complete_task_deltas),
        "incomplete_task_count_for_metric": incomplete_task_count,
        "zero_denominator_task_count": zero_denominator_task_count,
        "ratio_scope": "matched planned attempt pairs with both values observed; failures/timeouts remain included; missing usage is not imputed",
    }


def _solved_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    planned = _complete_pair_rows(rows)
    recorded_both = [
        row for row in planned
        if row.get("a", {}).get("record_present") is True
        and row.get("b", {}).get("record_present") is True
    ]
    def solved(row: Mapping[str, Any], side: str) -> bool:
        return row.get(side, {}).get("solved") is True
    both = [row for row in recorded_both if solved(row, "a") and solved(row, "b")]
    a_only = [row for row in recorded_both if solved(row, "a") and not solved(row, "b")]
    b_only = [row for row in recorded_both if solved(row, "b") and not solved(row, "a")]
    neither = [row for row in recorded_both if not solved(row, "a") and not solved(row, "b")]
    by_task: dict[str, list[Mapping[str, Any]]] = {}
    for row in planned:
        by_task.setdefault(str(row.get("task_id")), []).append(row)
    complete_tasks = 0
    incomplete_tasks = 0
    a_solved_tasks = b_solved_tasks = 0
    for task_rows in by_task.values():
        a_records = [row.get("a", {}).get("record_present") is True for row in task_rows]
        b_records = [row.get("b", {}).get("record_present") is True for row in task_rows]
        if all(a_records) and all(b_records):
            complete_tasks += 1
        else:
            incomplete_tasks += 1
        a_solved_tasks += any(solved(row, "a") for row in task_rows)
        b_solved_tasks += any(solved(row, "b") for row in task_rows)
    return {
        "planned_attempt_pair_count": len(planned),
        "both_records_present_count": len(recorded_both),
        "missing_pair_record_count": len(planned) - len(recorded_both),
        "solved_by_arm_a_only_attempt_count": len(a_only),
        "solved_by_arm_b_only_attempt_count": len(b_only),
        "both_solved_attempt_count": len(both),
        "neither_solved_attempt_count": len(neither),
        "discordance_scope": "attempt pairs with both records present; missing attempts are not classified as failures",
        "planned_task_pair_count": len(by_task),
        "complete_task_record_pair_count": complete_tasks,
        "incomplete_task_record_pair_count": incomplete_tasks,
        "observed_arm_a_solved_task_count": a_solved_tasks,
        "observed_arm_b_solved_task_count": b_solved_tasks,
        "solved_task_count_scope": "observed successes over planned task-pair denominator; inspect coverage before interpreting",
    }


def _pair_summary(
    rows: Sequence[Mapping[str, Any]],
    pair: Mapping[str, Any],
    expected_versions: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    planned = _complete_pair_rows(rows)
    metrics = {field: _metric_summary(planned, field) for field in PAIR_METRICS}
    both_solved_rows = [
        row for row in planned
        if row.get("a", {}).get("record_present") is True
        and row.get("b", {}).get("record_present") is True
        and row.get("a", {}).get("solved") is True
        and row.get("b", {}).get("solved") is True
    ]
    conditional = _metric_summary(both_solved_rows, "total_tokens")
    repo_summaries: dict[str, Any] = {}
    for repo in sorted({str(row.get("repository", "unknown")) for row in planned}):
        subset = [row for row in planned if str(row.get("repository", "unknown")) == repo]
        repo_summaries[repo] = {
            "planned_attempt_pair_count": len(subset),
            "both_records_present_count": sum(
                row.get("a", {}).get("record_present") is True and row.get("b", {}).get("record_present") is True
                for row in subset
            ),
            "solved": _solved_summary(subset),
            "total_tokens": _metric_summary(subset, "total_tokens"),
            "attempt_elapsed_seconds": _metric_summary(subset, "attempt_elapsed_seconds"),
        }
    manifest_same = sum(row.get("task_manifest_comparison") == "same" for row in planned)
    manifest_different = sum(row.get("task_manifest_comparison") == "different" for row in planned)
    manifest_unavailable = sum(row.get("task_manifest_comparison") == "unavailable" for row in planned)
    phase_a_plan_mismatch = sum(
        row.get("a", {}).get("task_manifest", {}).get("planned_vs_actual_status") == "mismatch"
        for row in planned
    )
    phase_b_plan_mismatch = sum(
        row.get("b", {}).get("task_manifest", {}).get("planned_vs_actual_status") == "mismatch"
        for row in planned
    )
    result = {
        **dict(pair),
        "roster_task_row_count": len({str(row.get("task_id")) for row in rows}),
        "planned_task_attempt_pair_count": len(planned),
        "not_planned_on_both_sides_count": len(rows) - len(planned),
        "both_records_present_count": sum(
            row.get("a", {}).get("record_present") is True and row.get("b", {}).get("record_present") is True
            for row in planned
        ),
        "missing_pair_record_count": sum(
            not (row.get("a", {}).get("record_present") is True and row.get("b", {}).get("record_present") is True)
            for row in planned
        ),
        "solve_comparison": _solved_summary(rows),
        "task_manifest_control": {
            "same_actual_manifest_pair_count": manifest_same,
            "different_actual_manifest_pair_count": manifest_different,
            "actual_manifest_unavailable_pair_count": manifest_unavailable,
            "phase_a_plan_actual_manifest_mismatch_count": phase_a_plan_mismatch,
            "phase_b_plan_actual_manifest_mismatch_count": phase_b_plan_mismatch,
            "interpretation": "actual manifest hashes come from each task output summary; a changed manifest means the compared task input was not identical, even if the current plan roster lists the same task id",
        },
        "paired_metrics": metrics,
        "both_solved_conditional_secondary_total_tokens": {
            **conditional,
            "label": "secondary only; conditioned on both arms solving the same attempt pair",
        },
        "by_repository": repo_summaries,
        "interpretation": "Descriptive all-task/all-attempt comparison. Pair ratios use only matched observations and report coverage; missing attempts and usage are never treated as zero.",
    }
    if (
        pair.get("arm_a") == "greedy-structure"
        and pair.get("arm_b") in {"greedy-spans_v3", "greedy-semantic_v3"}
        and pair.get("phase_a") in {"phase-a", "phase-a-replication"}
        and pair.get("phase_b") == "phase-b"
    ):
        result["fixed_pool_pack_audit"] = _fixed_pool_pack_audit(
            rows, pair, expected_versions or {}
        )
    return result


def _cross_arm_pairs(
    left: Mapping[str, Any],
    right: Mapping[str, Any],
    comparison: str,
    expected_versions: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    left_arms = sorted({arm for task in left["tasks"].values() if task.get("eligible") for arm in task.get("arms", [])}, key=_canonical_arm_sort_key)
    right_arms = sorted({arm for task in right["tasks"].values() if task.get("eligible") for arm in task.get("arms", [])}, key=_canonical_arm_sort_key)
    pairs: dict[str, Any] = {}
    for arm_left in left_arms:
        for arm_right in right_arms:
            key, rows, pair = _compare_pair_rows(
                left, right, arm_left, arm_right, comparison=comparison
            )
            if key in pairs:
                raise ValueError(f"canonical arm pair collision: {key}")
            pairs[key] = {
                "summary": _pair_summary(rows, pair, expected_versions),
                "records": [_public_comparison_row(row) for row in rows],
            }
    return pairs


def _same_arm_repeat_pairs(
    primary: Mapping[str, Any], replication: Mapping[str, Any]
) -> dict[str, Any]:
    arms = sorted(
        ({arm for task in primary["tasks"].values() if task.get("eligible") for arm in task.get("arms", [])}
         & {arm for task in replication["tasks"].values() if task.get("eligible") for arm in task.get("arms", [])}),
        key=_canonical_arm_sort_key,
    )
    pairs: dict[str, Any] = {}
    for arm in arms:
        key, rows, pair = _compare_pair_rows(
            primary, replication, arm, arm,
            comparison="phase-a-primary-vs-replication",
            fixed_orientation=True,
        )
        pairs[key] = {
            "summary": _pair_summary(rows, pair),
            "records": [_public_comparison_row(row) for row in rows],
        }
    return pairs


def _audit_projection(name: str, report: Mapping[str, Any]) -> dict[str, Any]:
    errors = report.get("audit_errors", [])
    error_counts: dict[str, int] = {}
    if isinstance(errors, list):
        for error in errors:
            if isinstance(error, Mapping):
                code = str(error.get("code", "unknown"))
                error_counts[code] = error_counts.get(code, 0) + 1
    return {
        "name": name,
        "phase": report.get("phase"),
        "complete": report.get("complete"),
        "output_root": report.get("output_root"),
        "preregistration": report.get("preregistration"),
        "eligible_task_count": report.get("eligibility", {}).get("eligible_task_count"),
        "roster_task_count": report.get("eligibility", {}).get("roster_task_count"),
        "planned_attempt_count": report.get("planned_attempt_count"),
        "recorded_expected_attempt_count": report.get("recorded_expected_attempt_count"),
        "missing_expected_attempt_count": report.get("missing_expected_attempt_count"),
        "raw_token_projection_mismatch_count": report.get("raw_token_projection_mismatch_count"),
        "codex_log_parse_mismatch_count": report.get("codex_log_parse_mismatch_count"),
        "codex_log_audit_issue_count": report.get("codex_log_audit_issue_count"),
        "record_store_projection_mismatch_count": report.get("record_store_projection_mismatch_count"),
        "record_store_projection_issue_count": report.get("record_store_projection_issue_count"),
        "audit_error_count": len(errors) if isinstance(errors, list) else None,
        "audit_error_counts_by_code": error_counts,
        "by_arm": report.get("by_arm", {}),
        "by_repository_and_arm": report.get("by_repository_and_arm", {}),
    }


def _roster_alignment(datasets: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    task_ids = list(dict.fromkeys(task_id for dataset in datasets for task_id in dataset["tasks"].keys()))
    rows = []
    for task_id in task_ids:
        item: dict[str, Any] = {"task_id": task_id}
        eligibility = []
        for dataset in datasets:
            task = dataset["tasks"].get(task_id)
            eligible = task.get("eligible") is True if task else False
            eligibility.append(eligible)
            item[dataset["name"]] = {
                "eligible": eligible,
                "status": task.get("status") if task else None,
                "arms": task.get("arms", []) if task else [],
                "attempt_numbers": task.get("attempt_numbers", []) if task else [],
                "planned_manifest_sha256": task.get("planned_manifest_sha256") if task else None,
                "actual_manifest": dataset.get("task_manifests", {}).get(task_id, {"status": "not_available"}),
                "planned_config_sha256": task.get("planned_config_sha256") if task else None,
            }
        item["eligible_in_all_phases"] = all(eligibility)
        item["eligibility_mismatch"] = len(set(eligibility)) > 1
        rows.append(item)
    return {
        "roster_task_count_union": len(task_ids),
        "eligible_in_all_phases_count": sum(row["eligible_in_all_phases"] for row in rows),
        "eligibility_mismatch_count": sum(row["eligibility_mismatch"] for row in rows),
        "tasks": rows,
    }


def _replication_subset_alignment(
    primary: Mapping[str, Any], replication: Mapping[str, Any]
) -> dict[str, Any]:
    """Describe a planned replication subset without treating omissions as ineligibility."""
    primary_tasks = primary["tasks"]
    replication_tasks = replication["tasks"]
    primary_eligible = {
        task_id for task_id, task in primary_tasks.items() if task.get("eligible") is True
    }
    replication_eligible = {
        task_id for task_id, task in replication_tasks.items() if task.get("eligible") is True
    }
    selected = primary_eligible & replication_eligible
    not_selected = primary_eligible - replication_eligible
    overlap = set(primary_tasks) & set(replication_tasks)
    eligibility_mismatches = sorted(
        task_id for task_id in overlap
        if (primary_tasks[task_id].get("eligible") is True)
        != (replication_tasks[task_id].get("eligible") is True)
    )
    rows = []
    for task_id in sorted(selected):
        rows.append({
            "task_id": task_id,
            "primary_eligible": True,
            "replication_eligible": True,
            "replication_arms": replication_tasks[task_id].get("arms", []),
            "replication_attempt_numbers": replication_tasks[task_id].get("attempt_numbers", []),
        })
    return {
        "primary_eligible_task_count": len(primary_eligible),
        "replication_planned_task_count": len(replication_tasks),
        "replication_eligible_task_count": len(replication_eligible),
        "overlapping_eligible_task_count": len(selected),
        "primary_tasks_not_selected_for_replication_count": len(not_selected),
        "primary_tasks_not_selected_for_replication": sorted(not_selected),
        "replication_eligible_tasks_outside_primary_count": len(replication_eligible - primary_eligible),
        "eligibility_mismatch_count_on_overlapping_planned_tasks": len(eligibility_mismatches),
        "eligibility_mismatch_task_ids": eligibility_mismatches,
        "selected_tasks": rows,
    }


def _expected_versions_from_registry(path: Path) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    expected: dict[str, dict[str, Any]] = {
        "greedy-structure": {"name": "structure", "version": STRUCTURE_SCORER_VERSION}
    }
    audit: dict[str, Any] = {"path": str(path.resolve()), "sha256": _sha256(path)}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        audit["status"] = "unreadable"
        return expected, audit
    entries = value.get("evaluators") if isinstance(value, Mapping) else None
    if not isinstance(entries, list):
        audit["status"] = "invalid_schema"
        return expected, audit
    for entry in entries:
        if not isinstance(entry, Mapping):
            continue
        name = entry.get("name")
        version = entry.get("version")
        if name not in {"spans_v3", "semantic_v3"} or not isinstance(version, str):
            continue
        expected[f"greedy-{name}"] = {
            "name": name,
            "version": version,
            "module_sha256": entry.get("module_sha256"),
            "manifest_sha256": entry.get("manifest_sha256"),
        }
    audit.update({
        "status": "ok",
        "schema": value.get("schema") if isinstance(value, Mapping) else None,
        "expected_arm_versions": {
            arm: {
                key: details.get(key)
                for key in ("name", "version", "module_sha256", "manifest_sha256")
                if key in details
            }
            for arm, details in expected.items()
        },
    })
    return expected, audit


def _pool_consistency_lookup(audit: Mapping[str, Any] | None) -> dict[tuple[str, str], Mapping[str, Any]]:
    if not isinstance(audit, Mapping) or not isinstance(audit.get("pairs"), list):
        return {}
    result: dict[tuple[str, str], Mapping[str, Any]] = {}
    for row in audit["pairs"]:
        if not isinstance(row, Mapping):
            continue
        task_id, arm = row.get("task_id"), row.get("arm")
        if isinstance(task_id, str) and isinstance(arm, str):
            result[(task_id, arm)] = row
    return result


def _pool_consistency_diagnostic(row: Mapping[str, Any] | None) -> dict[str, Any]:
    if row is None:
        return {"status": "not_in_snapshot"}
    task_differences = row.get("task_field_differences")
    task_differences = task_differences if isinstance(task_differences, list) else []
    field_differences = row.get("protected_field_difference_counts")
    field_differences = field_differences if isinstance(field_differences, Mapping) else {}
    nonzero_fields = {
        str(field) for field, count in field_differences.items()
        if _is_count(count) and count > 0
    }
    if task_differences or row.get("candidate_ids_identical") is False:
        status = "task_input_or_candidate_membership_difference"
    elif row.get("original_pool_fingerprints_equal") is True:
        status = "original_pool_fingerprint_match"
    elif row.get("symbol_order_canonicalized_fingerprints_equal") is True and nonzero_fields <= {"symbols"}:
        status = "symbol_list_order_only"
    else:
        status = "other_or_unresolved_protected_field_difference"
    return {
        "status": status,
        "candidate_ids_identical": row.get("candidate_ids_identical"),
        "common_candidate_count": row.get("common_candidate_count"),
        "protected_field_difference_counts": dict(field_differences),
        "symbol_order_canonicalized_fingerprints_equal": row.get("symbol_order_canonicalized_fingerprints_equal"),
        "task_field_differences": task_differences,
        "original_pool_fingerprints_equal": row.get("original_pool_fingerprints_equal"),
        "interpretation": "diagnostic canonicalization does not replace or rewrite the recorded candidate_pool_sha256",
    }


def _attach_pool_consistency_diagnostics(
    report: dict[str, Any], audit: Mapping[str, Any] | None
) -> None:
    lookup = _pool_consistency_lookup(audit)
    counts: dict[str, int] = {}
    comparisons = report.get("comparisons", {})
    if not isinstance(comparisons, Mapping):
        return
    # The shipped snapshot was reconstructed from primary Phase A pack records.
    # Do not apply those task/arm diagnoses to a later replication without a
    # separate replication-specific reconstruction artifact.
    for comparison_name in ("phase_a_vs_phase_b",):
        groups = comparisons.get(comparison_name, {})
        if not isinstance(groups, Mapping):
            continue
        for group in groups.values():
            summary = group.get("summary", {}) if isinstance(group, Mapping) else {}
            fixed = summary.get("fixed_pool_pack_audit") if isinstance(summary, Mapping) else None
            if not isinstance(fixed, dict):
                continue
            pair_counts: dict[str, int] = {}
            for projection in fixed.get("records", []):
                if not isinstance(projection, dict):
                    continue
                task_id = projection.get("task_id")
                arm = fixed.get("phase_b_arm")
                raw = lookup.get((task_id, arm)) if isinstance(task_id, str) and isinstance(arm, str) else None
                diagnostic = _pool_consistency_diagnostic(raw)
                projection["independent_pool_consistency_audit"] = diagnostic
                status = diagnostic["status"]
                pair_counts[status] = pair_counts.get(status, 0) + 1
                counts[status] = counts.get(status, 0) + 1
                if projection.get("candidate_pool_status") == "same" and projection.get("fixed_pool_contract_status") == "verified":
                    projection["fixed_pool_contract_status"] = "verified_exact_hash"
                elif status == "symbol_list_order_only":
                    projection["fixed_pool_contract_status"] = "symbol_list_order_difference_diagnostic"
                elif status == "task_input_or_candidate_membership_difference":
                    projection["fixed_pool_contract_status"] = "task_input_or_candidate_membership_difference"
                elif projection.get("candidate_pool_status") == "different":
                    projection["fixed_pool_contract_status"] = "unresolved_hash_mismatch"
                else:
                    projection["fixed_pool_contract_status"] = "unavailable"
            fixed["independent_pool_consistency_diagnostic_counts"] = pair_counts
            contract_counts: dict[str, int] = {}
            exact_hash_mismatch = 0
            for projection in fixed.get("records", []):
                status = projection.get("fixed_pool_contract_status", "unavailable")
                contract_counts[status] = contract_counts.get(status, 0) + 1
                exact_hash_mismatch += projection.get("candidate_pool_status") == "different"
            fixed["fixed_pool_contract"] = {
                "verified_count": contract_counts.get("verified_exact_hash", 0),
                "exact_hash_mismatch_count": exact_hash_mismatch,
                "symbol_list_order_difference_diagnostic_count": contract_counts.get("symbol_list_order_difference_diagnostic", 0),
                "task_input_or_candidate_membership_difference_count": contract_counts.get("task_input_or_candidate_membership_difference", 0),
                "unresolved_hash_mismatch_count": contract_counts.get("unresolved_hash_mismatch", 0),
                "unavailable_count": contract_counts.get("unavailable", 0),
                "interpretation": "only verified_count denotes exact candidate_pool_sha256 equality; diagnostic classifications do not satisfy fixed-pool verification or turn a different recorded hash into a match",
            }
    report["pool_consistency_diagnostic_summary"] = {
        "status": "provided" if audit is not None else "not_supplied",
        "covered_pair_count": sum(counts.values()),
        "counts_by_status": counts,
        "interpretation": "independent diagnostics classify preserved pool-hash mismatches; they do not alter or canonicalize the recorded fingerprints",
    }


def build_cross_phase_report(
    phase_a_plan: Mapping[str, Any],
    phase_a_report: Mapping[str, Any],
    phase_b_plan: Mapping[str, Any],
    phase_b_report: Mapping[str, Any],
    *,
    replication_plan: Mapping[str, Any] | None = None,
    replication_report: Mapping[str, Any] | None = None,
    expected_versions: Mapping[str, Mapping[str, Any]] | None = None,
    experimental_registry_audit: Mapping[str, Any] | None = None,
    pool_consistency_audit: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    phase_a = _phase_data("phase-a", phase_a_plan, phase_a_report)
    phase_b = _phase_data("phase-b", phase_b_plan, phase_b_report)
    comparisons: dict[str, Any] = {
        "phase_a_vs_phase_b": _cross_arm_pairs(
            phase_a, phase_b, "phase-a-vs-phase-b", expected_versions
        )
    }
    replication_audit = None
    replication_alignment = None
    if (replication_plan is None) != (replication_report is None):
        raise ValueError("replication plan and report must be supplied together")
    if replication_plan is not None and replication_report is not None:
        replication = _phase_data("phase-a-replication", replication_plan, replication_report)
        replication_alignment = _replication_subset_alignment(phase_a, replication)
        comparisons["phase_a_primary_vs_replication"] = _same_arm_repeat_pairs(phase_a, replication)
        comparisons["phase_a_replication_vs_phase_b"] = _cross_arm_pairs(
            replication, phase_b, "phase-a-replication-vs-phase-b", expected_versions
        )
        replication_audit = _audit_projection("phase-a-replication", replication_report)

    phase_summaries = {
        "phase_a": _audit_projection("phase-a", phase_a_report),
        "phase_b": _audit_projection("phase-b", phase_b_report),
    }
    if replication_audit is not None:
        phase_summaries["phase_a_replication"] = replication_audit
    result = {
        "schema": SCHEMA,
        "complete": all(item.get("complete") is True for item in phase_summaries.values()),
        "canonical_arm_order": list(CANONICAL_ARM_ORDER),
        "pair_ordering_policy": "arm keys use canonical registered arm order, never per-task rotated plan order",
        "phase_audit": phase_summaries,
        "experimental_registry": dict(experimental_registry_audit or {"status": "not_supplied"}),
        "roster_alignment": _roster_alignment([phase_a, phase_b]),
        "replication_subset_alignment": replication_alignment,
        "comparisons": comparisons,
        "interpretation_notes": [
            "The complete flag describes artifact and accounting reconciliation, not successful model execution or validity of a replication batch. Inspect per-arm agent failures and unavailable usage before interpreting outcomes.",
            "Every expected eligible attempt remains in all-attempt and pair denominators; missing records and missing usage are explicit and are never imputed as zero.",
            "Input, cached input, uncached input, output, and total model tokens are reported separately; cached input is a subset of input and is never added again.",
            "Pairwise token and time ratios use only matched pairs with both values observed; reports show their coverage and per-task medians separately.",
            "Agent wall time excludes checkout and pack preparation; benchmark attempt elapsed starts before checkout/snapshot and ends after independent grading. Pack time is reported separately and excludes tokenizer initialization and process import startup.",
            "Pack tokens are initial-context tokens, not model tokens. Both-solved-only token comparisons are secondary and conditional.",
            "Fixed-pool provenance is checked per matched task for Phase A structure vs Phase B spans/semantic arms using candidate_pool_sha256, evaluator/scorer versions, and registered prototype hashes. candidate_problem_sha256 is reported separately because scores/covers may change. Focus-global is excluded from this equality check because its global retrieval pool differs.",
            "Where pack.json is available, the report also compares whole-pool selection_problem IDs/costs and protected fields for common selected candidates. Full source fields for unselected pool members are not persisted in pack.json, so a pool-hash mismatch with identical IDs/costs cannot be attributed to a specific unselected field from these artifacts alone.",
            "Single attempts per task are descriptive. No confidence intervals or significance claims are computed.",
            "Audit inputs are plans, summary/record JSON, results JSONL, and Codex usage logs; implementation patch files are never opened.",
            "An optional independent pool-consistency snapshot classifies known metadata-order and task-manifest differences while retaining the original pool hashes and all attempts.",
            "A symbol-list-order-only diagnosis remains an actual input difference, not an equivalence claim: the semantic scorer serializes symbols[:24] in stored order. Canonicalized fingerprints are used only to localize the differing field; no input is normalized.",
            "Pool-consistency snapshot classifications apply only to the primary Phase A versus Phase B records used to build that snapshot; Phase A replication pairs remain unclassified unless supplied with their own reconstruction snapshot.",
        ],
    }
    _attach_pool_consistency_diagnostics(result, pool_consistency_audit)
    return result


def _read_plan(path: Path) -> Mapping[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, Mapping):
        raise ValueError(f"phase plan is not a JSON object: {path}")
    return value


def build_report(
    phase_a_root: str | Path,
    phase_a_plan_path: str | Path,
    phase_b_root: str | Path,
    phase_b_plan_path: str | Path,
    *,
    replication_root: str | Path | None = None,
    replication_plan_path: str | Path | None = None,
    experimental_registry_path: str | Path | None = None,
    pool_consistency_audit_path: str | Path | None = None,
) -> dict[str, Any]:
    """Audit each phase with the existing reducer, then compare canonical pairs."""
    if (replication_root is None) != (replication_plan_path is None):
        raise ValueError("replication root and plan must be supplied together")
    root = _project_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from bench.broad_eval.summarize import build_report as build_phase_audit

    phase_a_root, phase_a_plan_path = Path(phase_a_root), Path(phase_a_plan_path)
    phase_b_root, phase_b_plan_path = Path(phase_b_root), Path(phase_b_plan_path)
    experimental_registry_path = Path(experimental_registry_path) if experimental_registry_path else root / "bench/broad_eval/experimental-registry.json"
    expected_versions, registry_audit = _expected_versions_from_registry(experimental_registry_path)
    pool_consistency_audit_path = Path(pool_consistency_audit_path) if pool_consistency_audit_path else (
        root / "bench/broad_eval/proposal-audit/pool-consistency.snapshot-20261014T0524Z.json"
    )
    try:
        pool_consistency_audit = json.loads(pool_consistency_audit_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        pool_consistency_audit = None
    if not isinstance(pool_consistency_audit, Mapping):
        pool_consistency_audit = None
    phase_a_plan = _read_plan(phase_a_plan_path)
    phase_b_plan = _read_plan(phase_b_plan_path)
    phase_a_report = build_phase_audit(phase_a_root, phase_a_plan_path)
    phase_b_report = build_phase_audit(phase_b_root, phase_b_plan_path)
    replication_plan = replication_report = None
    if replication_root is not None and replication_plan_path is not None:
        replication_plan_path = Path(replication_plan_path)
        replication_plan = _read_plan(replication_plan_path)
        replication_report = build_phase_audit(replication_root, replication_plan_path)
    report = build_cross_phase_report(
        phase_a_plan,
        phase_a_report,
        phase_b_plan,
        phase_b_report,
        replication_plan=replication_plan,
        replication_report=replication_report,
        expected_versions=expected_versions,
        experimental_registry_audit=registry_audit,
        pool_consistency_audit=pool_consistency_audit,
    )
    report["inputs"] = {
        "phase_a_root": str(phase_a_root.resolve()),
        "phase_a_plan": {"path": str(phase_a_plan_path.resolve()), "sha256": _sha256(phase_a_plan_path)},
        "phase_b_root": str(phase_b_root.resolve()),
        "phase_b_plan": {"path": str(phase_b_plan_path.resolve()), "sha256": _sha256(phase_b_plan_path)},
        "experimental_registry": {
            "path": str(experimental_registry_path.resolve()),
            "sha256": _sha256(experimental_registry_path),
        },
        "pool_consistency_audit": {
            "path": str(pool_consistency_audit_path.resolve()),
            "sha256": _sha256(pool_consistency_audit_path),
            "status": "loaded" if pool_consistency_audit is not None else "unavailable",
        },
    }
    if replication_root is not None and replication_plan_path is not None:
        report["inputs"]["replication_root"] = str(Path(replication_root).resolve())
        report["inputs"]["replication_plan"] = {
            "path": str(Path(replication_plan_path).resolve()),
            "sha256": _sha256(Path(replication_plan_path)),
        }
    return report


def _format_number(value: Any, digits: int = 3) -> str:
    if not _is_number(value):
        return "n/a"
    return f"{float(value):.{digits}f}"


def render_markdown(report: Mapping[str, Any]) -> str:
    lines = ["# Broad evaluation cross-phase comparison", ""]
    audits = report.get("phase_audit", {})
    for name, label in (("phase_a", "Phase A"), ("phase_b", "Phase B"), ("phase_a_replication", "Phase A replication")):
        audit = audits.get(name) if isinstance(audits, Mapping) else None
        if isinstance(audit, Mapping):
            lines.append(
                f"- {label}: **{audit.get('recorded_expected_attempt_count', 0)}/"
                f"{audit.get('planned_attempt_count', 0)} attempts recorded**; "
                f"{audit.get('missing_expected_attempt_count', 0)} missing; "
                f"audit complete: **{audit.get('complete')}**."
            )
            by_arm = audit.get("by_arm", {})
            failures = sum(item.get("agent_failure_count", 0) for item in by_arm.values() if isinstance(item, Mapping)) if isinstance(by_arm, Mapping) else 0
            if failures:
                lines.append(f"- **{label} execution warning: {failures} agent processes failed.** Retained grade outcomes and timings are accounting evidence; infrastructure-affected attempts do not establish clean replication or efficiency.")
    alignment = report.get("roster_alignment", {})
    if isinstance(alignment, Mapping):
        lines.append(
            f"- Primary Phase A/B shared roster: **{alignment.get('eligible_in_all_phases_count', 0)}** tasks eligible in both phases; "
            f"eligibility mismatches: **{alignment.get('eligibility_mismatch_count', 0)}**."
        )
    replication_alignment = report.get("replication_subset_alignment")
    if isinstance(replication_alignment, Mapping):
        lines.append(
            "- Optional Phase C replication subset: **"
            f"{replication_alignment.get('overlapping_eligible_task_count', 0)}/"
            f"{replication_alignment.get('primary_eligible_task_count', 0)}** primary-eligible tasks selected; "
            f"{replication_alignment.get('primary_tasks_not_selected_for_replication_count', 0)} not selected; "
            "eligibility mismatches among overlapping planned tasks: **"
            f"{replication_alignment.get('eligibility_mismatch_count_on_overlapping_planned_tasks', 0)}**."
        )
    lines.extend(["", "Audit completeness means records and usage projections reconcile; it does not mean all agent processes completed successfully.", "", "## All-attempt outcomes by phase and arm", ""])
    lines.extend([
        "These per-arm totals retain each arm's planned attempt denominator. Missing usage is shown through observed/planned coverage; tokens per solved task is emitted only with complete total-token usage.",
        "",
        "| Phase | Arm | Solved tasks / planned tasks | Total tokens observed / planned attempts | Tokens per solved task | Agent wall median (s) | Pack token sum | Pack seconds median |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for phase_name, phase_label in (
        ("phase_a", "Phase A"),
        ("phase_b", "Phase B"),
        ("phase_a_replication", "Phase A replication"),
    ):
        phase = audits.get(phase_name) if isinstance(audits, Mapping) else None
        by_arm = phase.get("by_arm", {}) if isinstance(phase, Mapping) else {}
        if not isinstance(by_arm, Mapping):
            continue
        for arm, item in sorted(by_arm.items(), key=lambda row: _canonical_arm_sort_key(str(row[0]))):
            if not isinstance(item, Mapping):
                continue
            metrics = item.get("per_attempt_metrics", {})
            metrics = metrics if isinstance(metrics, Mapping) else {}
            total = metrics.get("total_tokens", {})
            wall = metrics.get("agent_wall_seconds", {})
            pack_tokens = metrics.get("pack_tokens", {})
            pack_seconds = metrics.get("pack_total_seconds", {})
            total = total if isinstance(total, Mapping) else {}
            wall = wall if isinstance(wall, Mapping) else {}
            pack_tokens = pack_tokens if isinstance(pack_tokens, Mapping) else {}
            pack_seconds = pack_seconds if isinstance(pack_seconds, Mapping) else {}
            solved_count = item.get("solved_task_count", 0)
            solved_text = f"{solved_count}/{item.get('planned_task_count', 0)}"
            token_text = (
                f"{total.get('sum_observed')} / {item.get('planned_attempt_count', 0)} "
                f"({total.get('observed_count', 0)} observed)"
            )
            tokens_per_solve = item.get("tokens_per_solved_task")
            if tokens_per_solve is None:
                tokens_per_solve_text = "n/a (0 solved)" if solved_count == 0 else "incomplete"
            else:
                tokens_per_solve_text = _format_number(tokens_per_solve)
            lines.append(
                f"| {phase_label} | {arm} | {solved_text} | {token_text} | {tokens_per_solve_text} | "
                f"{_format_number(wall.get('median_observed'))} | {_format_number(pack_tokens.get('sum_observed'))} | "
                f"{_format_number(pack_seconds.get('median_observed'))} |"
            )
    lines.extend([
        "",
        "Pair summaries below keep every planned task-attempt pair in the denominator. Ratios use only pairs with both values observed; coverage and missingness are shown separately.",
        "",
        "| Comparison | Planned pairs | Both records | Missing pair records | A-only solves | B-only solves | Total-token ratio B/A (complete usage pairs) | Median per-task total-token change | Benchmark elapsed A/B sums (s) | Agent wall A/B sums (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    comparisons = report.get("comparisons", {})
    if isinstance(comparisons, Mapping):
        for group_name, groups in comparisons.items():
            if not isinstance(groups, Mapping):
                continue
            for key, group in groups.items():
                summary = group.get("summary", {}) if isinstance(group, Mapping) else {}
                solved = summary.get("solve_comparison", {}) if isinstance(summary, Mapping) else {}
                metrics = summary.get("paired_metrics", {}) if isinstance(summary, Mapping) else {}
                total = metrics.get("total_tokens", {}) if isinstance(metrics, Mapping) else {}
                elapsed = metrics.get("attempt_elapsed_seconds", {}) if isinstance(metrics, Mapping) else {}
                agent_wall = metrics.get("agent_wall_seconds", {}) if isinstance(metrics, Mapping) else {}
                label = f"{group_name}: {summary.get('arm_a')} vs {summary.get('arm_b')}"
                ratio = _format_number(total.get("aggregate_ratio_b_over_a_on_complete_pair_subset"))
                if total.get("observed_complete_pair_count", 0):
                    ratio += f" ({total['observed_complete_pair_count']} pairs)"
                elapsed_a = _format_number(elapsed.get("sum_a_on_complete_pair_subset"))
                elapsed_b = _format_number(elapsed.get("sum_b_on_complete_pair_subset"))
                elapsed_pair_count = elapsed.get("observed_complete_pair_count", 0)
                elapsed_text = f"{elapsed_a} / {elapsed_b} ({elapsed_pair_count})"
                wall_a = _format_number(agent_wall.get("sum_a_on_complete_pair_subset"))
                wall_b = _format_number(agent_wall.get("sum_b_on_complete_pair_subset"))
                wall_pair_count = agent_wall.get("observed_complete_pair_count", 0)
                wall_text = f"{wall_a} / {wall_b} ({wall_pair_count})"
                lines.append(
                    f"| {label} | {summary.get('planned_task_attempt_pair_count', 0)} | "
                    f"{summary.get('both_records_present_count', 0)} | {summary.get('missing_pair_record_count', 0)} | "
                    f"{solved.get('solved_by_arm_a_only_attempt_count', 0)} | "
                    f"{solved.get('solved_by_arm_b_only_attempt_count', 0)} | {ratio} | "
                    f"{_format_number(total.get('median_per_task_percent_change_b_vs_a'))}% | {elapsed_text} | {wall_text} |"
                )
    lines.extend(["", "## Fixed-pool pack provenance", ""])
    pool_diagnostic = report.get("pool_consistency_diagnostic_summary", {})
    inputs = report.get("inputs", {})
    pool_input = inputs.get("pool_consistency_audit", {}) if isinstance(inputs, Mapping) else {}
    if (
        isinstance(pool_diagnostic, Mapping)
        and pool_diagnostic.get("status") == "provided"
        and isinstance(pool_input, Mapping)
        and pool_input.get("sha256") == "b6fd9a50959ad31eb00c56ae6a6c35334c35cf155365a7585bf1b3a52b999f66"
    ):
        reconstruction_note = (
            "pack.json itself does not persist all protected fields for unselected candidates. The supplied independent reconstruction snapshot rebuilds the original pool fingerprints from persisted pre-agent index caches plus compact costs/pins/conflicts and reports 28/28 hashes matching the recorded fingerprints; it also identifies symbol-list-order and task-input/membership differences."
        )
    elif isinstance(pool_diagnostic, Mapping) and pool_diagnostic.get("status") == "provided":
        reconstruction_note = (
            "pack.json itself does not persist all protected fields for unselected candidates. The supplied independent snapshot records its per-pair reconstruction and field/task-difference diagnoses; its path/hash and covered-pair count are included in JSON."
        )
    else:
        reconstruction_note = (
            "pack.json itself does not persist all protected fields for unselected candidates. An optional independent reconstruction snapshot can use persisted pre-agent index caches plus compact costs/pins/conflicts to verify original pool fingerprints and diagnose differences."
        )
    lines.extend([
        "This audit compares the Phase A structure arm with Phase B spans/semantic on matched task attempts. Exact candidate-pool SHA-256 equality is the fixed-pool check; candidate-problem SHA-256 may differ because the scored values and covers are treatment outputs. Focus-global is excluded because its retrieval pool differs. Whole-pool ID/cost checks and selected-candidate protected-field checks use pack.json. "
        + reconstruction_note
        + " A symbol-list-order-only diagnosis remains a real input difference: the semantic scorer serializes symbols[:24] in stored order. The diagnosis localizes the mismatch but does not make it equivalent or count as fixed-pool verification; inputs are not normalized.",
        "",
        "| Pair | Planned attempts | Same task manifests | Different manifests | Pool hashes same | Different | Unavailable | Symbol-order differences diagnosed | Input/membership diagnostics | Other/unavailable diagnostics | Pack JSON pairs | Pool IDs only A/B | Common-ID cost diffs | Selected protected field diffs | Version/hash match | Version mismatch | Exact fixed-pool verified |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    comparisons = report.get("comparisons", {})
    for comparison_name in ("phase_a_vs_phase_b", "phase_a_replication_vs_phase_b"):
        phase_pairs = comparisons.get(comparison_name, {}) if isinstance(comparisons, Mapping) else {}
        if not isinstance(phase_pairs, Mapping):
            continue
        for _, group in phase_pairs.items():
            summary = group.get("summary", {}) if isinstance(group, Mapping) else {}
            audit = summary.get("fixed_pool_pack_audit") if isinstance(summary, Mapping) else None
            if not isinstance(audit, Mapping):
                continue
            pool = audit.get("candidate_pool_fingerprint", {})
            versions = audit.get("version_checks", {})
            fixed = audit.get("fixed_pool_contract", {})
            composition = audit.get("pack_json_candidate_composition", {})
            input_control = audit.get("task_manifest_control", {})
            diagnostics = audit.get("independent_pool_consistency_diagnostic_counts", {})
            selected_field_diffs = composition.get("selected_common_protected_field_difference_counts", {})
            selected_field_diff_count = sum(
                value for value in selected_field_diffs.values() if isinstance(value, int)
            )
            lines.append(
                f"| {comparison_name}: {audit.get('phase_a_arm')} vs {audit.get('phase_b_arm')} | {audit.get('planned_attempt_pair_count', 0)} | "
                f"{input_control.get('same_actual_manifest_count', 0)} | {input_control.get('different_actual_manifest_count', 0)} | "
                f"{pool.get('same_count', 0)} | {pool.get('different_count', 0)} | {pool.get('unavailable_count', 0)} | "
                f"{diagnostics.get('symbol_list_order_only', 0)} | "
                f"{diagnostics.get('task_input_or_candidate_membership_difference', 0)} | "
                f"{sum(value for status, value in diagnostics.items() if status not in {'symbol_list_order_only', 'task_input_or_candidate_membership_difference'})} | "
                f"{composition.get('pair_count_with_both_pack_json', 0)} | "
                f"{composition.get('only_a_candidate_id_count_sum', 0)} / {composition.get('only_b_candidate_id_count_sum', 0)} | "
                f"{composition.get('common_id_cost_difference_count_sum', 0)} | {selected_field_diff_count} | "
                f"{versions.get('both_sides_match_expected_count', 0)} | {versions.get('any_side_mismatch_count', 0)} | "
                f"{fixed.get('verified_count', 0)} |"
            )
    lines.extend([
        "",
        "Input, cached input, uncached input, output, and total model tokens are reported as separate fields in JSON; cached input is a subset and is not added to total again. Pack tokens are separate from model tokens. Benchmark attempt elapsed starts before checkout/snapshot and pack preparation and ends after independent grading; it is not pure user completion latency. Agent wall time excludes checkout, pack preparation, and grading. The separately measured pack time excludes tokenizer initialization and process import startup.",
        "",
        "Both-solved token comparisons are secondary and conditional. Single attempts per task are descriptive, without confidence intervals or significance claims. Missing results and unavailable usage are not zero-valued observations.",
        "",
    ])
    return "\n".join(lines)


def write_report(
    output_dir: str | Path,
    phase_a_root: str | Path,
    phase_a_plan_path: str | Path,
    phase_b_root: str | Path,
    phase_b_plan_path: str | Path,
    *,
    replication_root: str | Path | None = None,
    replication_plan_path: str | Path | None = None,
    experimental_registry_path: str | Path | None = None,
    pool_consistency_audit_path: str | Path | None = None,
) -> tuple[Path, Path, dict[str, Any]]:
    report = build_report(
        phase_a_root,
        phase_a_plan_path,
        phase_b_root,
        phase_b_plan_path,
        replication_root=replication_root,
        replication_plan_path=replication_plan_path,
        experimental_registry_path=experimental_registry_path,
        pool_consistency_audit_path=pool_consistency_audit_path,
    )
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / REPORT_JSON
    markdown_path = output_dir / REPORT_MARKDOWN
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    markdown_path.write_text(render_markdown(report), encoding="utf-8")
    return json_path, markdown_path, report


def main() -> int:
    root = _project_root()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase-a-root", type=Path, default=root / "runs/broad-eval/phase-a")
    parser.add_argument("--phase-a-plan", type=Path, default=root / "bench/broad_eval/phase-a-plan.json")
    parser.add_argument("--phase-b-root", type=Path, default=root / "runs/broad-eval/phase-b")
    parser.add_argument("--phase-b-plan", type=Path, default=root / "bench/broad_eval/phase-b-plan.json")
    parser.add_argument("--replication-root", type=Path)
    parser.add_argument("--replication-plan", type=Path)
    parser.add_argument("--experimental-registry", type=Path, default=root / "bench/broad_eval/experimental-registry.json")
    parser.add_argument(
        "--pool-consistency-audit",
        type=Path,
        default=root / "bench/broad_eval/proposal-audit/pool-consistency.snapshot-20261014T0524Z.json",
    )
    parser.add_argument("--output-dir", type=Path, default=root / "runs/broad-eval/cross-phase")
    args = parser.parse_args()
    if (args.replication_root is None) != (args.replication_plan is None):
        parser.error("--replication-root and --replication-plan must be supplied together")
    json_path, markdown_path, report = write_report(
        args.output_dir,
        args.phase_a_root,
        args.phase_a_plan,
        args.phase_b_root,
        args.phase_b_plan,
        replication_root=args.replication_root,
        replication_plan_path=args.replication_plan,
        experimental_registry_path=args.experimental_registry,
        pool_consistency_audit_path=args.pool_consistency_audit,
    )
    print(json.dumps({
        "json": str(json_path),
        "markdown": str(markdown_path),
        "complete": report["complete"],
        "phase_a_recorded": report["phase_audit"]["phase_a"]["recorded_expected_attempt_count"],
        "phase_a_planned": report["phase_audit"]["phase_a"]["planned_attempt_count"],
        "phase_b_recorded": report["phase_audit"]["phase_b"]["recorded_expected_attempt_count"],
        "phase_b_planned": report["phase_audit"]["phase_b"]["planned_attempt_count"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
