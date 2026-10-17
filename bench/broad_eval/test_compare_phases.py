"""Synthetic tests for the phase comparison report; no campaign outcomes."""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.broad_eval.compare_phases import (
    build_cross_phase_report,
    canonical_arm_pair,
    canonical_pair_key,
    render_markdown,
)


EXPECTED_VERSIONS = {
    "greedy-structure": {"name": "structure", "version": "structure.v1"},
    "greedy-spans_v3": {
        "name": "spans_v3",
        "version": "spans.v3",
        "module_sha256": "source-spans",
        "manifest_sha256": "manifest-spans",
    },
    "greedy-semantic_v3": {
        "name": "semantic_v3",
        "version": "semantic.v3",
        "module_sha256": "source-semantic",
        "manifest_sha256": "manifest-semantic",
    },
}


def _write_synthetic_phase(
    root: Path,
    phase: str,
    arms_by_task: dict[str, list[str]],
    *,
    pool_overrides: dict[tuple[str, str], str] | None = None,
    missing: set[tuple[str, str]] | None = None,
    missing_usage: set[tuple[str, str]] | None = None,
    manifest_hashes: dict[str, str] | None = None,
) -> tuple[dict, dict]:
    root.mkdir(parents=True, exist_ok=True)
    pool_overrides = pool_overrides or {}
    missing = missing or set()
    missing_usage = missing_usage or set()
    manifest_hashes = manifest_hashes or {}
    plan_tasks = []
    rows = []
    for task_index, (task_id, arms) in enumerate(arms_by_task.items(), start=1):
        manifest_hash = manifest_hashes.get(task_id, f"manifest-{task_id}")
        manifest_path = str(root / "synthetic-manifests" / f"{task_id}.json")
        plan_tasks.append({
            "id": task_id,
            "repo": "synthetic",
            "eligible": True,
            "status": "eligible",
            "attempt_numbers": [1],
            "arms": arms,
            "manifest_path": manifest_path,
            "manifest_sha256": manifest_hash,
        })
        task_root = root / task_id
        task_root.mkdir(parents=True, exist_ok=True)
        (task_root / "summary.json").write_text(json.dumps({
            "status": "complete",
            "task_ids": [task_id],
            "manifest_path": manifest_path,
            "manifest_sha256": manifest_hash,
            "runner_config_sha256": f"config-{phase}-{task_id}",
        }), encoding="utf-8")
        for arm_index, arm in enumerate(arms, start=1):
            identity = (task_id, arm)
            pool = pool_overrides.get(identity, f"pool-{task_index}")
            problem = f"problem-{task_id}-{arm}"
            version = {
                "greedy-structure": ("structure", "structure.v1", None, None),
                "greedy-spans_v3": ("spans_v3", "spans.v3", "source-spans", "manifest-spans"),
                "greedy-semantic_v3": ("semantic_v3", "semantic.v3", "source-semantic", "manifest-semantic"),
                "ordinary": ("baseline", "baseline.v1", None, None),
                "greedy-focus-global": ("focus", "focus.v1", None, None),
            }[arm]
            name, scorer_version, source_hash, manifest_hash = version
            file_path = root / task_id / "attempts" / f"a1-{arm}" / "record.json"
            if identity in missing:
                rows.append({
                    "task_id": task_id,
                    "repository": "synthetic",
                    "attempt": 1,
                    "arm": arm,
                    "record_status": "missing",
                    "solved": False,
                    "usage_missing": True,
                    "record_sources": [],
                    "nested_record_path": None,
                })
                continue

            file_path.parent.mkdir(parents=True, exist_ok=True)
            scorer = {"name": name, "version": scorer_version}
            if source_hash:
                scorer.update({
                    "experimental_source_sha256": source_hash,
                    "experimental_manifest_sha256": manifest_hash,
                })
            nested = {
                "task_id": task_id,
                "attempt": 1,
                "arm": arm,
                "pack": {
                    "json_path": "pack.json",
                    "metadata": {
                        "candidate_pool_sha256": pool,
                        "candidate_problem_sha256": problem,
                        "evaluator": {"name": name, "version": scorer_version, "fixed_pool": True},
                        "scorer": scorer,
                    },
                },
            }
            file_path.write_text(json.dumps(nested), encoding="utf-8")
            candidate_id = f"{task_id}:candidate"
            candidate = {
                "id": candidate_id,
                "path": f"src/{task_id}.py",
                "start_line": 1,
                "end_line": 2,
                "text": "def candidate(): return 1",
                "sha256": f"source-{task_id}",
                "kind": "code",
                "symbols": ["candidate"],
                "fallback": False,
                "partial": False,
                "window": 0,
                "window_count": 1,
                "role": "source",
                "cost": 5,
                "mandatory": False,
                "conflicts": [],
                "value": 10,
                "covers": [],
            }
            (file_path.parent / "pack.json").write_text(json.dumps({
                "selection_problem": {"candidates": [
                    {"id": candidate_id, "cost": 5, "value": 10, "covers": [], "mandatory": False, "conflicts": []},
                    {"id": f"{task_id}:other", "cost": 7, "value": 20, "covers": [], "mandatory": False, "conflicts": []},
                ]},
                "selected": [candidate],
            }), encoding="utf-8")
            no_usage = identity in missing_usage
            rows.append({
                "task_id": task_id,
                "repository": "synthetic",
                "attempt": 1,
                "arm": arm,
                "record_status": "recorded",
                "solved": task_index == 1 and arm in {"greedy-structure", "greedy-semantic_v3"},
                "agent_status": "timeout" if task_index == 2 and arm == "greedy-spans_v3" else "completed",
                "agent_timed_out": task_index == 2 and arm == "greedy-spans_v3",
                "test_status": "not_run",
                "apply_status": "complete",
                "error": None,
                "input_tokens": None if no_usage else 100 * arm_index,
                "cached_input_tokens": None if no_usage else 10 * arm_index,
                "uncached_input_tokens": None if no_usage else 90 * arm_index,
                "output_tokens": None if no_usage else 20 * arm_index,
                "total_tokens": None if no_usage else 100 * arm_index + 20 * arm_index,
                "usage_missing": no_usage,
                "agent_wall_seconds": 7.0 * arm_index,
                "attempt_elapsed_seconds": 10.0 * arm_index,
                "pack_present": True,
                "pack_tokens": 30 * arm_index,
                "pack_total_seconds": 1.0 * arm_index,
                "retrieval_seconds": 0.2 * arm_index,
                "evaluation_seconds": 0.1 * arm_index,
                "pack_text_sha256": f"text-{task_id}-{arm}",
                "candidate_pool_sha256": pool,
                "candidate_problem_sha256": problem,
                "raw_token_projection": {"status": "match", "raw_totals": {"input_tokens": 100}},
                "codex_log_audit": {"status": "match"},
                "record_sources": ["results.jsonl", "nested record.json"],
                "record_projection_match": True,
                "nested_record_path": str(file_path),
            })
    plan = {"attempts_per_task": 1, "tasks": plan_tasks}
    report = {
        "phase": phase,
        "complete": False,
        "output_root": str(root),
        "eligibility": {"eligible_task_count": len(plan_tasks), "roster_task_count": len(plan_tasks)},
        "planned_attempt_count": sum(len(t["arms"]) for t in plan_tasks),
        "recorded_expected_attempt_count": sum(r.get("record_status") != "missing" for r in rows),
        "missing_expected_attempt_count": sum(r.get("record_status") == "missing" for r in rows),
        "records": rows,
        "audit_errors": [],
        "by_arm": {},
    }
    return plan, report


def test_canonical_arm_pair_ignores_rotated_order() -> None:
    assert canonical_arm_pair("greedy-focus-global", "ordinary") == ("ordinary", "greedy-focus-global")
    assert canonical_pair_key("greedy-spans_v3", "greedy-structure") == (
        "greedy-structure__vs__greedy-spans_v3"
    )


def test_cross_phase_pairs_preserve_missing_usage_and_audit_fixed_pool(tmp_path: Path) -> None:
    task_ids = ["task-a", "task-b"]
    phase_a_plan, phase_a = _write_synthetic_phase(
        tmp_path / "phase-a",
        "phase-a",
        {
            task_ids[0]: ["greedy-focus-global", "greedy-structure", "ordinary"],
            task_ids[1]: ["ordinary", "greedy-structure", "greedy-focus-global"],
        },
    )
    phase_b_plan, phase_b = _write_synthetic_phase(
        tmp_path / "phase-b",
        "phase-b",
        {
            task_ids[0]: ["greedy-semantic_v3", "greedy-spans_v3"],
            task_ids[1]: ["greedy-spans_v3", "greedy-semantic_v3"],
        },
        pool_overrides={
            ("task-a", "greedy-spans_v3"): "symbol-order-changed-pool",
            ("task-b", "greedy-spans_v3"): "membership-changed-pool",
        },
        missing_usage={("task-b", "greedy-spans_v3")},
        missing={("task-b", "greedy-semantic_v3")},
        manifest_hashes={"task-b": "changed-manifest-task-b"},
    )
    phase_a["by_arm"] = {
        "greedy-structure": {
            "planned_task_count": 2,
            "planned_attempt_count": 2,
            "solved_task_count": 1,
            "tokens_per_solved_task": 240,
            "per_attempt_metrics": {
                "total_tokens": {"sum_observed": 240, "observed_count": 2},
                "agent_wall_seconds": {"median_observed": 8},
                "pack_tokens": {"sum_observed": 60},
                "pack_total_seconds": {"median_observed": 2},
            },
        }
    }
    report = build_cross_phase_report(
        phase_a_plan,
        phase_a,
        phase_b_plan,
        phase_b,
        expected_versions=EXPECTED_VERSIONS,
        pool_consistency_audit={"pairs": [
            {
                "task_id": "task-a",
                "arm": "greedy-spans_v3",
                "candidate_ids_identical": True,
                "common_candidate_count": 2,
                "protected_field_difference_counts": {"symbols": 1},
                "symbol_order_canonicalized_fingerprints_equal": True,
                "task_field_differences": [],
                "original_pool_fingerprints_equal": False,
            },
            {
                "task_id": "task-b",
                "arm": "greedy-spans_v3",
                "candidate_ids_identical": False,
                "common_candidate_count": 1,
                "protected_field_difference_counts": {},
                "symbol_order_canonicalized_fingerprints_equal": False,
                "task_field_differences": ["diagnostics"],
                "original_pool_fingerprints_equal": False,
            },
        ]},
    )
    pairs = report["comparisons"]["phase_a_vs_phase_b"]

    structure_vs_spans = pairs["greedy-structure__vs__greedy-spans_v3"]
    summary = structure_vs_spans["summary"]
    assert summary["arm_a"] == "greedy-structure"
    assert summary["arm_b"] == "greedy-spans_v3"
    assert summary["planned_task_attempt_pair_count"] == 2
    assert summary["paired_metrics"]["total_tokens"]["observed_complete_pair_count"] == 1
    assert summary["paired_metrics"]["total_tokens"]["missing_pair_count"] == 1
    assert summary["solve_comparison"]["both_records_present_count"] == 2
    assert summary["solve_comparison"]["solved_by_arm_a_only_attempt_count"] == 1
    assert summary["solve_comparison"]["neither_solved_attempt_count"] == 1
    assert summary["paired_metrics"]["attempt_elapsed_seconds"]["observed_complete_pair_count"] == 2
    assert summary["paired_metrics"]["agent_wall_seconds"]["observed_complete_pair_count"] == 2

    pool_audit = summary["fixed_pool_pack_audit"]
    assert pool_audit["candidate_pool_fingerprint"] == {
        "same_count": 0,
        "different_count": 2,
        "unavailable_count": 0,
        "interpretation": "same SHA-256 verifies the indexed candidate pool for the matched task attempt; mismatches require review",
    }
    assert pool_audit["candidate_problem_fingerprint"]["different_count"] == 2
    assert pool_audit["version_checks"]["both_sides_match_expected_count"] == 2
    assert pool_audit["version_checks"]["any_side_mismatch_count"] == 0
    assert pool_audit["fixed_pool_contract"]["verified_count"] == 0
    assert pool_audit["fixed_pool_contract"]["exact_hash_mismatch_count"] == 2
    assert pool_audit["fixed_pool_contract"]["symbol_list_order_difference_diagnostic_count"] == 1
    assert pool_audit["fixed_pool_contract"]["task_input_or_candidate_membership_difference_count"] == 1
    diagnostics = pool_audit["independent_pool_consistency_diagnostic_counts"]
    assert diagnostics["symbol_list_order_only"] == 1
    assert diagnostics["task_input_or_candidate_membership_difference"] == 1
    span_rows = {r["task_id"]: r for r in pool_audit["records"]}
    assert span_rows["task-a"]["independent_pool_consistency_audit"]["status"] == "symbol_list_order_only"
    assert span_rows["task-a"]["fixed_pool_contract_status"] == "symbol_list_order_difference_diagnostic"
    assert span_rows["task-b"]["independent_pool_consistency_audit"]["task_field_differences"] == ["diagnostics"]
    assert pool_audit["task_manifest_control"]["same_actual_manifest_count"] == 1
    assert pool_audit["task_manifest_control"]["different_actual_manifest_count"] == 1
    composition = pool_audit["pack_json_candidate_composition"]
    assert composition["pair_count_with_both_pack_json"] == 2
    assert composition["common_candidate_id_count_sum"] == 4
    assert composition["only_a_candidate_id_count_sum"] == 0
    assert composition["only_b_candidate_id_count_sum"] == 0
    assert composition["common_id_cost_difference_count_sum"] == 0
    assert composition["selected_common_protected_field_difference_counts"]["text"] == 0

    structure_vs_semantic = pairs["greedy-structure__vs__greedy-semantic_v3"]["summary"]
    assert structure_vs_semantic["planned_task_attempt_pair_count"] == 2
    assert structure_vs_semantic["both_records_present_count"] == 1
    assert structure_vs_semantic["missing_pair_record_count"] == 1
    assert structure_vs_semantic["fixed_pool_pack_audit"]["candidate_pool_fingerprint"]["unavailable_count"] == 1
    assert "greedy-focus-global__vs__greedy-spans_v3" in pairs
    assert "fixed_pool_pack_audit" not in pairs["greedy-focus-global__vs__greedy-spans_v3"]["summary"]

    markdown = render_markdown(report)
    assert "Phase A | greedy-structure | 1/2 | 240 / 2 (2 observed) | 240.000" in markdown
    assert "Benchmark elapsed A/B sums" in markdown
    assert "Agent wall A/B sums" in markdown
    assert "not pure user completion latency" in markdown
    assert "Focus-global is excluded" in markdown
    assert "semantic scorer serializes symbols[:24] in stored order" in markdown
    assert "Exact fixed-pool verified" in markdown


def test_expected_prototype_version_mismatch_is_visible(tmp_path: Path) -> None:
    phase_a_plan, phase_a = _write_synthetic_phase(
        tmp_path / "a", "phase-a", {"task-a": ["greedy-structure"]}
    )
    phase_b_plan, phase_b = _write_synthetic_phase(
        tmp_path / "b", "phase-b", {"task-a": ["greedy-spans_v3"]}
    )
    record_path = Path(phase_b["records"][0]["nested_record_path"])
    record = json.loads(record_path.read_text())
    record["pack"]["metadata"]["scorer"]["version"] = "wrong-version"
    record_path.write_text(json.dumps(record), encoding="utf-8")

    report = build_cross_phase_report(
        phase_a_plan,
        phase_a,
        phase_b_plan,
        phase_b,
        expected_versions=EXPECTED_VERSIONS,
    )
    audit = report["comparisons"]["phase_a_vs_phase_b"]["greedy-structure__vs__greedy-spans_v3"]["summary"]["fixed_pool_pack_audit"]
    assert audit["version_checks"]["any_side_mismatch_count"] == 1
    detail = audit["records"][0]["version_check_b"]
    assert detail["status"] == "mismatch"
    assert detail["mismatches"]["scorer_version"]["observed"] == "wrong-version"


def test_primary_pool_snapshot_is_not_reused_for_replication(tmp_path: Path) -> None:
    phase_a_plan, phase_a = _write_synthetic_phase(
        tmp_path / "a", "phase-a", {"task-a": ["greedy-structure"]}
    )
    phase_b_plan, phase_b = _write_synthetic_phase(
        tmp_path / "b", "phase-b", {"task-a": ["greedy-spans_v3"]},
        pool_overrides={("task-a", "greedy-spans_v3"): "different-pool"},
    )
    replication_plan, replication = _write_synthetic_phase(
        tmp_path / "c", "phase-a-replication", {"task-a": ["greedy-structure"]}
    )
    audit = {"pairs": [{
        "task_id": "task-a",
        "arm": "greedy-spans_v3",
        "candidate_ids_identical": True,
        "common_candidate_count": 2,
        "protected_field_difference_counts": {"symbols": 1},
        "symbol_order_canonicalized_fingerprints_equal": True,
        "task_field_differences": [],
        "original_pool_fingerprints_equal": False,
    }]}
    report = build_cross_phase_report(
        phase_a_plan,
        phase_a,
        phase_b_plan,
        phase_b,
        replication_plan=replication_plan,
        replication_report=replication,
        expected_versions=EXPECTED_VERSIONS,
        pool_consistency_audit=audit,
    )
    primary = report["comparisons"]["phase_a_vs_phase_b"]["greedy-structure__vs__greedy-spans_v3"]["summary"]["fixed_pool_pack_audit"]
    repeat = report["comparisons"]["phase_a_replication_vs_phase_b"]["greedy-structure__vs__greedy-spans_v3"]["summary"]["fixed_pool_pack_audit"]
    assert primary["records"][0]["independent_pool_consistency_audit"]["status"] == "symbol_list_order_only"
    assert "independent_pool_consistency_audit" not in repeat["records"][0]
    assert repeat["records"][0]["fixed_pool_contract_status"] == "mismatch"


def test_replication_subset_omissions_are_not_eligibility_mismatches(tmp_path: Path) -> None:
    primary_tasks = {"task-a": ["greedy-structure"], "task-b": ["greedy-structure"]}
    phase_a_plan, phase_a = _write_synthetic_phase(tmp_path / "a", "phase-a", primary_tasks)
    phase_b_plan, phase_b = _write_synthetic_phase(tmp_path / "b", "phase-b", primary_tasks)
    replication_plan, replication = _write_synthetic_phase(
        tmp_path / "c", "phase-a-replication", {"task-a": ["greedy-structure"]}
    )

    report = build_cross_phase_report(
        phase_a_plan,
        phase_a,
        phase_b_plan,
        phase_b,
        replication_plan=replication_plan,
        replication_report=replication,
        expected_versions=EXPECTED_VERSIONS,
    )

    assert report["roster_alignment"]["roster_task_count_union"] == 2
    assert report["roster_alignment"]["eligible_in_all_phases_count"] == 2
    assert report["roster_alignment"]["eligibility_mismatch_count"] == 0
    subset = report["replication_subset_alignment"]
    assert subset["primary_eligible_task_count"] == 2
    assert subset["replication_eligible_task_count"] == 1
    assert subset["overlapping_eligible_task_count"] == 1
    assert subset["primary_tasks_not_selected_for_replication"] == ["task-b"]
    assert subset["eligibility_mismatch_count_on_overlapping_planned_tasks"] == 0
    markdown = render_markdown(report)
    assert "Primary Phase A/B shared roster: **2** tasks eligible in both phases" in markdown
    assert "1/2** primary-eligible tasks selected; 1 not selected" in markdown
    assert "eligibility mismatches among overlapping planned tasks: **0**" in markdown
