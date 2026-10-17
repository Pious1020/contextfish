"""Regression tests for broad native evaluation completeness and accounting."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.broad_eval.summarize import build_report, render_markdown


ARMS = ["ordinary", "greedy-structure", "greedy-focus-global"]


def make_record(task_id, arm, *, solved, input_tokens, cached_tokens, output_tokens,
                attempt=1, pack_tokens=None, adapter="external", timeout=False):
    usage = None
    agent_usage = None
    if input_tokens is not None or output_tokens is not None:
        raw = {
            "input_tokens": input_tokens,
            "cached_input_tokens": cached_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens if input_tokens is not None and output_tokens is not None else None,
        }
        usage = {
            "raw": raw,
            "input_tokens": input_tokens,
            "cached_input_tokens": cached_tokens,
            "output_tokens": output_tokens,
            "total_tokens": raw["total_tokens"],
        }
        agent_usage = raw
    pack = None
    if arm != "ordinary":
        pack = {
            "tokens": pack_tokens,
            "text_sha256": f"pack-{task_id}-{arm}",
            "metadata": {
                "candidate_pool_sha256": "pool-hash",
                "candidate_problem_sha256": "problem-hash",
                "stats": {
                    "total_seconds": 0.5,
                    "retrieval_seconds": 0.1,
                    "evaluation_seconds": 0.2,
                },
            },
        }
    test_status = "passed" if solved else "failed"
    return {
        "task_id": task_id,
        "split": "heldout",
        "base_commit": "commit",
        "arm": arm,
        "attempt": attempt,
        "arm_order": ARMS.index(arm) + 1,
        "status": "complete",
        "agent": {
            "adapter": adapter,
            "status": "timeout" if timeout else "completed",
            "timed_out": timeout,
            "duration_seconds": 8.0,
            "usage": agent_usage,
        },
        "usage": usage or {
            "raw": None,
            "input_tokens": None,
            "cached_input_tokens": None,
            "output_tokens": None,
            "total_tokens": None,
        },
        "pack": pack,
        "independent_apply": {"status": "applied" if solved else "rejected"},
        "independent_test": {"status": test_status},
        "solved": solved,
        "error": None,
        "elapsed_seconds": 10.0,
    }


def task_summary(task_id, records, planned_arms):
    groups = {}
    for arm in planned_arms:
        rows = [row for row in records if row["arm"] == arm]
        usages = [row["usage"] for row in rows]

        def values(field):
            return [item.get(field) for item in usages if isinstance(item.get(field), int) and not isinstance(item.get(field), bool)]

        input_values = values("input_tokens")
        cached_values = values("cached_input_tokens")
        output_values = values("output_tokens")
        total_values = values("total_tokens")
        groups[arm] = {
            "attempts": len(rows),
            "solved": sum(row["solved"] for row in rows),
            "test_failures": sum(row["independent_test"]["status"] == "failed" for row in rows),
            "timeouts": sum(row["agent"]["timed_out"] for row in rows),
            "input_tokens_sum": sum(input_values) if len(input_values) == len(rows) else None,
            "input_tokens_sum_observed": sum(input_values) if input_values else None,
            "input_tokens_complete": len(input_values) == len(rows),
            "cached_input_tokens_sum_observed": sum(cached_values) if cached_values else None,
            "output_tokens_sum": sum(output_values) if len(output_values) == len(rows) else None,
            "output_tokens_sum_observed": sum(output_values) if output_values else None,
            "output_tokens_complete": len(output_values) == len(rows),
            "total_tokens_sum": sum(total_values) if len(total_values) == len(rows) else None,
            "total_tokens_sum_observed": sum(total_values) if total_values else None,
            "total_tokens_complete": len(total_values) == len(rows),
            "usage_observed_attempts": sum(item.get("input_tokens") is not None or item.get("output_tokens") is not None for item in usages),
            "usage_missing_attempts": sum(item.get("input_tokens") is None and item.get("output_tokens") is None for item in usages),
            "median_attempt_elapsed_seconds": 10.0 if rows else None,
        }
    return {
        "status": "complete",
        "arms": list(planned_arms),
        "task_ids": [task_id],
        "attempt_count": len(records),
        "infrastructure_failure_count": sum(row.get("status") == "infrastructure_error" for row in records),
        "summary_by_arm": groups,
    }


def write_task(root: Path, task_id: str, rows):
    task_root = root / task_id
    task_root.mkdir(parents=True)
    for row in rows:
        arm_index = ARMS.index(row["arm"]) + 1
        record_dir = task_root / "attempts" / task_id / f"attempt-{row['attempt']:03d}" / f"{arm_index:02d}-{row['arm']}"
        record_dir.mkdir(parents=True)
        record_path = record_dir / "record.json"
        row["artifact_dir"] = str(record_dir)
        record_path.write_text(json.dumps(row, indent=2))
    # Benchmark record.json and results.jsonl are mirrored attempt records.
    (task_root / "results.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    arms = list(dict.fromkeys(row["arm"] for row in rows))
    (task_root / "summary.json").write_text(json.dumps(task_summary(task_id, rows, arms), indent=2))


class BroadEvalSummaryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.plan_path = self.root / "plan.json"
        self.output_root = self.root / "phase-a"
        self.output_root.mkdir()
        self.plan = {
            "schema": "contextfish.broad-native-phase-plan.v1",
            "phase": "phase-a",
            "attempts_per_task": 1,
            "tasks": [
                {"id": "django__one", "repo": "django", "eligible": True, "status": "eligible", "arms": ARMS},
                {"id": "sympy__two", "repo": "sympy", "eligible": True, "status": "eligible", "arms": ARMS},
                {"id": "sphinx__three", "repo": "sphinx", "eligible": False, "status": "ineligible", "reason": "unavailable environment"},
            ],
        }
        self.plan_path.write_text(json.dumps(self.plan, indent=2))

        self.t1 = [
            make_record("django__one", "ordinary", solved=True, input_tokens=100, cached_tokens=20, output_tokens=10),
            make_record("django__one", "greedy-structure", solved=True, input_tokens=200, cached_tokens=40, output_tokens=20, pack_tokens=80),
            make_record("django__one", "greedy-focus-global", solved=False, input_tokens=300, cached_tokens=60, output_tokens=30, pack_tokens=90, timeout=True),
        ]
        self.t2 = [
            make_record("sympy__two", "ordinary", solved=False, input_tokens=1000, cached_tokens=200, output_tokens=100),
            make_record("sympy__two", "greedy-structure", solved=False, input_tokens=2000, cached_tokens=400, output_tokens=200, pack_tokens=100),
            # Focus is deliberately absent from both mirrored record stores.
        ]
        write_task(self.output_root, "django__one", self.t1)
        write_task(self.output_root, "sympy__two", self.t2)

    def tearDown(self):
        self.temp.cleanup()

    def test_registered_dispatcher_log_directory_is_not_an_unexpected_task(self):
        log_directory = self.output_root / "dispatch-logs"
        log_directory.mkdir()
        self.plan["dispatcher"] = {"stdout_stderr_directory": str(log_directory)}
        self.plan_path.write_text(json.dumps(self.plan))
        report = build_report(self.output_root, self.plan_path)
        self.assertNotIn("unexpected_task_output_directory", [row["code"] for row in report["audit_errors"]])

    def test_unregistered_dispatcher_named_directory_is_still_unexpected(self):
        (self.output_root / "dispatch-logs").mkdir()
        report = build_report(self.output_root, self.plan_path)
        self.assertIn("unexpected_task_output_directory", [row["code"] for row in report["audit_errors"]])

    def test_source_tree_record_names_are_not_benchmark_records(self):
        arm = next((self.output_root / "django__one" / "attempts").glob("*/*/*"))
        source = arm / "workspace" / "package"
        source.mkdir(parents=True)
        (source / "record.json").write_text("source fixture, not benchmark metadata")
        report = build_report(self.output_root, self.plan_path)
        self.assertNotIn("unreadable_nested_record", [row["code"] for row in report["audit_errors"]])
        self.assertEqual(report["recorded_expected_attempt_count"], 5)

    def test_preserves_ineligible_roster_and_missing_attempt_with_all_attempt_denominators(self):
        report = build_report(self.output_root, self.plan_path)
        self.assertFalse(report["complete"])
        self.assertEqual(report["eligibility"]["roster_task_count"], 3)
        self.assertEqual(report["eligibility"]["eligible_task_count"], 2)
        self.assertEqual(report["planned_attempt_count"], 6)
        self.assertEqual(report["recorded_expected_attempt_count"], 5)
        self.assertEqual(report["missing_expected_attempt_count"], 1)

        focus = report["by_arm"]["greedy-focus-global"]
        self.assertEqual(focus["planned_task_count"], 2)
        self.assertEqual(focus["solved_task_count"], 0)
        self.assertEqual(focus["usage_missing_attempt_count"], 1)
        self.assertEqual(focus["per_attempt_metrics"]["total_tokens"]["observed_count"], 1)
        self.assertEqual(focus["per_attempt_metrics"]["total_tokens"]["missing_count"], 1)
        self.assertIsNone(focus["tokens_per_solved_task"])
        missing = next(row for row in report["records"] if row["task_id"] == "sympy__two" and row["arm"] == "greedy-focus-global")
        self.assertEqual(missing["record_status"], "missing")
        self.assertTrue(any(error["code"] == "task_results_count_mismatch" for error in report["audit_errors"]))

    def test_pairwise_reports_one_arm_solves_and_both_solved_secondary(self):
        report = build_report(self.output_root, self.plan_path)
        summary = report["matched_task_comparisons"]["summary"]
        ordinary_vs_structure = summary["ordinary__vs__greedy-structure"]
        self.assertEqual(ordinary_vs_structure["planned_task_attempt_pair_count"], 2)
        self.assertEqual(ordinary_vs_structure["both_solved_count"], 1)
        secondary = ordinary_vs_structure["both_solved_conditional_secondary_total_token_change_percent_b_vs_a"]
        self.assertEqual(secondary["observed_count"], 1)
        self.assertIn("secondary", secondary["label"])

        ordinary_vs_focus = summary["ordinary__vs__greedy-focus-global"]
        self.assertEqual(ordinary_vs_focus["solved_by_arm_a_only_count"], 1)
        self.assertEqual(ordinary_vs_focus["missing_pair_record_count"], 1)
        cases = report["matched_task_comparisons"]["records"]
        t1 = next(row for row in cases if row["task_id"] == "django__one" and row["arm_a"] == "ordinary" and row["arm_b"] == "greedy-focus-global")
        self.assertTrue(t1["solved_by_arm_a_only"])

    def test_record_projection_mismatch_is_an_audit_error_and_makes_report_incomplete(self):
        task_root = self.output_root / "django__one"
        rows = [json.loads(line) for line in (task_root / "results.jsonl").read_text().splitlines()]
        rows[0]["usage"]["total_tokens"] += 1
        (task_root / "results.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        report = build_report(self.output_root, self.plan_path)
        self.assertFalse(report["complete"])
        self.assertGreater(report["record_store_projection_mismatch_count"], 0)
        self.assertTrue(any(error["code"] == "record_projection_mismatch" for error in report["audit_errors"]))

    def test_one_sided_record_store_is_preserved_but_marked_incomplete(self):
        record_path = next(path for path in (self.output_root / "django__one" / "attempts").rglob("record.json")
                           if path.parent.name.endswith("ordinary"))
        record_path.unlink()
        report = build_report(self.output_root, self.plan_path)
        self.assertFalse(report["complete"])
        ordinary = next(row for row in report["records"] if row["task_id"] == "django__one" and row["arm"] == "ordinary")
        self.assertEqual(ordinary["record_sources"], ["results.jsonl"])
        self.assertTrue(any(error["code"] == "missing_record_store_projection" for error in report["audit_errors"]))

    def test_timeout_and_missing_usage_are_counted_without_dropping_the_attempt(self):
        output_root = self.root / "usage-case"
        output_root.mkdir()
        plan_path = self.root / "usage-plan.json"
        plan_path.write_text(json.dumps({
            "schema": "contextfish.broad-native-phase-plan.v1",
            "phase": "phase-a",
            "attempts_per_task": 1,
            "tasks": [{"id": "django__usage", "repo": "django", "eligible": True, "arms": ARMS}],
        }))
        rows = [
            make_record("django__usage", "ordinary", solved=False, input_tokens=None, cached_tokens=None, output_tokens=None),
            make_record("django__usage", "greedy-structure", solved=False, input_tokens=100, cached_tokens=10, output_tokens=10, pack_tokens=50),
            make_record("django__usage", "greedy-focus-global", solved=False, input_tokens=50, cached_tokens=10, output_tokens=5, pack_tokens=40, timeout=True),
        ]
        write_task(output_root, "django__usage", rows)

        report = build_report(output_root, plan_path)
        self.assertTrue(report["complete"])
        ordinary = report["by_arm"]["ordinary"]
        self.assertEqual(ordinary["planned_attempt_count"], 1)
        self.assertEqual(ordinary["recorded_attempt_count"], 1)
        self.assertEqual(ordinary["usage_missing_attempt_count"], 1)
        self.assertEqual(ordinary["per_attempt_metrics"]["total_tokens"]["missing_count"], 1)
        focus = report["by_arm"]["greedy-focus-global"]
        self.assertEqual(focus["timeout_count"], 1)
        self.assertEqual(focus["independent_test_fail_count"], 1)

    def test_codex_log_is_reparsed_with_benchmark_parser_and_token_mismatch_is_reported(self):
        task_root = self.output_root / "django__one"
        record_dir = task_root / "attempts" / "django__one" / "attempt-001" / "01-ordinary"
        row = self.t1[0]
        usage_event = {"type": "turn.completed", "usage": {"input_tokens": 100, "cached_input_tokens": 20, "output_tokens": 10}}
        stdout = json.dumps(usage_event) + "\n"
        (record_dir / "runner.stdout.log").write_text(stdout)
        sys.path.insert(0, str(ROOT / "src"))
        from contextfish.runner import parse_codex_jsonl

        parsed = parse_codex_jsonl(stdout)
        row["agent"]["adapter"] = "codex"
        row["agent"]["raw_event_log"] = "runner.stdout.log"
        row["agent"]["usage"] = parsed
        row["usage"]["raw"] = parsed
        row["usage"]["input_tokens"] = 100
        row["usage"]["cached_input_tokens"] = 20
        row["usage"]["output_tokens"] = 10
        row["usage"]["total_tokens"] = 110
        nested = record_dir / "record.json"
        nested.write_text(json.dumps(row, indent=2))
        jsonl = [json.loads(line) for line in (task_root / "results.jsonl").read_text().splitlines()]
        jsonl[0] = row
        (task_root / "results.jsonl").write_text("".join(json.dumps(item) + "\n" for item in jsonl))
        (task_root / "summary.json").write_text(json.dumps(task_summary("django__one", self.t1, ARMS), indent=2))

        report = build_report(self.output_root, self.plan_path)
        ordinary = next(row for row in report["records"] if row["task_id"] == "django__one" and row["arm"] == "ordinary")
        self.assertEqual(ordinary["codex_log_audit"]["status"], "match")
        self.assertEqual(ordinary["raw_token_projection"]["status"], "match")

        row["usage"]["total_tokens"] = 999
        nested.write_text(json.dumps(row, indent=2))
        jsonl[0] = row
        (task_root / "results.jsonl").write_text("".join(json.dumps(item) + "\n" for item in jsonl))
        report = build_report(self.output_root, self.plan_path)
        self.assertGreater(report["raw_token_projection_mismatch_count"], 0)
        self.assertTrue(any(error["code"] == "raw_token_projection_mismatch" for error in report["audit_errors"]))

    def test_markdown_warns_single_attempts_are_descriptive(self):
        report = build_report(self.output_root, self.plan_path)
        markdown = render_markdown(report)
        self.assertIn("without confidence intervals or significance claims", markdown)
        self.assertIn("Both-solved-only token deltas are secondary", markdown)


if __name__ == "__main__":
    unittest.main()
