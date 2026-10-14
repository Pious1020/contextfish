"""Tests evaluator summaries retain paired errors and evidence misses."""

from __future__ import annotations

import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.summarize_evaluators import summarize


def metric(matched, count, weighted, matched_ids=(), missed_ids=()):
    ids = list(matched_ids) + list(missed_ids)
    matched_set = set(matched_ids)
    return {
        "matched_requirements": matched,
        "requirement_count": count,
        "weighted_recall": weighted,
        "matched_ids": list(matched_ids),
        "missed_ids": list(missed_ids),
        "requirements": [
            {"id": ident, "weight": 1, "matched": ident in matched_set}
            for ident in ids
        ],
    }


def result(task_id, evaluator, *, status="ok", positive=None, pool=None, negative=None,
           tokens=None, evaluation=None, pack=None, retrieval=None, retriever=None,
           error=None, error_type=None):
    row = {
        "task_id": task_id,
        "evaluator": evaluator,
        "selector": "greedy",
        "status": status,
    }
    if status == "ok":
        row.update(
            positive_evidence=positive,
            candidate_pool_evidence_availability=pool,
            negative_evidence=negative,
            candidate_pool_negative_evidence_availability=(
                metric(2, 2, 1.0, ("n1", "n2")) if negative is not None else None
            ),
            tokens=tokens,
            evaluation_seconds=evaluation,
            pack_total_seconds=pack,
            retrieval_seconds=retrieval,
        )
    else:
        row.update(error=error, error_type=error_type)
    if retriever is not None:
        row["retriever"] = retriever
    return row


def comparison_report():
    pool_full = metric(2, 2, 1.0, ("r1", "r2"))
    return {
        "schema": "contextfish.evaluator-comparison.v1",
        "plan": {
            "split": "development",
            "evaluators": ["baseline", "bm25"],
            "selectors": ["greedy"],
            "tasks": [{"id": item} for item in ("t1", "t2", "t3")],
            "stockfish_task_ids": [],
        },
        "results": [
            result("t1", "baseline", positive=metric(1, 2, 0.5, ("r1",), ("r2",)),
                   pool=pool_full, negative=metric(1, 2, 0.5, ("n1",), ("n2",)),
                   tokens=100, evaluation=1.0, pack=2.0),
            result("t1", "bm25", status="error", error_type="RuntimeError", error="test error"),
            result("t2", "baseline", positive=metric(1, 1, 1.0, ("r3",)),
                   pool=metric(1, 1, 1.0, ("r3",)), negative=None,
                   tokens=120, evaluation=1.5, pack=2.5),
            result("t2", "bm25", positive=metric(0, 1, 0.0, (), ("r3",)),
                   pool=metric(1, 1, 1.0, ("r3",)), negative=None,
                   tokens=90, evaluation=2.0, pack=3.0),
            # Baseline is absent for t3; the treatment still supplies the frozen denominator.
            result("t3", "bm25", positive=metric(1, 2, 0.5, ("r4",), ("r5",)),
                   pool=pool_full, negative=None,
                   tokens=80, evaluation=3.0, pack=4.0),
        ],
    }


class SummarizeEvaluatorTests(unittest.TestCase):
    def test_aggregates_recall_raw_hits_ceiling_negative_capture_and_latency(self):
        report = summarize(comparison_report())
        self.assertEqual(report["label"], "exploratory-development")
        groups = {(item["retriever"], item["evaluator"], item["selector"]): item for item in report["groups"]}
        baseline = groups[("baseline", "baseline", "greedy")]
        bm25 = groups[("baseline", "bm25", "greedy")]

        self.assertAlmostEqual(baseline["weighted_macro_recall"]["value"], 0.5)
        self.assertEqual(baseline["raw_required_hits"], {
            "matched": 2,
            "required": 5,
            "recall": 0.4,
            "task_count_with_known_denominator": 3,
            "planned_task_count": 3,
        })
        self.assertEqual(bm25["weighted_macro_recall"]["value"], 1 / 6)
        self.assertEqual(bm25["raw_required_hits"]["matched"], 1)
        self.assertAlmostEqual(bm25["candidate_pool_availability_ceiling"]["weighted_macro_recall"], 1.0)
        self.assertEqual(bm25["negative_evidence_capture"]["task_count_with_negative_evidence"], 1)
        self.assertEqual(bm25["negative_evidence_capture"]["weighted_macro_recall"], 0.0)
        self.assertEqual(bm25["tokens"]["observed_count"], 2)
        self.assertEqual(bm25["tokens"]["missing_count"], 1)
        self.assertEqual(bm25["evaluation_seconds"]["mean"], 2.5)
        self.assertEqual(bm25["pack_total_seconds"]["mean"], 3.5)
        self.assertEqual(report["retrievers"], ["baseline"])

    def test_paired_deltas_keep_misses_errors_and_missing_baseline_rows(self):
        report = summarize(comparison_report())
        paired = next(item for item in report["paired_case_deltas_vs_baseline"]
                      if item["retriever"] == "baseline")
        self.assertEqual(paired["planned_pair_count"], 3)
        self.assertEqual(paired["both_records_present_count"], 2)
        self.assertEqual(paired["missing_baseline_count"], 1)
        cases = {item["task_id"]: item for item in paired["cases"]}

        t1 = cases["t1"]
        self.assertEqual(t1["baseline_positive_missed_ids"], ["r2"])
        self.assertEqual(t1["treatment_status"], "error")
        self.assertEqual(t1["treatment_error_type"], "RuntimeError")
        self.assertEqual(t1["treatment_error"], "test error")
        self.assertEqual(t1["treatment_inferred_unhit_positive_ids"], ["r1", "r2"])
        self.assertEqual(t1["weighted_recall_delta"], -0.5)
        self.assertIsNone(t1["tokens_delta"])

        t2 = cases["t2"]
        self.assertEqual(t2["treatment_positive_missed_ids"], ["r3"])
        self.assertEqual(t2["required_hits_delta"], -1)

        t3 = cases["t3"]
        self.assertEqual(t3["baseline_status"], "missing")
        self.assertEqual(t3["baseline_inferred_unhit_positive_ids"], ["r4", "r5"])
        self.assertEqual(t3["weighted_recall_delta"], 0.5)

    def test_duplicate_result_identity_is_rejected(self):
        report = comparison_report()
        report["results"].append(report["results"][0])
        with self.assertRaisesRegex(ValueError, "duplicate result"):
            summarize(report)

    def test_error_rows_without_metrics_still_count_as_misses(self):
        report = comparison_report()
        summary = summarize(report)
        bm25 = next(item for item in summary["groups"]
                    if item["retriever"] == "baseline" and item["evaluator"] == "bm25")
        self.assertEqual(bm25["error_count"], 1)
        error_case = next(item for item in bm25["cases"] if item["task_id"] == "t1")
        self.assertEqual(error_case["positive_required_hits"], 0)
        self.assertEqual(error_case["inferred_unhit_positive_ids"], ["r1", "r2"])

    def test_retriever_groups_keep_availability_and_paired_baselines_policy_local(self):
        row = {
            "schema": "contextfish.evaluator-comparison.v1",
            "plan": {
                "split": "development",
                "evaluators": ["baseline", "bm25"],
                "selectors": ["greedy"],
                "retrievers": ["baseline", "bm25-global"],
                "tasks": [{"id": "t1"}],
                "stockfish_task_ids": [],
            },
            "results": [
                # Legacy baseline-policy rows omit the retriever field.
                result("t1", "baseline", positive=metric(2, 2, 1.0, ("r1", "r2")),
                       pool=metric(2, 2, 1.0, ("r1", "r2")), retrieval=0.01),
                result("t1", "bm25", positive=metric(1, 2, 0.5, ("r1",), ("r2",)),
                       pool=metric(2, 2, 1.0, ("r1", "r2")), retrieval=0.01),
                result("t1", "baseline", retriever="bm25-global",
                       positive=metric(1, 2, 0.5, ("r1",), ("r2",)),
                       pool=metric(1, 2, 0.5, ("r1",), ("r2",)), retrieval=0.03),
                result("t1", "bm25", retriever="bm25-global",
                       positive=metric(0, 2, 0.0, (), ("r1", "r2")),
                       pool=metric(1, 2, 0.5, ("r1",), ("r2",)), retrieval=0.03),
            ],
        }
        summary = summarize(row)
        self.assertEqual(summary["retrievers"], ["baseline", "bm25-global"])
        groups = {(item["retriever"], item["evaluator"]): item for item in summary["groups"]}
        self.assertEqual(groups[("baseline", "baseline")]["candidate_pool_availability_ceiling"]["weighted_macro_recall"], 1.0)
        self.assertEqual(groups[("bm25-global", "baseline")]["candidate_pool_availability_ceiling"]["weighted_macro_recall"], 0.5)
        self.assertEqual(groups[("bm25-global", "bm25")]["retrieval_seconds"]["mean"], 0.03)
        paired = next(item for item in summary["paired_case_deltas_vs_baseline"]
                      if item["retriever"] == "bm25-global")
        self.assertEqual(paired["planned_pair_count"], 1)
        self.assertEqual(paired["cases"][0]["weighted_recall_delta"], -0.5)
        self.assertEqual(paired["cases"][0]["retrieval_seconds_delta"], 0.0)

    def test_duplicate_identity_is_retriever_scoped(self):
        report = comparison_report()
        global_row = dict(report["results"][0], retriever="bm25-global")
        report["plan"]["retrievers"] = ["baseline", "bm25-global"]
        report["results"].append(global_row)
        self.assertEqual(summarize(report)["result_record_count"], 6)


if __name__ == "__main__":
    unittest.main()
