from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import tempfile
import unittest

from audit_operational_timing import (
    WorkerInterval,
    campaign_worker_check,
    classify_launch_before_deadline,
    compaction_audit,
    cross_dispatch_overlap_audit,
    max_overlap,
    nominal_over_limit_windows,
    phase_c_order_audit,
)


UTC = timezone.utc


def at(seconds: float) -> datetime:
    return datetime(2026, 10, 14, tzinfo=UTC) + timedelta(seconds=seconds)


class OperationalTimingTests(unittest.TestCase):
    def test_half_open_adjacent_processes_do_not_overlap(self):
        peak, peak_at = max_overlap([(at(0), at(2)), (at(2), at(3))])
        self.assertEqual(peak, 1)
        self.assertEqual(peak_at, at(0))

    def test_true_overlap_is_counted(self):
        peak, peak_at = max_overlap([(at(0), at(3)), (at(1), at(2)), (at(2), at(4))])
        self.assertEqual(peak, 2)
        self.assertEqual(peak_at, at(1))

    def test_combined_worker_check_compares_nominal_peak_to_four(self):
        four = [WorkerInterval("A", str(i), "log", at(10), 10.0, 3) for i in range(4)]
        five = four + [WorkerInterval("B", "fifth", "log", at(10), 10.0, 2)]
        self.assertTrue(campaign_worker_check(four, [0.1], worker_limit=4)["nominal_peak_within_limit"])
        five_check = campaign_worker_check(five, [0.1], worker_limit=4)
        self.assertFalse(five_check["nominal_peak_within_limit"])
        self.assertEqual(five_check["evidence_classification"],
                         "over_limit_required_under_all_tested_lag_caps")

    def test_handoff_overlap_is_unresolved_with_lag_bounds(self):
        intervals = [WorkerInterval("A", f"base-{i}", "log", at(5), 5.0, 1) for i in range(4)]
        intervals += [WorkerInterval("A", f"mid-{i}", "log", at(30), 20.0, 1) for i in range(3)]
        intervals += [
            WorkerInterval("A", "old-worker", "log", at(20), 10.0, 1),
            WorkerInterval("A", "new-worker", "log", at(30), 10.01, 1),
        ]
        result = campaign_worker_check(intervals, [0.1], worker_limit=4)
        self.assertEqual(result["nominal_peak_using_observation_as_end"], 5)
        self.assertEqual(result["conservative_lower_peak_across_tested_lag_caps"], 4)
        self.assertEqual(result["evidence_classification"],
                         "nominal_peak_exceeds_limit_but_actual_peak_is_unresolved_by_timer_bounds")

    def test_long_cross_dispatch_overlap_survives_conditional_lag_bound(self):
        left = WorkerInterval("A", "left", "a.dispatch.jsonl", at(20), 10.0, 1)
        right = WorkerInterval("B", "right", "b.dispatch.jsonl", at(19), 10.0, 1)
        same_log = WorkerInterval("A", "same-log", "a.dispatch.jsonl", at(4), 1.0, 1)
        result = cross_dispatch_overlap_audit([left, right, same_log], lag_cap_seconds=5.0)
        self.assertEqual(len(result["pairs_by_dispatch_log"]), 1)
        pair = result["pairs_by_dispatch_log"][0]
        self.assertEqual(pair["nominal_positive_pair_count"], 1)
        self.assertEqual(pair["definite_positive_pair_count"], 1)
        self.assertGreater(pair["longest_definite_overlap_seconds"], 3.9)

    def test_nominal_over_limit_windows_preserve_handoff_duration(self):
        workers = [WorkerInterval("A", str(i), "log", at(10), 10.0, 1) for i in range(4)]
        workers.append(WorkerInterval("B", "handoff", "other.log", at(20), 10.001, 1))
        windows = nominal_over_limit_windows(workers, worker_limit=4)
        self.assertEqual(len(windows), 1)
        self.assertAlmostEqual(windows[0]["duration_seconds"], 0.001)
        self.assertEqual(windows[0]["nominal_active_worker_count"], 5)

    def test_bounds_include_elapsed_rounding_and_observation_lag(self):
        worker = WorkerInterval("A", "task", "log", at(20), 10.0, 3)
        bounds = worker.bounds(2.0)
        self.assertEqual(bounds["possible_start"], at(7.9995))
        self.assertEqual(bounds["latest_start"], at(10.0005))
        self.assertEqual(bounds["earliest_end"], at(18))
        self.assertEqual(bounds["possible_end"], at(20))

    def test_deadline_check_distinguishes_proven_before_from_conditional_late(self):
        deadline = at(100)
        early = WorkerInterval("A", "early", "log", at(110), 20.0, 3)
        late = WorkerInterval("B", "late", "log", at(150), 20.0, 2)
        self.assertEqual(classify_launch_before_deadline(early, deadline, 5),
                         "before_deadline_from_recorded_elapsed")
        self.assertEqual(classify_launch_before_deadline(late, deadline, 5),
                         "after_deadline_if_lag_cap_holds")

    def test_phase_c_order_is_checked_against_prior_observed_finishes(self):
        previous = [WorkerInterval("A", "a", "a.log", at(20), 10.0, 3)]
        later = [WorkerInterval("C", "c", "c.log", at(60), 10.0, 3)]
        result = phase_c_order_audit(previous, later, 1.0)
        self.assertEqual(result["status"], "proven_after_all_phase_a_b_observed_finishes_under_lag_cap")
        overlapping = [WorkerInterval("C", "c", "c.log", at(25), 10.0, 3)]
        result = phase_c_order_audit(previous, overlapping, 1.0)
        self.assertNotEqual(result["status"], "proven_after_all_phase_a_b_observed_finishes_under_lag_cap")

    def test_compaction_overlap_is_reported_separately_from_workers(self):
        worker = WorkerInterval("A", "task", "log", at(20), 3.0, 3)
        event = {
            "started_at_utc": at(5).isoformat(),
            "archive_finished_at_utc": at(15).isoformat(),
            "finished_at_utc": at(18).isoformat(),
            "arm": "phase-a/task/ordinary",
            "archive_status": "archived_and_verified",
            "prune_status": "pruned_after_archive_verification",
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "compaction.json"
            path.write_text(json.dumps({"operations": [event]}), encoding="utf-8")
            result = compaction_audit(path, [worker])
        self.assertFalse(result["operations_are_worker_counted"])
        self.assertEqual(result["operations_overlapping_nominal_task_worker_intervals"], 1)
        self.assertEqual(result["archive_intervals_overlapping_nominal_task_workers"], 0)
        self.assertEqual(result["prune_intervals_overlapping_nominal_task_workers"], 1)


if __name__ == "__main__":
    unittest.main()
