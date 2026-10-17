"""Checks against biased reporting of failed attempts and incomplete usage."""

import unittest

from bench.summarize_repeated import distribution, summarize


def row(arm, attempt, tokens, *, solved=True, task_id="task"):
    return {
        "task_id": task_id,
        "arm": arm,
        "attempt": attempt,
        "solved": solved,
        "total_tokens": tokens,
    }


class SummaryTests(unittest.TestCase):
    def test_failed_attempts_keep_tokens_and_missing_usage_stays_missing(self):
        stats = summarize([
            row("ordinary", 1, 100),
            row("beam", 1, 20, solved=False),
            row("beam", 2, None, solved=False),
        ])["beam"]
        self.assertEqual(stats["attempt_count"], 2)
        self.assertEqual(stats["solved_count"], 0)
        self.assertEqual(stats["metrics"]["total_tokens"]["median"], 20)
        self.assertEqual(stats["metrics"]["total_tokens"]["missing_count"], 1)
        self.assertFalse(stats["paired_records"][0]["both_solved"])
        self.assertEqual(stats["paired_records"][0]["total_token_change_percent"], -80)

    def test_pairs_are_matched_by_task_and_repeat(self):
        rows = [row("ordinary", 1, 100), row("ordinary", 1, 400, task_id="other"),
                row("rank", 1, 200, task_id="other"), row("rank", 1, 100)]
        stats = summarize(rows)["rank"]
        self.assertEqual(stats["paired_total_token_change_percent"]["values"], [-50, 0])

    def test_duplicate_identity_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            summarize([row("beam", 1, 100), row("beam", 1, 200)])

    def test_repeat_numbers_from_separate_batches_are_paired_within_batch(self):
        rows = [dict(row("ordinary", 1, 100), comparison_group="first"),
                dict(row("beam", 1, 200), comparison_group="first"),
                dict(row("ordinary", 1, 400), comparison_group="second"),
                dict(row("beam", 1, 200), comparison_group="second")]
        stats = summarize(rows)["beam"]
        self.assertEqual(stats["paired_total_token_change_percent"]["values"], [100, -50])

    def test_no_observations_is_not_zero(self):
        stats = distribution([None, None])
        self.assertIsNone(stats["median"])
        self.assertIsNone(stats["sum_observed"])
        self.assertEqual(stats["missing_count"], 2)


if __name__ == "__main__":
    unittest.main()
