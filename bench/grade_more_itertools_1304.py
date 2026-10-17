"""Native independent development-smoke grader, kept outside agent checkouts.

Checks the public issue's boundary behavior plus all original repository tests.
This is not SWE-bench's official container harness.
"""
import subprocess
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path.cwd()))
from more_itertools import ichunked  # noqa: E402


class BoundaryTests(unittest.TestCase):
    def test_zero_emits_nothing(self):
        for rows in ([], [1], [1, 2, 3], iter([1, 2, 3])):
            self.assertEqual([list(chunk) for chunk in ichunked(rows, 0)], [])

    def test_zero_does_not_consume_source(self):
        rows = iter([1, 2, 3])
        self.assertEqual(list(ichunked(rows, 0)), [])
        self.assertEqual(list(rows), [1, 2, 3])

    def test_negative_reports_size_error(self):
        for rows in ([], [1, 2], iter([1, 2])):
            with self.assertRaisesRegex(ValueError, "n must be at least 0"):
                list(ichunked(rows, -1))

    def test_regular_chunks_still_work(self):
        self.assertEqual([list(chunk) for chunk in ichunked(range(5), 2)], [[0, 1], [2, 3], [4]])


if __name__ == "__main__":
    boundary = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(BoundaryTests))
    regressions = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests"], check=False)
    raise SystemExit(0 if boundary.wasSuccessful() and regressions.returncode == 0 else 1)
