"""Create the small, deterministic Git fixture used for plumbing smoke runs."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any


def _run_git(repo: Path, *args: str) -> str:
    completed = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if completed.returncode:
        raise RuntimeError(completed.stderr.strip() or f"git {' '.join(args)} failed")
    return completed.stdout.strip()


def create_fixture(workspace: str | Path) -> dict[str, Any]:
    root = Path(workspace).expanduser().resolve()
    if root.exists() and any(root.iterdir()):
        raise ValueError(f"synthetic workspace must be empty: {root}")
    root.mkdir(parents=True, exist_ok=True)
    repo = root / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "src" / "calc.py").write_text(
        "def divide(numerator, denominator):\n"
        "    if denominator == 0:\n"
        "        return 0  # synthetic bug: mask zero division\n"
        "    return numerator / denominator\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_calc.py").write_text(
        "import unittest\n\n"
        "from src.calc import divide\n\n\n"
        "class DivideTests(unittest.TestCase):\n"
        "    def test_regular_division(self):\n"
        "        self.assertEqual(divide(8, 2), 4)\n\n"
        "    def test_zero_denominator_raises(self):\n"
        "        with self.assertRaises(ValueError):\n"
        "            divide(1, 0)\n\n\n"
        "if __name__ == '__main__':\n"
        "    unittest.main()\n",
        encoding="utf-8",
    )
    (repo / "src" / "__init__.py").write_text("", encoding="utf-8")
    _run_git(repo, "init", "--quiet")
    _run_git(repo, "add", "--all", "--force")
    env = os.environ.copy()
    fixed_date = "2020-01-01T00:00:00+00:00"
    env.update(
        {
            "GIT_AUTHOR_NAME": "Contextfish Synthetic Fixture",
            "GIT_AUTHOR_EMAIL": "fixture@example.invalid",
            "GIT_COMMITTER_NAME": "Contextfish Synthetic Fixture",
            "GIT_COMMITTER_EMAIL": "fixture@example.invalid",
            "GIT_AUTHOR_DATE": fixed_date,
            "GIT_COMMITTER_DATE": fixed_date,
        }
    )
    commit = subprocess.run(
        ["git", "-C", str(repo), "-c", "core.hooksPath=/dev/null", "-c", "commit.gpgSign=false", "commit", "--quiet", "--no-gpg-sign", "-m", "Synthetic buggy base"],
        env=env,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if commit.returncode:
        raise RuntimeError(commit.stderr.strip())
    return {"repo": repo, "base_commit": _run_git(repo, "rev-parse", "HEAD")}

