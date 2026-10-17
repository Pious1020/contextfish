#!/usr/bin/env python3
"""Run the official Sphinx regression labels in an isolated grader checkout."""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
from pathlib import PurePosixPath
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from typing import Optional


# Synthetic harness commits preserve these exact frozen source trees.
BASES = {
    "sphinx-doc__sphinx-10325": ("7bdc11e87c7d86dcc2a087eccb7a7c129a473415", "e34be74cbb717a7e06ee6dee6e78d0eaa2e0cd07"),
    "sphinx-doc__sphinx-10451": ("195e911f1dab04b8ddeacbe04b7d214aaf81bb0b", "1aabd772f459b7ac819283780e1dad53b46fb023"),
    "sphinx-doc__sphinx-11445": ("71db08c05197545944949d5aa76cd340e7143627", "1afe5fca816fdea85a33f47d86089a54456174f5"),
    "sphinx-doc__sphinx-7686": ("752d3285d250bbaf673cff25e83f03f247502021", "fbb6251bd0af33c7bd224c796b57ea40a9b7de5f"),
    "sphinx-doc__sphinx-7738": ("c087d717f6ed183dd422359bf91210dc59689d63", "090f6e4ffad4d5eb2036d3be1a38996d58176227"),
    "sphinx-doc__sphinx-7975": ("4ec6cbe341fd84468c448e20082c778043bbea4b", "180c750b16cd568461d1d2b4a64eb71128a34310"),
    "sphinx-doc__sphinx-8273": ("88b81a06eb635a1596617f8971fa97a84c069e93", "6278d4c6f19396b4405b90faa5b1244844ee84bf"),
    "sphinx-doc__sphinx-8282": ("2c2335bbb8af99fa132e1573bbf45dc91584d5a2", "e6f5e1ead6126fbeed399c4eb3d5a41580412cbf"),
    "sphinx-doc__sphinx-8435": ("5d8d6275a54f2c5fb72b82383b5712c22d337634", "9e3d5e25efcef13b80d964f6e9aac2453dbaf79a"),
    "sphinx-doc__sphinx-8474": ("3ea1ec84cc610f7a9f4f6b354e264565254923ff", "3532e3bb4c25e44e2741eb63b5b634207583c743"),
}


def _run(command: list[str], *, cwd: Path, input_text: Optional[str] = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        cwd=cwd,
        input=input_text,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )


def _git(repo: Path, *args: str) -> str:
    result = _run(["git", *args], cwd=repo)
    if result.returncode:
        raise RuntimeError(result.stdout.strip() or f"git {' '.join(args)} failed")
    return result.stdout.strip()


def _as_list(value: object, field: str) -> list[str]:
    if isinstance(value, str):
        value = ast.literal_eval(value)
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"{field} must be a list of pytest node IDs")
    if not value:
        raise ValueError(f"{field} is empty")
    return value


def _counts(report: Path) -> dict[str, int]:
    root = ET.parse(report).getroot()
    if "tests" in root.attrib:
        suites = [root]
    elif root.tag == "testsuites":
        suites = list(root)
    else:
        suites = [node for node in root.iter("testsuite")]
    names = ("tests", "failures", "errors", "skipped")
    return {name: sum(int(suite.attrib.get(name, "0")) for suite in suites) for name in names}


def _pytest(repo: Path, nodes: list[str], label: str) -> tuple[int, Optional[dict[str, int]]]:
    with tempfile.TemporaryDirectory(prefix=f"contextfish-{label}-") as temp_dir:
        report = Path(temp_dir) / "junit.xml"
        command = [sys.executable, "-m", "pytest", "-q", f"--junitxml={report}", *nodes]
        result = _run(command, cwd=repo)
        print(f"[{label}] pytest_exit={result.returncode}")
        if result.stdout:
            print(result.stdout, end="" if result.stdout.endswith("\n") else "\n")
        if not report.exists():
            print(f"[{label}] missing JUnit report; selected labels did not complete")
            return result.returncode or 1, None
        counts = _counts(report)
        print(f"[{label}] junit={json.dumps(counts, sort_keys=True)}")
        if counts["skipped"]:
            print(f"[{label}] skipped or xfailed labels are not accepted")
            return 1, counts
        if counts["tests"] == 0:
            print(f"[{label}] no tests ran")
            return 1, counts
        expected_count = len(set(nodes))
        if counts["tests"] != expected_count:
            print(
                f"[{label}] selected-node completeness mismatch: "
                f"expected {expected_count} tests from unique labels, ran {counts['tests']}"
            )
            return 1, counts
        return result.returncode, counts


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("task_id")
    parser.add_argument(
        "--grader-context",
        action="store_true",
        help="required marker supplied only by the external grader invocation",
    )
    args = parser.parse_args()
    if not args.grader_context:
        parser.error("this runner is grader-only; pass --grader-context from the external grader")
    if sys.version_info[:2] != (3, 9):
        parser.error(f"the frozen native grader requires Python 3.9; got {sys.version.split()[0]}")

    repo = Path.cwd().resolve()
    if not (repo / "sphinx" / "__init__.py").is_file() or not (repo / "tests").is_dir():
        parser.error("run from the root of a fresh Sphinx grader checkout")

    bench_dir = Path(__file__).resolve().parents[2]
    export_path = bench_dir / "broad_eval" / "dataset" / "heldout-sphinx.json"
    export = json.loads(export_path.read_text())
    rows = [row for row in export["tasks"] if row.get("instance_id") == args.task_id]
    if len(rows) != 1:
        parser.error(f"expected one grader metadata row for {args.task_id}")
    row = rows[0]
    if row.get("repo") != "sphinx-doc/sphinx":
        parser.error("task metadata is not for the Sphinx repository")
    expected = BASES.get(args.task_id)
    if expected is None or row.get("base_commit") != expected[0]:
        parser.error("task metadata does not match the frozen Sphinx base roster")
    tree = _git(repo, "rev-parse", "HEAD^{tree}")
    if tree != expected[1]:
        parser.error(f"grader checkout tree {tree} does not match frozen base tree {expected[1]}")

    patch = row.get("test_patch")
    if not isinstance(patch, str) or not patch:
        parser.error("official test patch is missing")
    changed_paths = [
        line[6:].strip()
        for line in patch.splitlines()
        if line.startswith("+++ b/") and line[6:].strip() != "/dev/null"
    ]
    if not changed_paths or any(
        not path.startswith("tests/")
        or PurePosixPath(path).is_absolute()
        or ".." in PurePosixPath(path).parts
        for path in changed_paths
    ):
        parser.error("official grader patch must touch test paths only")
    preexisting_tests = _git(repo, "status", "--porcelain", "--untracked-files=all", "--", "tests/")
    if preexisting_tests:
        parser.error("grader checkout has preexisting test changes; restore protected test paths first")
    check = _run(["git", "apply", "--check", "-"], cwd=repo, input_text=patch)
    if check.returncode:
        print(check.stdout)
        parser.error("official test patch does not apply cleanly to the grader checkout")
    apply = _run(["git", "apply", "-"], cwd=repo, input_text=patch)
    if apply.returncode:
        print(apply.stdout)
        parser.error("failed to apply official test patch to the grader checkout")

    fail_to_pass = _as_list(row.get("FAIL_TO_PASS"), "FAIL_TO_PASS")
    pass_to_pass = _as_list(row.get("PASS_TO_PASS"), "PASS_TO_PASS")
    failures, failure_counts = _pytest(repo, fail_to_pass, "FAIL_TO_PASS")
    passes, pass_counts = _pytest(repo, pass_to_pass, "PASS_TO_PASS")
    if failures or passes:
        return 1
    if failure_counts is None or pass_counts is None:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
