#!/usr/bin/env python3
"""Run frozen SymPy F2P/P2P checks in the independent grader checkout.

This is a local native adaptation of the selected official test metadata. It
does not implement or claim the official SWE-bench harness. The official test
patch is applied here, after Contextfish has created and cleaned the separate
grader checkout; it is never used in an agent workspace.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any


METADATA_ROOT = Path("/tmp/contextfish-broad-sympy-grader-only")
LOG_ROOT = Path("/tmp/contextfish-broad-sympy-grade-runs")
PYTHON = Path("/tmp/contextfish-broad-sympy-py39/bin/python")
RUN_SYMPY = Path(__file__).with_name("run_sympy_tests.py").resolve()
SUMMARY = re.compile(r"tests finished:(.*?)\bin\s+([0-9.]+)\s+seconds", re.S)
COUNT = re.compile(r"(\d+)\s+(passed|failed|skipped|expected to fail but passed|expected to fail|exceptions)")
TEST_DEF = re.compile(r"^\s*def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", re.M)


class InfrastructureError(RuntimeError):
    pass


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if check and result.returncode != 0:
        raise InfrastructureError(result.stderr.strip() or f"git {args[0]} failed")
    return result


def parse_summary(output: str) -> dict[str, int] | None:
    matches = list(SUMMARY.finditer(output))
    if not matches:
        return None
    text = matches[-1].group(1)
    counts = {
        "passed": 0,
        "failed": 0,
        "skipped": 0,
        "expected_to_fail": 0,
        "unexpectedly_passed": 0,
        "exceptions": 0,
    }
    key_map = {
        "passed": "passed",
        "failed": "failed",
        "skipped": "skipped",
        "expected to fail": "expected_to_fail",
        "expected to fail but passed": "unexpectedly_passed",
        "exceptions": "exceptions",
    }
    for match in COUNT.finditer(text):
        counts[key_map[match.group(2)]] += int(match.group(1))
    return counts


def _load(task_id: str) -> tuple[dict[str, Any], Path, Path]:
    if not re.fullmatch(r"sympy__sympy-[0-9]+", task_id):
        raise InfrastructureError("invalid SymPy task identifier")
    task_root = METADATA_ROOT / task_id
    metadata_path = task_root / "grader-metadata.json"
    patch_path = task_root / "test.patch"
    if not metadata_path.is_file() or not patch_path.is_file():
        raise InfrastructureError(f"frozen grader-only inputs are missing for {task_id}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("schema") != "contextfish.sympy-native-grader-metadata.v1":
        raise InfrastructureError("unexpected grader metadata schema")
    if metadata.get("instance_id") != task_id:
        raise InfrastructureError("grader metadata task ID mismatch")
    if sha256(patch_path) != metadata.get("test_patch_sha256"):
        raise InfrastructureError("test patch hash mismatch")
    return metadata, task_root, patch_path


def _apply_or_verify_test_patch(repo: Path, metadata: dict[str, Any], patch: Path) -> str:
    tree = git(repo, "rev-parse", "HEAD^{tree}").stdout.strip()
    if tree != metadata.get("base_tree"):
        raise InfrastructureError(
            f"grader HEAD tree mismatch: expected {metadata.get('base_tree')}, saw {tree}"
        )
    protected = set(metadata.get("protected_paths", []))
    if not protected:
        raise InfrastructureError("grader metadata has no protected official test paths")
    already = git(repo, "apply", "--reverse", "--check", str(patch), check=False)
    if already.returncode == 0:
        status = "verified_preapplied"
    else:
        check = git(repo, "apply", "--check", "--whitespace=nowarn", str(patch), check=False)
        if check.returncode != 0:
            raise InfrastructureError(f"official test patch cannot be applied: {check.stderr.strip()}")
        applied = git(repo, "apply", "--whitespace=nowarn", str(patch), check=False)
        if applied.returncode != 0:
            raise InfrastructureError(f"official test patch application failed: {applied.stderr.strip()}")
        status = "applied_to_grader_checkout"
    reverse = git(repo, "apply", "--reverse", "--check", str(patch), check=False)
    if reverse.returncode != 0:
        raise InfrastructureError("official test patch verification failed after injection")
    changed = set(git(repo, "diff", "--name-only", "HEAD").stdout.splitlines())
    if not protected.issubset(changed):
        missing = sorted(protected - changed)
        raise InfrastructureError(f"official test patch paths are absent from grader checkout: {missing}")
    for rel in protected:
        if not (repo / rel).is_file():
            raise InfrastructureError(f"protected official test file is missing: {rel}")
    return status


def _verify_selectors(repo: Path, metadata: dict[str, Any], category: str) -> None:
    selectors = metadata.get(category)
    paths = metadata.get("test_paths_by_category", {}).get(category)
    selector_paths = metadata.get("selector_paths", {}).get(category)
    if not isinstance(selectors, list) or not selectors:
        raise InfrastructureError(f"{category} has no frozen test identifiers")
    if not isinstance(paths, list) or not paths:
        raise InfrastructureError(f"{category} has no frozen source test paths")
    if not isinstance(selector_paths, dict):
        raise InfrastructureError(f"{category} selector-to-path mapping is missing")
    for name in selectors:
        selected_paths = selector_paths.get(name)
        if not isinstance(selected_paths, list) or not selected_paths:
            raise InfrastructureError(f"{category} test has no frozen source path: {name}")
        found = False
        for rel in selected_paths:
            path = repo / rel
            if not path.is_file():
                continue
            try:
                definitions = TEST_DEF.findall(path.read_text(encoding="utf-8"))
            except (OSError, UnicodeError):
                continue
            if name in definitions:
                found = True
                break
        if not found:
            raise InfrastructureError(f"{category} test definition is absent: {name}")


def _run_category(
    repo: Path,
    metadata: dict[str, Any],
    category: str,
    log_dir: Path,
    timeout: int,
) -> dict[str, Any]:
    selectors = metadata[category]
    paths = metadata["test_paths_by_category"][category]
    _verify_selectors(repo, metadata, category)
    command = [
        str(PYTHON),
        str(RUN_SYMPY),
        "--timeout",
        "120",
        "--paths",
        *paths,
        "--selectors",
        *selectors,
    ]
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{category.lower()}.log"
    try:
        result = subprocess.run(
            command,
            cwd=repo,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
        output = result.stdout
        exit_code = result.returncode
    except subprocess.TimeoutExpired as exc:
        output = exc.stdout or ""
        if isinstance(output, bytes):
            output = output.decode("utf-8", "replace")
        output += f"\nTIMEOUT after {timeout} seconds\n"
        exit_code = None
    log_path.write_text(output, encoding="utf-8")
    summary = parse_summary(output)
    expected = len(set(selectors))
    observed = None
    passed = False
    if summary is not None:
        observed = sum(summary.values())
        passed = (
            exit_code == 0
            and summary["failed"] == 0
            and summary["skipped"] == 0
            and summary["exceptions"] == 0
            and summary["unexpectedly_passed"] == 0
            and observed >= expected
        )
    return {
        "status": "passed" if passed else "failed_or_incomplete",
        "exit_code": exit_code,
        "expected_unique_selectors": expected,
        "observed_test_outcomes": observed,
        "extra_outcomes_over_selectors": (observed - expected) if observed is not None else None,
        "summary": summary,
        "path_count": len(paths),
        "log": str(log_path),
    }


def grade(task_id: str, repo: Path, *, expect_baseline: bool = False, timeout: int = 240) -> tuple[dict[str, Any], int]:
    if not PYTHON.is_file():
        raise InfrastructureError(f"pinned Python 3.9 executable is missing: {PYTHON}")
    if Path(sys.executable).resolve() != PYTHON.resolve():
        raise InfrastructureError(f"runner Python differs from pinned executable: {sys.executable}")
    repo = repo.resolve()
    top = Path(git(repo, "rev-parse", "--show-toplevel").stdout.strip()).resolve()
    if top != repo:
        raise InfrastructureError(f"grader working directory must be the repository root: {top}")
    metadata, _, patch = _load(task_id)
    patch_status = _apply_or_verify_test_patch(repo, metadata, patch)
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    log_dir = Path(tempfile.mkdtemp(prefix=f"{task_id}-", dir=LOG_ROOT))
    stages = {
        category: _run_category(repo, metadata, category, log_dir, timeout)
        for category in ("FAIL_TO_PASS", "PASS_TO_PASS")
    }
    f2p_summary = stages["FAIL_TO_PASS"]["summary"]
    p2p_summary = stages["PASS_TO_PASS"]["summary"]
    infrastructure_error = any(stage["summary"] is None for stage in stages.values())
    if infrastructure_error:
        status = "infrastructure_error"
        return_code = 2
    elif expect_baseline:
        f2p_count = len(set(metadata["FAIL_TO_PASS"]))
        baseline_fails = (
            stages["FAIL_TO_PASS"]["exit_code"] != 0
            and f2p_summary["failed"] + f2p_summary["exceptions"] >= f2p_count
            and f2p_summary["skipped"] == 0
        )
        baseline_p2p_ok = stages["PASS_TO_PASS"]["status"] == "passed"
        if baseline_fails and baseline_p2p_ok:
            status = "expected_baseline_behavior"
            return_code = 0
        else:
            status = "baseline_qualification_failed"
            return_code = 1
    elif all(stage["status"] == "passed" for stage in stages.values()):
        status = "passed"
        return_code = 0
    else:
        status = "failing_tests_or_incomplete_selection"
        return_code = 1
    return {
        "schema": "contextfish.sympy-native-grade-result.v1",
        "instance_id": task_id,
        "status": status,
        "native_adaptation": True,
        "official_swebench_harness": False,
        "grader_test_patch": patch_status,
        "grader_test_patch_sha256": metadata["test_patch_sha256"],
        "base_tree": metadata["base_tree"],
        "expected_baseline": expect_baseline,
        "stages": stages,
        "log_directory": str(log_dir),
    }, return_code


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--expect-baseline", action="store_true")
    parser.add_argument("--timeout", type=int, default=240)
    args = parser.parse_args()
    try:
        result, status = grade(args.task, Path.cwd(), expect_baseline=args.expect_baseline, timeout=args.timeout)
    except Exception as exc:
        result = {
            "schema": "contextfish.sympy-native-grade-result.v1",
            "instance_id": args.task,
            "status": "infrastructure_error",
            "native_adaptation": True,
            "official_swebench_harness": False,
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
        status = 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
