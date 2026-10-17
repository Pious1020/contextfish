#!/usr/bin/env python3
"""Build the native SymPy broad-evaluation fragment from frozen issue/grader inputs."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
FRAGMENT = ROOT / "bench/broad_eval/sympy/manifest.fragment.json"
ROSTER = ROOT / "bench/manifests/pilot.issue-only.json"
GRADER_EXPORT = ROOT / "bench/broad_eval/dataset/heldout-sympy.json"
GRADER_ROOT = Path("/tmp/contextfish-broad-sympy-grader-only")
BASELINE = Path("/tmp/contextfish-broad-sympy-baseline/baseline-preflight.json")
SOURCE_CACHE = Path("/tmp/contextfish-broad-sources/sympy.git")
PYTHON = Path("/tmp/contextfish-broad-sympy-py39/bin/python")
PYTHONPATH = "/private/tmp/contextfish-broad-sympy-py39/lib/python3.9/site-packages"
PATH_VALUE = ":".join([
    "/tmp/contextfish-broad-sympy-py39/bin",
    "/Users/piousvir/.local/bin",
    "/opt/homebrew/bin",
    "/usr/local/bin",
    "/usr/bin",
    "/bin",
    "/usr/sbin",
    "/sbin",
])
UPSTREAM = "https://github.com/sympy/sympy.git"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def git_tree(commit: str) -> str:
    return subprocess.check_output(
        ["git", "--git-dir", str(SOURCE_CACHE), "rev-parse", f"{commit}^{{tree}}"],
        text=True,
    ).strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="*", help="IDs to include; defaults to all baseline-ready SymPy tasks")
    args = ap.parse_args()

    roster = json.loads(ROSTER.read_text(encoding="utf-8"))
    export_bytes = GRADER_EXPORT.read_bytes()
    export = json.loads(export_bytes)
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    roster_by_id = {row["id"]: row for row in roster["tasks"]}
    grader_by_id = {row["instance_id"]: row for row in export["tasks"]}
    baseline_by_id = {row["instance_id"]: row for row in baseline["tasks"]}
    sympy_ids = [row["id"] for row in roster["tasks"] if row["id"].startswith("sympy__sympy-")]
    selected = args.ids or sympy_ids
    if len(set(selected)) != len(selected) or any(task_id not in sympy_ids for task_id in selected):
        raise SystemExit("requested IDs must be unique SymPy IDs from the issue-only roster")

    runtime_files = [
        ROOT / "bench/broad_eval/sympy/grade_task.py",
        ROOT / "bench/broad_eval/sympy/run_sympy_tests.py",
    ]
    fragment_tasks = []
    for task_id in selected:
        row = roster_by_id[task_id]
        grader = grader_by_id[task_id]
        report = baseline_by_id[task_id]
        task_dir = GRADER_ROOT / task_id
        metadata_path = task_dir / "grader-metadata.json"
        patch_path = task_dir / "test.patch"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if report["status"] != "ready" or report["baseline_grade_status"] != "expected_baseline_behavior":
            raise SystemExit(f"task is not baseline-ready: {task_id}")
        if report["base_commit"] != grader["base_commit"] or metadata["base_commit"] != grader["base_commit"]:
            raise SystemExit(f"base commit mismatch: {task_id}")
        tree = git_tree(grader["base_commit"])
        if tree != report["base_tree"] or tree != metadata["base_tree"]:
            raise SystemExit(f"base tree mismatch: {task_id}")
        patch_sha = sha256(patch_path)
        if patch_sha != metadata["test_patch_sha256"]:
            raise SystemExit(f"official grader test patch digest mismatch: {task_id}")
        f2p = report["f2p"]["summary"]
        p2p = report["p2p"]["summary"]
        if p2p["failed"] or p2p["exceptions"] or p2p["skipped"] or p2p["unexpectedly_passed"]:
            raise SystemExit(f"P2P is not clean: {task_id}")
        regression_kind = "source_exception" if f2p["exceptions"] else "assertion_failure"
        if f2p["failed"] + f2p["exceptions"] < report["f2p"]["expected_unique_selectors"] or f2p["skipped"]:
            raise SystemExit(f"F2P baseline behavior is not a clean regression: {task_id}")
        file_hashes = {str(p.relative_to(ROOT)): sha256(p) for p in runtime_files}
        entry = {
            "id": task_id,
            "repo": str(SOURCE_CACHE),
            "base_commit": grader["base_commit"],
            "base_tree": tree,
            "source_locator": UPSTREAM,
            "environment_setup_commit": grader["environment_setup_commit"],
            "task": row["task"],
            "test_command": [
                str(PYTHON),
                "{bench_dir}/broad_eval/sympy/grade_task.py",
                "--task",
                task_id,
                "--timeout",
                "300",
            ],
            "test_timeout_seconds": 600,
            "eligibility": {
                "status": "ready",
                "native_python": "3.9.6",
                "baseline_regression": regression_kind,
                "upstream_sanity": "passed",
                "skipped_tests": 0,
                "f2p_named_selectors": report["f2p"]["expected_unique_selectors"],
                "p2p_named_selectors": report["p2p"]["expected_unique_selectors"],
                "f2p_baseline_failures": f2p["failed"],
                "f2p_baseline_source_exceptions": f2p["exceptions"],
                "p2p_baseline_passes": p2p["passed"],
                "p2p_expected_to_fail": p2p["expected_to_fail"],
            },
            "environment": {
                "PATH": PATH_VALUE,
                "PYTHONPATH": PYTHONPATH,
            },
            "protected_test_paths": metadata["protected_paths"],
            "diagnostics": (
                f"Use absolute Python executable {PYTHON} for all task arms; "
                "the task wrapper runs official SymPy selectors in a grader-only checkout."
            ),
            "grader_test_patch_sha256": patch_sha,
            "grader_metadata_sha256": sha256(metadata_path),
            "baseline_wrapper_result_sha256": report["wrapper_result_sha256"],
            "baseline_wrapper_result_path": report["wrapper_result_path"],
            "runtime_file_sha256": file_hashes,
        }
        fragment_tasks.append(entry)

    fragment = {
        "schema": "contextfish.bench.v1",
        "provenance": {
            "candidate_manifest": "bench/manifests/pilot.issue-only.json",
            "candidate_manifest_sha256": sha256(ROSTER),
            "grader_metadata": "bench/broad_eval/dataset/heldout-sympy.json (grader-only selective export)",
            "grader_metadata_sha256": sha256(GRADER_EXPORT),
            "source": UPSTREAM,
            "source_snapshot": "exact frozen base tree; no future implementation history",
            "native_adaptation": "upstream SymPy test runner with exact function-name matching; not the official SWE-bench harness",
            "gold_implementation_patch_column_read": False,
            "baseline_preflight_report_sha256": sha256(BASELINE),
            "runtime_files_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in runtime_files},
        },
        "tasks": fragment_tasks,
    }
    FRAGMENT.write_text(json.dumps(fragment, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"fragment": str(FRAGMENT), "task_count": len(fragment_tasks), "ids": selected}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
