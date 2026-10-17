#!/usr/bin/env python3
"""Qualify every frozen SymPy grader against a clean base checkout.

Only exact base commits from the local shallow Git cache are checked out. The
grader-only test patch is injected by grade_task.py into these fresh temporary
checkouts; no test patch is applied to an agent workspace.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
ROSTER = ROOT / "bench/manifests/pilot.issue-only.json"
METADATA_ROOT = Path("/tmp/contextfish-broad-sympy-grader-only")
SOURCE_CACHE = Path("/tmp/contextfish-broad-sources/sympy.git")
PYTHON = Path("/tmp/contextfish-broad-sympy-py39/bin/python")
WORK_ROOT = Path("/tmp/contextfish-broad-sympy-baseline")
GRADE_TASK = Path(__file__).with_name("grade_task.py").resolve()
BENCH_PATH = Path("/Users/piousvir/Developer/personal/playground/contextfish")
TASK_IDS = (
    "sympy__sympy-11400",
    "sympy__sympy-11870",
    "sympy__sympy-11897",
    "sympy__sympy-12171",
    "sympy__sympy-12236",
    "sympy__sympy-12419",
    "sympy__sympy-12454",
    "sympy__sympy-12481",
    "sympy__sympy-13031",
    "sympy__sympy-13043",
)


def _run(argv: list[str], *, cwd: Path | None = None, timeout: int = 1800) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        argv,
        cwd=cwd,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout,
        check=False,
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _one(task_id: str) -> dict[str, Any]:
    metadata_path = METADATA_ROOT / task_id / "grader-metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    destination = WORK_ROOT / task_id / "repo"
    if destination.exists():
        shutil.rmtree(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    clone = _run(["git", "clone", "--shared", "--no-checkout", str(SOURCE_CACHE), str(destination)])
    if clone.returncode != 0:
        return {"instance_id": task_id, "status": "infrastructure_error", "stage": "clone", "error": clone.stderr.strip()}
    checkout = _run(["git", "-C", str(destination), "checkout", "--detach", metadata["base_commit"]])
    if checkout.returncode != 0:
        return {"instance_id": task_id, "status": "infrastructure_error", "stage": "checkout", "error": checkout.stderr.strip()}
    tree = _run(["git", "-C", str(destination), "rev-parse", "HEAD^{tree}"])
    if tree.returncode != 0 or tree.stdout.strip() != metadata["base_tree"]:
        return {
            "instance_id": task_id,
            "status": "infrastructure_error",
            "stage": "base_tree_check",
            "expected_tree": metadata["base_tree"],
            "observed_tree": tree.stdout.strip(),
        }

    env = os.environ.copy()
    env["PATH"] = (
        "/tmp/contextfish-broad-sympy-py39/bin:/Users/piousvir/.local/bin:"
        "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
    )
    env["PYTHONPATH"] = "/private/tmp/contextfish-broad-sympy-py39/lib/python3.9/site-packages"
    command = [str(PYTHON), str(GRADE_TASK), "--task", task_id, "--expect-baseline"]
    try:
        result = subprocess.run(
            command,
            cwd=destination,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=900,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        output = exc.stdout or ""
        if isinstance(output, bytes):
            output = output.decode("utf-8", "replace")
        log = destination.parent / "wrapper-output.json"
        log.write_text(output + "\nTIMEOUT\n", encoding="utf-8")
        return {"instance_id": task_id, "status": "infrastructure_error", "stage": "grade_timeout", "log": str(log)}
    output_path = destination.parent / "wrapper-output.json"
    output_path.write_text(result.stdout, encoding="utf-8")
    try:
        grade = json.loads(result.stdout)
    except json.JSONDecodeError:
        return {
            "instance_id": task_id,
            "status": "infrastructure_error",
            "stage": "grade_output_parse",
            "returncode": result.returncode,
            "log": str(output_path),
        }
    status = "ready" if result.returncode == 0 and grade.get("status") == "expected_baseline_behavior" else "ineligible"
    return {
        "instance_id": task_id,
        "status": status,
        "baseline_grade_status": grade.get("status"),
        "base_commit": metadata["base_commit"],
        "base_tree": metadata["base_tree"],
        "test_patch_sha256": metadata["test_patch_sha256"],
        "f2p": grade.get("stages", {}).get("FAIL_TO_PASS"),
        "p2p": grade.get("stages", {}).get("PASS_TO_PASS"),
        "wrapper_result_sha256": _sha256(output_path),
        "wrapper_result_path": str(output_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", action="append", choices=TASK_IDS)
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    if not SOURCE_CACHE.is_dir() or not PYTHON.is_file():
        parser.error("exact local source cache or pinned Python 3.9 environment is missing")
    roster = json.loads(ROSTER.read_text(encoding="utf-8"))
    sympy_ids = [item["id"] for item in roster["tasks"] if item["id"] in TASK_IDS]
    if set(sympy_ids) != set(TASK_IDS) or len(sympy_ids) != 10:
        parser.error("issue-only roster is missing or duplicates a frozen SymPy task")
    selected = args.task or TASK_IDS
    results = []
    with ThreadPoolExecutor(max_workers=max(1, min(args.jobs, 4))) as pool:
        futures = {pool.submit(_one, task_id): task_id for task_id in selected}
        for future in as_completed(futures):
            try:
                results.append(future.result())
            except Exception as exc:
                results.append({
                    "instance_id": futures[future],
                    "status": "infrastructure_error",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                })
    results.sort(key=lambda item: TASK_IDS.index(item["instance_id"]))
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    report = {
        "schema": "contextfish.sympy-native-baseline-preflight.v1",
        "native_adaptation": True,
        "official_swebench_harness": False,
        "source_cache": str(SOURCE_CACHE),
        "source_cache_read_only": True,
        "python": str(PYTHON),
        "task_count": len(results),
        "ready_count": sum(item.get("status") == "ready" for item in results),
        "ineligible_or_infrastructure_count": sum(item.get("status") != "ready" for item in results),
        "tasks": results,
    }
    report_path = WORK_ROOT / "baseline-preflight.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    print(f"report_path={report_path}")
    return 0 if report["ready_count"] == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
