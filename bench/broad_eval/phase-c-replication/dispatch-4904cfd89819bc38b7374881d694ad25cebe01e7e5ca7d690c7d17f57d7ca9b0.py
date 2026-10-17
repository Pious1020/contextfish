#!/usr/bin/env python3
"""Safely dispatch a prepared Phase-C replication plan.

This dispatcher is separate from the frozen Phase-A dispatcher so that
replication logs and outputs cannot overwrite the original run artifacts.
It checks frozen source and input hashes before starting any CLI process.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


PROJECT_ROOT = Path(__file__).resolve().parents[3]
PHASE_C_OUTPUT_ROOT = PROJECT_ROOT / "runs/broad-eval/phase-c-replication"


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_runtime(plan: dict, runtime_root: Path) -> None:
    source_manifest_path = runtime_root / plan["frozen_runtime"]["source_manifest"]
    source_archive_path = runtime_root / plan["frozen_runtime"]["source_archive"]
    source_manifest = _read(source_manifest_path)
    if _sha256(source_manifest_path) != plan["frozen_runtime"]["source_manifest_sha256"]:
        raise ValueError("frozen source manifest hash changed")
    if _sha256(source_archive_path) != source_manifest["source_archive_sha256"]:
        raise ValueError("frozen source archive hash changed")
    for relative, expected in source_manifest["source_files"].items():
        source_path = runtime_root / relative
        if not source_path.is_file() or _sha256(source_path) != expected:
            raise ValueError(f"runtime source differs from Phase-A freeze: {relative}")


def _verify_plan(plan_path: Path, plan: dict, dispatcher_path: Path) -> None:
    hashes_path = plan_path.parent / "prelaunch-hashes.json"
    hashes = _read(hashes_path)
    sidecar = plan_path.parent / "prelaunch-hashes.sha256"
    expected_hashes_file = sidecar.read_text(encoding="utf-8").split()[0]
    if _sha256(hashes_path) != expected_hashes_file:
        raise ValueError("prelaunch hash manifest checksum mismatch")
    if _sha256(plan_path) != hashes.get("replication_plan_sha256"):
        raise ValueError("replication plan hash mismatch")
    if _sha256(dispatcher_path) != hashes.get("dispatcher_sha256"):
        raise ValueError("replication dispatcher hash mismatch")
    for artifact in plan["registration_sources"]:
        path = Path(artifact["path"])
        if not path.is_file() or _sha256(path) != artifact["sha256"]:
            raise ValueError(f"registration source hash mismatch: {path}")
    for task in plan["tasks"]:
        for path_key, hash_key in (("manifest_path", "manifest_sha256"), ("config_path", "config_sha256")):
            path = Path(task[path_key])
            if not path.is_file() or _sha256(path) != task[hash_key]:
                raise ValueError(f"replication input hash mismatch: {path}")


def _launch(plan_path: Path, workers: int, deadline: datetime, runtime_root: Path) -> None:
    plan = _read(plan_path)
    dispatcher_path = Path(__file__).resolve()
    _verify_plan(plan_path, plan, dispatcher_path)
    _verify_runtime(plan, runtime_root)

    tasks = [item for item in plan["tasks"] if item.get("eligible") is True]
    expected_attempts = sum(len(item["arms"]) for item in tasks)
    if expected_attempts != plan["attempt_count"]:
        raise ValueError("replication attempt count does not match plan")
    if len(tasks) != 10 or expected_attempts != 30:
        raise ValueError("this dispatcher is restricted to the registered 10-task, 30-attempt replication")
    if datetime.now(timezone.utc) >= deadline:
        raise ValueError("registered campaign launch deadline has passed")

    for task in tasks:
        output = Path(task["output_dir"])
        if not output.is_absolute() or PHASE_C_OUTPUT_ROOT not in output.parents:
            raise ValueError(f"replication output path is outside Phase C: {output}")
        if output.exists():
            raise FileExistsError(f"refusing to reuse replication output path: {output}")

    log_root = PHASE_C_OUTPUT_ROOT / "dispatch-logs"
    dispatch_log = plan_path.with_suffix(".dispatch.jsonl")
    if dispatch_log.exists() or any((log_root / f"{item['id']}.{stream}.log").exists()
                                    for item in tasks for stream in ("stdout", "stderr")):
        raise FileExistsError("replication dispatch logs already exist; refusing to overwrite them")
    log_root.mkdir(parents=True, exist_ok=True)

    def one(entry: dict) -> dict:
        if datetime.now(timezone.utc) >= deadline:
            return {"id": entry["id"], "status": "deadline_not_launched"}
        output = Path(entry["output_dir"])
        command = [
            sys.executable, "-m", "contextfish.cli", "bench",
            "--manifest", entry["manifest_path"],
            "--runner-config", entry["config_path"],
            "--output", str(output),
        ]
        environment = os.environ.copy()
        existing_pythonpath = environment.get("PYTHONPATH", "")
        source_path = str(runtime_root / "src")
        environment["PYTHONPATH"] = source_path + (os.pathsep + existing_pythonpath if existing_pythonpath else "")
        started = time.monotonic()
        with (log_root / (entry["id"] + ".stdout.log")).open("x", encoding="utf-8") as stdout, \
                (log_root / (entry["id"] + ".stderr.log")).open("x", encoding="utf-8") as stderr:
            result = subprocess.run(command, cwd=runtime_root, env=environment, stdout=stdout, stderr=stderr, check=False)
        return {
            "id": entry["id"], "status": "finished", "returncode": result.returncode,
            "elapsed_seconds": round(time.monotonic() - started, 3), "output_dir": str(output),
        }

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(one, entry): entry["id"] for entry in tasks}
        for future in as_completed(futures):
            try:
                result = future.result()
            except Exception as exc:
                result = {"id": futures[future], "status": "dispatch_error", "error": repr(exc)}
            result["observed_at_utc"] = datetime.now(timezone.utc).isoformat()
            with dispatch_log.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(result, sort_keys=True) + "\n")
            print(json.dumps(result, sort_keys=True), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plan", type=Path,
        default=PROJECT_ROOT / "bench/broad_eval/phase-c-replication/replication-plan.json",
    )
    parser.add_argument("--runtime-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    plan_path = args.plan.resolve()
    _launch(
        plan_path,
        args.workers,
        datetime.fromisoformat(_read(plan_path)["launch_deadline_utc"]),
        args.runtime_root.resolve(),
    )


if __name__ == "__main__":
    main()
