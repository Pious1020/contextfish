"""Dispatch frozen native benchmark tasks; never generate/tune evaluators here."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
ARMS = ["ordinary", "greedy-structure", "greedy-focus-global"]


def read(path):
    return json.loads(Path(path).read_text())


def write_once(path, obj):
    path = Path(path)
    data = json.dumps(obj, indent=2, sort_keys=True) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_text() != data:
        raise ValueError(f"refusing to change frozen input: {path}")
    path.write_text(data)


def prepare(fragment_paths, plan_path):
    from contextfish.benchmark import _validate_inputs
    roster = [t for t in read(ROOT / "bench/manifests/pilot.issue-only.json")["tasks"]
              if any(name in t["repo"] for name in ("django/django", "sympy/sympy", "sphinx-doc/sphinx"))]
    proposed = {}
    for fragment in fragment_paths:
        for task in read(fragment)["tasks"]:
            if task["id"] in proposed:
                raise ValueError(f"duplicate task {task['id']}")
            proposed[task["id"]] = task
    unknown = set(proposed) - {t["id"] for t in roster}
    if unknown:
        raise ValueError(f"unknown tasks: {sorted(unknown)}")
    entries = []
    for index, original in enumerate(roster):
        task_id = original["id"]
        entry = {"id": task_id, "roster_index": index, "eligible": task_id in proposed,
                 "status": "native_preflight_ready" if task_id in proposed else "not_admitted",
                 "arms": ARMS[index % len(ARMS):] + ARMS[:index % len(ARMS)]}
        if task_id in proposed:
            task = dict(proposed[task_id])
            task.setdefault("test_timeout_seconds", 300)
            if task["base_commit"] != original["base_commit"] or task["task"] != original["task"]:
                raise ValueError(f"frozen task/base mismatch: {task_id}")
            if not task.get("test_command") or not task.get("environment"):
                raise ValueError(f"missing independent grader or runtime: {task_id}")
            manifest = {
                "schema": "contextfish.bench.v1", "tasks": [task],
                "grading": {"type": "native_official_test_patch_adaptation",
                            "official_swebench_harness": False},
            }
            config = {
                "schema": "contextfish.runner.v1", "adapter": "codex",
                "codex_binary": "codex", "model": "gpt-6-luna", "reasoning_effort": "max",
                "sandbox": "workspace-write", "ask_for_approval": "never",
                "allow_login_shell": False,
                "attempts": 1, "arms": entry["arms"], "pack_budget": 2000,
                "wall_time_seconds": 240, "test_timeout_seconds": 300,
            }
            _validate_inputs(manifest, config, ROOT / "bench/broad_eval")
            revision = hashlib.sha256(json.dumps([manifest, config], sort_keys=True).encode()).hexdigest()[:16]
            directory = ROOT / "bench/broad_eval/frozen-inputs" / task_id / revision
            manifest_path = directory / "manifest.json"
            config_path = directory / "runner.json"
            write_once(manifest_path, manifest)
            write_once(config_path, config)
            entry.update(manifest_path=str(manifest_path), config_path=str(config_path),
                         output_dir=str(ROOT / "runs/broad-eval/phase-a" / task_id),
                         manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                         config_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest())
        entries.append(entry)
    write_once(plan_path, {"schema": "contextfish.broad-eval.plan.v1", "phase": "phase-a",
                           "task_count": len(roster), "tasks": entries})


def launch(plan_path, workers, deadline):
    plan = read(plan_path)
    log_path = Path(plan_path).with_suffix(".dispatch.jsonl")
    tasks = [t for t in plan["tasks"] if t["eligible"]]
    if len(tasks) * 3 > 90:
        raise ValueError("Phase A exceeds its registered attempt bound")

    def one(entry):
        output = Path(entry["output_dir"])
        if output.exists() and any(output.iterdir()):
            return {"id": entry["id"], "status": "existing_output_not_relaunched"}
        if datetime.now(timezone.utc) >= deadline:
            return {"id": entry["id"], "status": "deadline_not_launched"}
        for field, sha_field in (("manifest_path", "manifest_sha256"), ("config_path", "config_sha256")):
            if hashlib.sha256(Path(entry[field]).read_bytes()).hexdigest() != entry[sha_field]:
                raise ValueError(f"frozen input hash changed: {entry[field]}")
        logs = ROOT / "runs/broad-eval/dispatch-logs"
        logs.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        command = [sys.executable, "-m", "contextfish.cli", "bench", "--manifest", entry["manifest_path"],
                   "--runner-config", entry["config_path"], "--output", entry["output_dir"]]
        with (logs / (entry["id"] + ".stdout.log")).open("w") as out, \
                (logs / (entry["id"] + ".stderr.log")).open("w") as err:
            result = subprocess.run(command, cwd=ROOT, stdout=out, stderr=err, check=False)
        return {"id": entry["id"], "status": "finished", "returncode": result.returncode,
                "elapsed_seconds": round(time.monotonic() - started, 3), "output_dir": str(output)}

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(one, entry): entry["id"] for entry in tasks}
        for future in as_completed(futures):
            try:
                item = future.result()
            except Exception as exc:
                item = {"id": futures[future], "status": "dispatch_error", "error": repr(exc)}
            item["observed_at_utc"] = datetime.now(timezone.utc).isoformat()
            line = json.dumps(item, sort_keys=True)
            with log_path.open("a") as handle:
                handle.write(line + "\n")
            print(line, flush=True)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    make = sub.add_parser("prepare")
    make.add_argument("--fragment", action="append", required=True)
    make.add_argument("--plan", required=True)
    run = sub.add_parser("run")
    run.add_argument("--plan", required=True)
    run.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    run.add_argument("--deadline", default="2026-10-14T07:20:00+00:00")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.fragment, args.plan)
    else:
        launch(args.plan, args.workers, datetime.fromisoformat(args.deadline))


if __name__ == "__main__":
    main()
