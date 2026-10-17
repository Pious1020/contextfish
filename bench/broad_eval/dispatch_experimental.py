"""Prepare and dispatch the registered, fixed experimental comparison."""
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

from run_campaign import ROOT, read, write_once

ARMS = ["greedy-spans_v3", "greedy-semantic_v3"]


def prepare(source_plan, registry_path, output_plan):
    from run_experimental import register
    register(registry_path)
    from contextfish.benchmark import _validate_inputs

    entries = []
    for source in read(source_plan)["tasks"]:
        item = {k: source[k] for k in ("id", "roster_index", "eligible", "status")}
        rotation = item["roster_index"] % len(ARMS)
        item["arms"] = ARMS[rotation:] + ARMS[:rotation]
        if item["eligible"]:
            config = read(source["config_path"])
            config["arms"] = item["arms"]
            manifest = read(source["manifest_path"])
            _validate_inputs(manifest, config, Path(source["manifest_path"]).parent)
            raw = json.dumps(config, sort_keys=True).encode()
            revision = hashlib.sha256(raw).hexdigest()[:16]
            path = ROOT / "bench/broad_eval/experimental-inputs" / item["id"] / revision / "runner.json"
            write_once(path, config)
            item.update(manifest_path=source["manifest_path"], manifest_sha256=source["manifest_sha256"],
                        config_path=str(path), config_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                        output_dir=str(ROOT / "runs/broad-eval/phase-b" / item["id"]))
        entries.append(item)
    write_once(output_plan, {"schema": "contextfish.broad-eval.plan.v1", "phase": "phase-b",
                            "task_count": len(entries), "tasks": entries,
                            "registry_path": str(Path(registry_path).resolve()),
                            "registry_sha256": hashlib.sha256(Path(registry_path).read_bytes()).hexdigest()})


def launch(plan_path, workers, deadline):
    plan = read(plan_path)
    registry = Path(plan["registry_path"])
    if hashlib.sha256(registry.read_bytes()).hexdigest() != plan["registry_sha256"]:
        raise ValueError("experimental registry changed")
    tasks = [t for t in plan["tasks"] if t["eligible"]]
    if sum(len(t["arms"]) for t in tasks) > 60:
        raise ValueError("experimental attempt bound exceeded")

    def one(entry):
        output = Path(entry["output_dir"])
        if output.exists() and any(output.iterdir()):
            return {"id": entry["id"], "status": "existing_output_not_relaunched"}
        if datetime.now(timezone.utc) >= deadline:
            return {"id": entry["id"], "status": "deadline_not_launched"}
        for field, sha_field in (("manifest_path", "manifest_sha256"), ("config_path", "config_sha256")):
            if hashlib.sha256(Path(entry[field]).read_bytes()).hexdigest() != entry[sha_field]:
                raise ValueError(f"frozen input changed: {entry[field]}")
        logs = ROOT / "runs/broad-eval/experimental-dispatch-logs"
        logs.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, str(ROOT / "bench/broad_eval/run_experimental.py"),
                   "--registry", str(registry), "--manifest", entry["manifest_path"],
                   "--runner-config", entry["config_path"], "--output", str(output)]
        started = time.monotonic()
        with (logs / (entry["id"] + ".stdout.log")).open("w") as out, \
                (logs / (entry["id"] + ".stderr.log")).open("w") as err:
            result = subprocess.run(command, cwd=ROOT, stdout=out, stderr=err, check=False)
        return {"id": entry["id"], "status": "finished", "returncode": result.returncode,
                "elapsed_seconds": round(time.monotonic() - started, 3), "output_dir": str(output)}

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(one, task): task["id"] for task in tasks}
        for future in as_completed(futures):
            try:
                item = future.result()
            except Exception as exc:
                item = {"id": futures[future], "status": "dispatch_error", "error": repr(exc)}
            item["observed_at_utc"] = datetime.now(timezone.utc).isoformat()
            line = json.dumps(item, sort_keys=True)
            with Path(plan_path).with_suffix(".dispatch.jsonl").open("a") as handle:
                handle.write(line + "\n")
            print(line, flush=True)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    make = sub.add_parser("prepare")
    make.add_argument("--source-plan", required=True)
    make.add_argument("--registry", required=True)
    make.add_argument("--plan", required=True)
    run = sub.add_parser("run")
    run.add_argument("--plan", required=True)
    run.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    run.add_argument("--deadline", default="2026-10-14T07:20:00+00:00")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.source_plan, args.registry, args.plan)
    else:
        launch(args.plan, args.workers, datetime.fromisoformat(args.deadline))


if __name__ == "__main__":
    main()
