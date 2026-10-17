"""Frozen pilot orchestration; prefix collection is separate from branch outcomes."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
import os
from pathlib import Path
import threading
import time
import traceback

from bench.neural.checkpoints import save_runtime, native_generation_audit
from bench.neural.live_checkpoint import audit_live, json_write
from bench.neural.grading import freeze_grader
from bench.opencode_probe import provider_usage, provider_stream_errors

ROOT=Path(__file__).resolve().parents[2]
ROSTER=ROOT/"bench/neural/manifests/mechanism-pilot-roster-v1.json"


def read_roster(path=ROSTER):
    value=json.loads(Path(path).read_text())
    expected=sha256(json.dumps({k:v for k,v in value.items() if k!="manifest_sha256"},sort_keys=True,separators=(",",":")).encode()).hexdigest()
    if expected!=value["manifest_sha256"]:
        raise ValueError("Frozen pilot roster identity mismatch")
    for task in value["tasks"]:
        for name in ["public_task","qualification"]:
            if sha256((ROOT/task[name]).read_bytes()).hexdigest()!=task[name+"_sha256"]:
                raise ValueError("Frozen pilot task/environment changed")
    return value


def capture_prefixes(output, *, workers=2, roster_path=ROSTER, task_ids=None):
    if not 1<=workers<=4:raise ValueError("Prefix concurrency is bounded by provider health")
    roster=read_roster(roster_path)
    tasks=[t for t in roster["tasks"] if task_ids is None or t["task_id"] in task_ids]
    if task_ids is not None and {t["task_id"] for t in tasks}!=set(task_ids):
        raise ValueError("Requested prefix task is absent from the frozen roster")
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False)
    stop=threading.Event();started=time.monotonic()
    json_write(output/"collection.json",{"roster_sha256":roster["manifest_sha256"],"workers":workers,
        "model":roster["model"],"status":"collecting observable prefixes; no branch outcomes", "completed_continuations":0,
        "retention_limit_bytes":6<<30,"prefix_provider_call_limit":10,"prefix_wall_limit_seconds":120})
    def one(task):
        if stop.is_set():return {"task_id":task["task_id"],"status":"deferred: provider health"}
        qualification=ROOT/task["qualification"];public=json.loads((ROOT/task["public_task"]).read_text())
        expected_audit=ROOT/"runs/neural/independent-pilot-graders-v1"/task["task_id"]/"audit.json"
        if not json.loads(expected_audit.read_text())["passed"]:
            raise ValueError("Independent base/reference grader audit required before prefix inference")
        public_manifest=output/(task["task_id"]+".task.json");json_write(public_manifest,{"tasks":[public]})
        grader=output/(task["task_id"]+".grader.json");spec=freeze_grader(qualification,grader)
        capture=output/task["task_id"]
        def environment(workspace):
            return {"PATH":str(qualification.parent/"venv/bin")+os.pathsep+os.environ["PATH"],
                    "PYTHONPATH":str(workspace/"src")+os.pathsep+str(workspace),
                    "PYTHONDONTWRITEBYTECODE":"1","PYTEST_DISABLE_PLUGIN_AUTOLOAD":"1"}
        try:
            summary=audit_live(capture,task_manifest=public_manifest,max_calls=10,timeout=120,
                               environment=environment,substantive_only=True)
            if not all(p["original_request_equal"] and p["tool_calls_preserved"] and p["execution_control_absent"] for p in summary["forks"]):
                raise ValueError("Live first-request or completed-side-effect audit failed")
            qualified_source=json.loads((qualification.parent/"source.json").read_text())
            if summary["source"]["archive_sha256"]!=qualified_source["archive_sha256"]:
                raise ValueError("Agent base archive differs from the independently qualified task")
            saved=save_runtime(summary["runtime"]["server_root"],capture/"runtime-snapshot",
                checkpoint_sha256=summary["checkpoint_sha256"],session_id=summary["runtime"]["session_id"],
                workspace_snapshot_sha256=summary["runtime"]["workspace_snapshot_sha256"],version=summary["runtime"]["opencode_version"])
            summary["runtime"]["archive_sha256"]=saved["archive_sha256"]
            summary.update(roster_sha256=roster["manifest_sha256"],model=roster["model"],grader_sha256=spec["grader_sha256"],
                           independent_grader=str(grader),prefix_environment="same qualified dependencies; workspace import roots")
            json_write(capture/"summary.json",summary)
            return {"task_id":task["task_id"],"status":"checkpoint captured and audited","checkpoint_sha256":summary["checkpoint_sha256"],
                    "prefix_provider_calls":len(summary["prefix_usage"]),"seconds":summary["seconds"]}
        except Exception as error:
            streams=provider_stream_errors(capture) if capture.exists() else []
            if streams or "Provider unavailable" in str(error):stop.set()
            native=native_generation_audit(capture)
            report={"task_id":task["task_id"],"status":"prefix collection failed; outcome data inadmissible", "error":type(error).__name__+": "+str(error),
                    "prefix_usage":provider_usage(capture) if capture.exists() else [],"provider_errors":streams,"completed_continuations":0,
                    "model":roster["model"],"roster_sha256":roster["manifest_sha256"],"native_generation_audit":native}
            report["traceback"]=traceback.format_exc()
            if capture.exists():json_write(capture/"failure.json",report)
            return report
    results=[]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for future in as_completed([pool.submit(one,t) for t in tasks]):
            value=future.result();results.append(value)
            json_write(output/"progress.json",{"results":results,"seconds":time.monotonic()-started,"completed_continuations":0})
            print(json.dumps(value),flush=True)
    return results


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("operation",choices=["capture"])
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=2)
    args=parser.parse_args()
    capture_prefixes(args.output,workers=args.workers)
