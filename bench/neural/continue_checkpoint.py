"""Audited real continuation from a restartable post-search checkpoint.

Development mechanism run, separate from the locked 64-continuation pilot.
First action may be randomized by a higher-level plan; later decisions use one
recorded shared policy. No hosted calls are made by local context search.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import time
import subprocess
import uuid

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench"))
from opencode_probe_proxy import ProbeProxy
from opencode_probe import provider_usage, provider_stream_errors, missing_usage_explained
from bench.neural.checkpoints import OpenCodeServer, WorkspaceStore, completed_tools
from bench.neural.live_checkpoint import json_write, request_diff, replay_configuration
from bench.neural.repeated import RepeatedIntervention
from contextfish.neural.contract import digest
from contextfish.neural.selection import lexical_select


def protected_hashes(workspace, task):
    hashes = {}
    for name in task["protected_test_paths"]:
        target = workspace / name
        for path in ([target] if target.is_file() else sorted(target.rglob("*"))):
            if path.is_file() and "__pycache__" not in path.parts and not path.is_symlink():
                hashes[str(path.relative_to(workspace))] = sha256(path.read_bytes()).hexdigest()
    return hashes


def run(capture, output, *, first_action="empty", timeout=180, max_calls=20):
    if first_action not in {"empty", "lexical"}:
        raise ValueError("Prespecified development first action required")
    capture, output = Path(capture).resolve(), Path(output).resolve()
    checkpoint = json.loads((capture / "checkpoint.json").read_text())
    if digest({k: v for k, v in checkpoint.items() if k != "checkpoint_sha256"}) != checkpoint["checkpoint_sha256"]:
        raise ValueError("Checkpoint identity mismatch")
    runtime = json.loads((capture / "runtime-snapshot/manifest.json").read_text())
    if runtime["checkpoint_sha256"] != checkpoint["checkpoint_sha256"]:
        raise ValueError("Runtime checkpoint identity mismatch")
    task = checkpoint["metadata"]["task"]
    output.mkdir(parents=True, exist_ok=False)
    store = WorkspaceStore(capture / "workspace-objects")
    workspace = store.restore(checkpoint["workspace_snapshot_sha256"])
    protected = protected_hashes(workspace, task)
    grader = ROOT / "bench" / task["test_command"][1].split("/")[-1]
    grader_hash = sha256(grader.read_bytes()).hexdigest()
    control = f"[CONTEXTFISH INTERNAL RESUME {uuid.uuid4()}]"
    audit, child_id = {}, None
    errors = []
    policy = {"version": "repeated-lexical-structural-v2", "boundary": "every new completed grep/glob step",
              "first_action": first_action, "later_policy": "fixed lexical selector", "budget_scope": "active_contextfish"}
    choices = 0

    def selector(position, metadata):
        nonlocal choices
        choices += 1
        if choices == 1 and first_action == "empty":
            return {"selected": [], "policy": "prespecified first empty action", "admission": "development intervention"}
        return lexical_select(position, metadata)

    repeated = RepeatedIntervention(workspace, task["task"], selector=selector, candidate_limit=16,
                                     evidence=output / "decisions", policy=policy)

    def boundary(request_id, body, session):
        # Fail closed: a different session/model call cannot evade accounting.
        if session != child_id or request_id > max_calls:
            errors.append("unexpected session or provider-call ceiling")
            return True
        if request_id == 1:
            differences = request_diff(checkpoint["provider_request"], body)
            json_write(output / "first-native-request-differences.json", differences)
            audit.update(original_request_equal=not differences, execution_control_absent=control not in json.dumps(body))
            if differences or not audit["execution_control_absent"]:
                errors.append("first provider request differs before context treatment")
                return True
        return False

    proxy = ProbeProxy(output, workspace, "augment", task["task"], boundary=boundary,
                       cache_key=lambda _: checkpoint["provider_request"].get("prompt_cache_key"), intervention=repeated)
    started, cpu_started = time.monotonic(), time.process_time()
    status, info = "censored: wall deadline", None
    with proxy as url:
        configuration = replay_configuration(capture, workspace, output, url, [control])
        with OpenCodeServer(output / "server", workspace, restore_from=capture / "runtime-snapshot",
                            environment=checkpoint["metadata"].get("environment_overrides", {}),
                            configuration=configuration) as server:
            if server.version != runtime["opencode_version"]:
                raise ValueError("OpenCode runtime version changed")
            child = server.fork(runtime["session_id"])
            child_id = child["id"]
            audit["completed_tool_calls_preserved"] = completed_tools(server.export(child_id)["messages"]) == completed_tools(checkpoint["session_export"]["messages"])
            server.wake_via_control_input(child_id, control)
            try:
                while time.monotonic() - started < timeout:
                    if errors or proxy.availability_stop.is_set():
                        status = "censored: audited transport/provider stop"
                        break
                    info = server.request("GET", f"/api/session/{child_id}")
                    if info.get("time", {}).get("idle"):
                        status = "agent " + info.get("outcome", "idle")
                        break
                    pending = server.request("GET", f"/api/session/{child_id}/permission")
                    # Coding within this owned disposable checkout is authorized.
                    # No approval changes affect model-visible context. Original
                    # requests and decisions are logged, never hidden retries.
                    for item in pending:
                        action = item["action"]
                        decision = "reject" if action in {"external_directory", "webfetch", "websearch", "task"} else "once"
                        server.request("POST", f"/api/session/{child_id}/permission/{item['id']}/reply", {"decision": decision})
                        proxy.log({"type": "harness_permission", "action": action, "decision": decision})
                    time.sleep(.1)
            finally:
                server.request("POST", f"/api/session/{child_id}/interrupt", {})
                proxy.cancel()
                json_write(output / "session-final.json", server.export(child_id))
    branch_seconds = time.monotonic() - started
    original_protected = all((workspace / path).is_file() and sha256((workspace / path).read_bytes()).hexdigest() == h for path, h in protected.items())
    if sha256(grader.read_bytes()).hexdigest() != grader_hash:
        raise ValueError("Independent grader changed")
    grading_started = time.monotonic()
    grade = subprocess.run([sys.executable, str(grader)], cwd=workspace, capture_output=True, timeout=task["test_timeout_seconds"])
    (output / "grade.stdout.txt").write_bytes(grade.stdout)
    (output / "grade.stderr.txt").write_bytes(grade.stderr)
    usage = provider_usage(output)
    wire = [json.loads(line) for line in (output / "wire.jsonl").read_text().splitlines()]
    calls = sum(r["type"] == "request" for r in wire)
    first = next((r["request"] for r in wire if r["type"] == "request"), None)
    if first is not None:
        changed = request_diff(checkpoint["provider_request"], first)
        json_write(output / "first-treatment-differences.json", changed)
        # An attachment changes exactly one existing tool-output string.
        audit["only_context_payload_changed"] = all(r["path"].startswith("/input/") and r["path"].endswith("/output") for r in changed)
        if first_action == "empty":
            audit["only_context_payload_changed"] = not changed
    final_snapshot = store.capture(workspace)
    report = {"schema": "contextfish.checkpoint-continuation-development.v1", "task_id": task["id"],
              "checkpoint_sha256": checkpoint["checkpoint_sha256"], "runtime_archive_sha256": runtime["archive_sha256"],
              "first_action": first_action, "continuation_policy": policy, "payload_audit": audit,
              "status": status, "errors": errors, "provider_errors": provider_stream_errors(output),
              "provider_calls": calls, "usage": usage, "usage_complete": len(usage) == calls,
              "missing_usage_audit": missing_usage_explained(output, usage),
              "prefix_usage": provider_usage(capture), "branch_seconds": branch_seconds,
              "local_harness_cpu_seconds": time.process_time() - cpu_started,
              "repeated_decisions": repeated.decisions, "final_workspace_snapshot_sha256": final_snapshot,
              "independent_grade": {"success": grade.returncode == 0 and original_protected, "exit_code": grade.returncode,
                                    "protected_tests_unchanged": original_protected, "grader_sha256": grader_hash,
                                    "seconds": time.monotonic() - grading_started},
              "pilot_continuation_count": 0, "training_admissible": False,
              "status_note": "development mechanism run on a historical development issue; not independent confirmation or neural utility evidence"}
    json_write(output / "summary.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--first-action", choices=("empty", "lexical"), default="empty")
    args = parser.parse_args()
    report = run(args.capture, args.output, first_action=args.first_action)
    print(json.dumps({k: report[k] for k in ("task_id", "status", "provider_calls", "usage_complete", "repeated_decisions", "independent_grade", "payload_audit")}))
