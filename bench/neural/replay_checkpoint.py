"""Restart a captured OpenCode runtime and verify its next request locally.

No provider inference is dispatched. The owned workspace is restored at its
original path; only the harness relay address/control identities are replaced.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import queue
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench"))
from opencode_probe_proxy import ProbeProxy
from bench.neural.checkpoints import OpenCodeServer, WorkspaceStore, completed_tools
from bench.neural.live_checkpoint import json_write, request_diff, replay_configuration, fork_generation_audit
from contextfish.neural.contract import digest


def replay(capture, output, *, timeout=30):
    capture, output = Path(capture).resolve(), Path(output).resolve()
    checkpoint = json.loads((capture / "checkpoint.json").read_text())
    unhashed = {k: v for k, v in checkpoint.items() if k != "checkpoint_sha256"}
    if digest(unhashed) != checkpoint["checkpoint_sha256"]:
        raise ValueError("Checkpoint identity mismatch")
    runtime = json.loads((capture / "runtime-snapshot/manifest.json").read_text())
    for key in ("checkpoint_sha256", "workspace_snapshot_sha256"):
        if runtime[key] != checkpoint[key]:
            raise ValueError("Runtime and observable checkpoint differ")
    output.mkdir(parents=True, exist_ok=False)
    store = WorkspaceStore(capture / "workspace-objects")
    workspace = store.restore(checkpoint["workspace_snapshot_sha256"])
    received = queue.Queue()
    control = f"[CONTEXTFISH INTERNAL RESUME {uuid.uuid4()}]"
    started = time.monotonic()

    def hold(request_id, body, session):
        received.put({"session": session, "body": deepcopy(body), "requestID": request_id})
        return True

    proxy = ProbeProxy(output, workspace, "control", checkpoint["metadata"]["task"]["task"],
                       boundary=hold, cache_key=lambda _: checkpoint["provider_request"].get("prompt_cache_key"))
    with proxy as url:
        configuration = replay_configuration(capture, workspace, output, url, [control])
        with OpenCodeServer(output / "server", workspace, restore_from=capture / "runtime-snapshot",
                            environment=checkpoint["metadata"].get("environment_overrides", {}),
                            configuration=configuration) as server:
            if server.version != runtime["opencode_version"]:
                raise ValueError("OpenCode runtime version changed")
            child = server.fork(runtime["session_id"])
            before = server.export(child["id"])
            try:
                server.wake_via_control_input(child["id"], control)
                event = received.get(timeout=timeout)
                if event["session"] != child["id"]:
                    raise ValueError("Unexpected session resumed during restart")
                differences = request_diff(checkpoint["provider_request"], event["body"])
                json_write(output / "request.json", event["body"])
                json_write(output / "differences.json", differences)
                tools_equal = completed_tools(before["messages"]) == completed_tools(checkpoint["session_export"]["messages"])
                controls_absent = control not in json.dumps(event["body"])
                server.request("POST", f"/api/session/{child['id']}/interrupt", {})
                native_audit = fork_generation_audit(before, server.export(child["id"]))
                passed = not differences and tools_equal and controls_absent and all(
                    native_audit[k] for k in ("no_unlogged_provider_generation", "completed_tools_unchanged"))
                report = {"schema": "contextfish.checkpoint-restart-audit.v1", "checkpoint_sha256": checkpoint["checkpoint_sha256"],
                          "runtime_archive_sha256": runtime["archive_sha256"], "opencode_version": server.version,
                          "original_request_equal": not differences, "difference_count": len(differences),
                          "completed_tool_calls_preserved": tools_equal, "execution_control_absent": controls_absent,
                          **native_audit,
                          "provider_calls": 0, "replayed_tool_side_effects": 0, "seconds": time.monotonic() - started,
                          "status": "passed" if passed else "FAILED"}
                json_write(output / "summary.json", report)
                return report
            finally:
                server.request("POST", f"/api/session/{child['id']}/interrupt", {})
                proxy.cancel()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(replay(args.capture, args.output)))
