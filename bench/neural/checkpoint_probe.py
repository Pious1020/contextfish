"""No-provider OpenCode fork mechanism audit on a historical search prefix.

The local endpoint only captures requests and refuses inference. This is not an
agent attempt, outcome label, reproducible historical workspace, or efficacy run.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import queue
import threading
import uuid

from contextfish.neural.contract import digest
from bench.neural.checkpoints import OpenCodeServer, completed_tools, own_workspace, truncate_after_search

ROOT = Path(__file__).resolve().parents[2]


class CaptureEndpoint:
    def __init__(self):
        self.requests = queue.Queue()
        self.release = threading.Event()
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                if not 0 < length < 32 << 20:
                    self.send_error(413)
                    return
                owner.requests.put({"path": self.path, "body": json.loads(self.rfile.read(length))})
                owner.release.wait(timeout=30)
                try:
                    self.send_error(503, "Local capture only; no provider contacted")
                except (BrokenPipeError, ConnectionResetError):
                    pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.release.set()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)


def probe(export_path, output):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    export = json.loads(Path(export_path).read_text())
    search = next(p for m in export["messages"] for p in m.get("content", [])
                  if p.get("type") == "tool" and p.get("name") in {"grep", "glob"})
    prefix = truncate_after_search(export, search["id"])
    # This workspace is deliberately empty: the probe verifies session/request
    # mechanics only, and cannot be used as an outcome-data checkpoint.
    workspace = own_workspace(output / "workspace")
    prefix["info"]["location"] = {"directory": str(workspace)}
    prefix["info"].pop("parentID", None)
    prefix["info"].pop("fork", None)
    prefix["info"].pop("outcome", None)
    (output / "prefix.json").write_text(json.dumps(prefix, indent=2) + "\n")
    requests, exports = [], []
    controls = [f"[CONTEXTFISH INTERNAL RESUME {uuid.uuid4()}]" for _ in range(2)]
    with CaptureEndpoint() as capture:
        config = workspace / ".opencode/opencode.json"
        config.parent.mkdir()
        config.write_text(json.dumps({"plugins": [{"package": str(ROOT / "bench/neural/opencode_checkpoint_plugin"),
                                                   "options": {"evidence": str(output), "resumeControlTexts": controls,
                                                               "proxy": f"http://127.0.0.1:{capture.server.server_port}/v1"}}]}))
        with OpenCodeServer(output / "server", workspace) as server:
            parent = server.import_session(prefix)
            imported = server.export(parent["id"])
            if completed_tools(imported["messages"]) != completed_tools(prefix["messages"]):
                raise ValueError("Import changed completed tool calls")
            for arm, control in zip(("empty-1", "empty-2"), controls):
                child = server.fork(parent["id"])
                before = server.export(child["id"])
                server.wake_via_control_input(child["id"], control)
                request = capture.requests.get(timeout=30)
                server.request("POST", f"/api/session/{child['id']}/interrupt", {})
                after = server.export(child["id"])
                exports.append({"arm": arm, "before": before, "after": after})
                requests.append(request)
                (output / (arm + "-request.json")).write_text(json.dumps(request, indent=2) + "\n")
                (output / (arm + "-session.json")).write_text(json.dumps(exports[-1], indent=2) + "\n")
            version = server.version
    users_unchanged = all([m for m in e["before"]["messages"] if m["type"] == "user"] ==
                          [m for m in e["after"]["messages"] if m["type"] == "user"] for e in exports)
    report = {"schema": "contextfish.checkpoint-fork-mechanism-audit.v1", "opencode_version": version,
              "opencode_source_revision": "042d0832f5f3a73eaa039a58a7d565776f6d4290",
              "prefix_sha256": digest(prefix), "tool_call_ids_preserved": True,
              "no_new_internal_user_message": users_unchanged,
              "execution_control_absent_from_requests": all(t not in json.dumps(r) for t in controls for r in requests),
              "empty_fork_first_requests_equal": requests[0] == requests[1],
              "request_sha256": [digest(r) for r in requests], "hosted_provider_calls": 0,
              "workspace_reproduced": False, "outcome_data_admissible": False,
              "status": "session/request plumbing only; live workspace and original-request parity still required"}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(probe(args.export, args.output)))
