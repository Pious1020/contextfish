"""Capture a live post-search prefix, then audit two exact empty-action forks.

Only prefix inference is dispatched. Branch first requests are held locally.
This is live checkpoint engineering, not the randomized outcome pilot.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime
from hashlib import sha256
import io
import json
from pathlib import Path, PurePosixPath
import queue
import re
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request
import uuid

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench"))
from opencode_probe_proxy import ProbeProxy
from opencode_probe_selector import tool_outputs, result_text
from opencode_probe import provider_usage, provider_stream_errors
from bench.neural.checkpoints import OpenCodeServer, WorkspaceStore, own_workspace, capture_checkpoint, completed_tools, save_runtime
from contextfish.neural.contract import digest


def json_write(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n")


def prepare_source(task, workspace):
    url = task["git_url"].replace("https://github.com/", "https://codeload.github.com/").removesuffix(".git")
    url += "/tar.gz/" + task["base_commit"]
    with urllib.request.urlopen(url, timeout=30) as response:
        body = response.read((16 << 20) + 1)
    if len(body) > 16 << 20:
        raise ValueError("Checkpoint source archive limit exceeded")
    total = 0
    with tarfile.open(fileobj=io.BytesIO(body), mode="r:gz") as archive:
        for member in archive:
            path = PurePosixPath(member.name)
            if path.is_absolute() or ".." in path.parts or member.issym() or member.islnk():
                raise ValueError("Unsafe source archive entry")
            relative = Path(*path.parts[1:])
            if not relative.parts:
                continue
            target = workspace / relative
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                total += member.size
                if total > 64 << 20:
                    raise ValueError("Expanded checkpoint source limit exceeded")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(archive.extractfile(member).read())
                target.chmod(member.mode & 0o777)
    for command in (["git", "init", "--quiet"], ["git", "add", "--all"],
                    ["git", "-c", "user.name=Contextfish Snapshot", "-c", "user.email=snapshot@example.invalid",
                     "-c", "commit.gpgSign=false", "-c", "core.hooksPath=/dev/null", "commit", "--quiet", "-m", "Immutable task base snapshot"]):
        subprocess.run(command, cwd=workspace, check=True, capture_output=True)
    return {"archive_url": url, "archive_sha256": sha256(body).hexdigest(), "source_bytes": total,
            "base_commit": task["base_commit"], "repository_history": "new snapshot only"}


def settled_prefix(export):
    value = deepcopy(export)
    unsettled = [i for i, m in enumerate(value["messages"]) if m["type"] == "assistant" and not m.get("time", {}).get("completed")]
    if len(unsettled) > 1 or (unsettled and unsettled[0] != len(value["messages"]) - 1):
        raise ValueError("Unsettled history before the outgoing-request boundary")
    # v2 may create the next assistant only after its first output event.
    pending = value["messages"].pop() if unsettled else None
    if pending is not None and pending.get("content"):
        raise ValueError("Pending provider step already emitted output; not a pre-provider checkpoint")
    completed_tools(value["messages"])
    return value, None if pending is None else pending["id"]


def request_diff(a, b, path=""):
    """Only differences, with paths; never expose transport authentication."""
    if type(a) is not type(b):
        return [{"path": path, "before": a, "after": b}]
    if isinstance(a, dict):
        rows = []
        for k in sorted(a.keys() | b.keys()):
            if k not in a or k not in b:
                rows.append({"path": path + "/" + k, "before": a.get(k), "after": b.get(k)})
            else:
                rows.extend(request_diff(a[k], b[k], path + "/" + k))
        return rows
    if isinstance(a, list):
        if len(a) != len(b):
            return [{"path": path, "before_length": len(a), "after_length": len(b)}]
        return [r for i, (x, y) in enumerate(zip(a, b)) for r in request_diff(x, y, path + "/" + str(i))]
    return [] if a == b else [{"path": path, "before": a, "after": b}]


def replay_configuration(capture, workspace, output, proxy, controls):
    """Rewrite verified transport state without changing checkpoint source.

    New captures keep the plugin outside the restored workspace. Historical
    development captures retain their original workspace configuration layout.
    Neither path is inferred from an unverified live server directory.
    """
    capture, workspace, output = map(Path, (capture, workspace, output))
    manifest = json.loads((capture / "runtime-snapshot/manifest.json").read_text())
    archive = capture / "runtime-snapshot/runtime.tgz"
    if sha256(archive.read_bytes()).hexdigest() != manifest["archive_sha256"]:
        raise ValueError("Runtime snapshot hash mismatch before transport rewrite")
    name = "config/opencode/opencode.json"
    global_config = name in manifest["files"]
    if global_config:
        with tarfile.open(archive, "r:gz") as stream:
            entry = stream.getmember(name)
            if not entry.isfile():
                raise ValueError("Runtime transport configuration is not a file")
            body = stream.extractfile(entry).read()
        expected = manifest["files"][name]
        if len(body) != expected["bytes"] or sha256(body).hexdigest() != expected["sha256"]:
            raise ValueError("Runtime transport configuration hash mismatch")
        original = json.loads(body)
    else:
        original = json.loads((workspace / ".opencode/opencode.json").read_text())
    rewritten = deepcopy(original)
    plugins = [p for p in rewritten.get("plugins", []) if isinstance(p, dict)
               and p.get("package") == str(ROOT / "bench/neural/opencode_checkpoint_plugin")]
    if len(plugins) != 1:
        raise ValueError("Exactly one captured checkpoint transport plugin required")
    checkpoint=json.loads((capture/"checkpoint.json").read_text())
    body=checkpoint["provider_request"]
    dates=re.findall(r"^Today's date: (.+)$",body.get("instructions",""),re.MULTILINE)
    if len(dates)!=1:raise ValueError("One exact captured native date instruction required")
    updates=[i["content"] for i in body.get("input",[]) if isinstance(i,dict) and i.get("type")=="message"
             and i.get("role")=="developer" and isinstance(i.get("content"),str) and i["content"].startswith("Today's date is now: ")]
    plugins[0]["options"].update(evidence=str(output), proxy=proxy, resumeControlTexts=list(controls),
        observableClockSnapshot={"date":dates[0],"preservedUpdates":updates})
    json_write(output / "harness-config-overrides.json", request_diff(original, rewritten))
    if global_config:
        return rewritten
    json_write(workspace / ".opencode/opencode.json", rewritten)
    return None


def fork_generation_audit(before, after):
    """A locally held fork cannot have generated tokens or executed new tools."""
    previous = {m["id"] for m in before["messages"]}
    new = [m for m in after["messages"] if m["id"] not in previous and m["type"] == "assistant"]
    generated = [m["id"] for m in new if m.get("tokens") or m.get("content")]
    return {"new_native_generations": generated, "no_unlogged_provider_generation": not generated,
            "completed_tools_unchanged": completed_tools(before["messages"]) == completed_tools(after["messages"])}


def substantive_search(item, key, name, args):
    args=json.loads(args) if isinstance(args,str) else args
    identifiers=re.findall(r"[A-Za-z_]\w{2,}",str(args.get("pattern","")))
    # A generic '*.py' glob alone is an inventory, not the substantive evidence
    # search required for an outcome checkpoint. This is a recorded heuristic.
    output=result_text(item.get(key))
    return bool(identifiers and output.strip() and not output.lower().startswith(("no files found","no matches found")))


def audit_live(output, *, task_manifest=ROOT / "bench/manifests/more-itertools-1304.json", max_calls=6, timeout=180,
               environment=None, substantive_only=False):
    invocation_started=time.monotonic()
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    task = json.loads(Path(task_manifest).read_text())["tasks"][0]
    workspace = own_workspace(output / "workspace")
    source = prepare_source(task, workspace)
    child_environment=environment(workspace) if callable(environment) else dict(environment or {})
    if set(child_environment)-{"PATH","PYTHONPATH","PYTHONDONTWRITEBYTECODE","PYTEST_DISABLE_PLUGIN_AUTOLOAD","LANG","LC_ALL","TZ"}:
        raise ValueError("Only explicit non-secret task-environment overrides may be checkpointed")
    store = WorkspaceStore(output / "workspace-objects")
    received, branches = queue.Queue(), set()
    errors = queue.Queue()
    holder = {}
    seen = set()
    controls = [f"[CONTEXTFISH INTERNAL RESUME {uuid.uuid4()}]" for _ in range(2)]
    started = time.monotonic()
    checkpoint = None

    def boundary(request_id, body, session):
        try:
            if not session:
                raise ValueError("Native session transport identity missing")
            if session in branches:
                received.put({"type": "branch", "session": session, "requestID": request_id, "body": deepcopy(body)})
                return True
            if checkpoint is not None:
                return True
            new = [(identifier, name) for item, key, identifier, name, args in tool_outputs(body)
                   if name in {"grep", "glob"} and identifier not in seen
                   and (not substantive_only or substantive_search(item,key,name,args))]
            seen.update(identifier for identifier, _ in new)
            if new:
                server = holder["server"]
                prefix, pending = settled_prefix(server.export(session))
                # The whole completed step is retained, including parallel tools.
                last_tools = completed_tools([prefix["messages"][-1]])
                if not any(t["id"] in {i for i, _ in new} for t in last_tools):
                    raise ValueError("Provider-visible search is not in the settled session prefix")
                value = capture_checkpoint(store, workspace, prefix, body, metadata={
                    "task": task, "source": source, "opencode_version": server.version,
                    "requestID": request_id, "sessionID": session, "before_message": pending,
                    "environment_overrides":child_environment,
                    "transport_configuration":"private global OpenCode config outside restored workspace",
                    "eligible_search_protocol":"identifier-containing nonempty grep/glob; generic inventory excluded" if substantive_only else "any completed grep/glob",
                    "continuation_policy": "live checkpoint capture; branches held before provider dispatch"})
                json_write(output / "checkpoint.json", value)
                received.put({"type": "checkpoint", "value": value})
                return True
            if request_id > max_calls:
                raise ValueError("Prefix provider-call ceiling reached before an eligible search")
            return False
        except Exception as error:
            errors.put(error)
            received.put({"type": "error", "error": str(error)})
            return True

    def cache_key(session):
        return None if checkpoint is None else checkpoint["provider_request"].get("prompt_cache_key")

    proxy = ProbeProxy(output, workspace, "control", task["task"], boundary=boundary, cache_key=cache_key)
    with proxy as url:
        configuration={"plugins": [{"package": str(ROOT / "bench/neural/opencode_checkpoint_plugin"),
                                    "options": {"evidence": str(output), "proxy": url, "resumeControlTexts": controls,
                                                "observableClockSnapshot":{"date":datetime.now().strftime("%a %b %d %Y"),"preservedUpdates":[]}}}]}
        with OpenCodeServer(output / "server", workspace, environment=child_environment,configuration=configuration) as server:
            holder["server"] = server
            parent = server.request("POST", "/api/session", {
                "title": "Contextfish live checkpoint audit", "location": {"directory": str(workspace)},
                "model": {"providerID": "opencode", "id": "muse-spark-1.3-contributor-free"}})
            prompt = task["task"] + "\n\nWork only in this repository. Do not install packages, fetch Git history, use network tools, or commit changes. Use python3 for checks."
            server.request("POST", f"/api/session/{parent['id']}/prompt", {"text": prompt})
            deadline = time.monotonic() + timeout
            try:
                while time.monotonic() < deadline:
                    try:
                        event = received.get(timeout=.25)
                    except queue.Empty:
                        if proxy.availability_stop.is_set():
                            raise RuntimeError("Provider unavailable during bounded prefix collection")
                        info = server.request("GET", f"/api/session/{parent['id']}")
                        if info.get("time", {}).get("idle"):
                            raise RuntimeError("Agent finished without an eligible post-search checkpoint")
                        continue
                    if event["type"] == "error":
                        raise RuntimeError(event["error"])
                    checkpoint = event["value"]
                    break
                if checkpoint is None:
                    raise TimeoutError("No live checkpoint captured before prefix deadline")
                # Freeze the exact settled prefix before cancelling the original
                # request; cancellation can append an idle/error observation.
                frozen = server.fork(parent["id"], checkpoint["metadata"]["before_message"])
                server.request("POST", f"/api/session/{parent['id']}/interrupt", {})
                pairs = []
                for index, control in enumerate(controls):
                    store.restore(checkpoint["workspace_snapshot_sha256"])
                    child = server.fork(frozen["id"])
                    branches.add(child["id"])
                    before = server.export(child["id"])
                    server.wake_via_control_input(child["id"], control)
                    event = received.get(timeout=30)
                    if event.get("type") != "branch" or event["session"] != child["id"]:
                        raise ValueError("Unexpected branch request at held boundary")
                    server.request("POST", f"/api/session/{child['id']}/interrupt", {})
                    after = server.export(child["id"])
                    json_write(output / f"fork-{index + 1}-request.json", event["body"])
                    json_write(output / f"fork-{index + 1}-session.json", {"before": before, "after": after})
                    differences = request_diff(checkpoint["provider_request"], event["body"])
                    json_write(output / f"fork-{index + 1}-differences.json", differences)
                    pairs.append({"request_sha256": digest(event["body"]), "original_request_equal": not differences,
                                  "difference_count": len(differences), "tool_calls_preserved": completed_tools(before["messages"]) == completed_tools(checkpoint["session_export"]["messages"]),
                                  "execution_control_absent": all(t not in json.dumps(event["body"]) for t in controls),
                                  **fork_generation_audit(before,after)})
                    if not pairs[-1]["no_unlogged_provider_generation"] or not pairs[-1]["completed_tools_unchanged"]:
                        raise ValueError("Held fork generated output or executed a new tool outside the relay")
                summary = {"schema": "contextfish.live-checkpoint-audit.v1", "task_id": task["id"], "source": source,
                           "checkpoint_sha256": checkpoint["checkpoint_sha256"], "forks": pairs,
                           "prefix_usage": provider_usage(output), "provider_errors": provider_stream_errors(output),
                           "branch_provider_calls": 0, "randomized_outcome_continuations": 0,
                           "cache_key_policy": "all branches retain the captured prefix prompt_cache_key; native values and overrides logged",
                           "runtime": {"session_id": frozen["id"], "server_root": str(server.root), "workspace_snapshot_sha256": checkpoint["workspace_snapshot_sha256"],
                                       "opencode_version": server.version},
                           "seconds": time.monotonic()-started,
                           "source_setup_seconds":started-invocation_started,"total_prefix_seconds":time.monotonic()-invocation_started,
                           "status": "live prefix captured; original-request parity passed" if all(p["original_request_equal"] for p in pairs) else "live prefix captured; request parity FAILED"}
                json_write(output / "summary.json", summary)
                return summary
            finally:
                proxy.cancel()
                server.request("POST", f"/api/session/{parent['id']}/interrupt", {})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=ROOT / "bench/manifests/more-itertools-1304.json")
    parser.add_argument("--timeout", type=float, default=180)
    args = parser.parse_args()
    try:
        result = audit_live(args.output, task_manifest=args.manifest, timeout=args.timeout)
        saved = save_runtime(result["runtime"]["server_root"], args.output / "runtime-snapshot",
                             checkpoint_sha256=result["checkpoint_sha256"], session_id=result["runtime"]["session_id"],
                             workspace_snapshot_sha256=result["runtime"]["workspace_snapshot_sha256"],version=result["runtime"]["opencode_version"])
        result["runtime"]["archive_sha256"] = saved["archive_sha256"]
        json_write(args.output / "summary.json", result)
        print(json.dumps(result))
    except Exception as error:
        report = {"status": "live checkpoint audit failed", "error": str(error),
                  "prefix_usage": provider_usage(args.output), "provider_errors": provider_stream_errors(args.output),
                  "outcome_training_data_admissible": False}
        json_write(args.output / "failure.json", report)
        raise
