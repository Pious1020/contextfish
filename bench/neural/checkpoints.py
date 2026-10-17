"""Observable workspace checkpoints and OpenCode v2 session fork primitives.

Completed tools are imported/forked as observations and are never re-executed.
The request audit, not an export alone, decides whether a fork is admissible.
Workspace restore is restricted to explicitly owned disposable directories.
"""
from __future__ import annotations

from contextlib import AbstractContextManager
from copy import deepcopy
from hashlib import sha256
import base64
import json
import os
from pathlib import Path
import re
import signal
import shutil
import socket
import sqlite3
import subprocess
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
import uuid

from contextfish.neural.contract import digest

OWNER_FILE = ".contextfish-owned-workspace"
CHECKPOINT_SCHEMA = "contextfish.opencode-checkpoint.v2"


def own_workspace(path):
    """Create a new disposable workspace; never adopt a populated user directory."""
    path = Path(path).resolve()
    path.mkdir(parents=True, exist_ok=False)
    (path / OWNER_FILE).write_text(str(uuid.uuid4()) + "\n")
    return path


class WorkspaceStore:
    def __init__(self, root, byte_limit=256 << 20):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.byte_limit = byte_limit

    def capture(self, workspace):
        workspace = Path(workspace).resolve()
        owner = (workspace / OWNER_FILE).read_text()
        if self.root.is_relative_to(workspace):
            raise ValueError("Snapshot objects must live outside the workspace")
        entries, total = [], 0
        for path in sorted(workspace.rglob("*")):
            relative = str(path.relative_to(workspace))
            if path.is_symlink():
                if not path.resolve().is_relative_to(workspace):
                    raise ValueError("External workspace symlink is not reproducibly checkpointed")
                entries.append({"path": relative, "kind": "symlink", "target": os.readlink(path)})
            elif path.is_dir():
                entries.append({"path": relative, "kind": "directory", "mode": path.stat().st_mode & 0o777})
            elif path.is_file():
                body = path.read_bytes()
                total += len(body)
                if total > self.byte_limit:
                    raise ValueError("Workspace checkpoint retention ceiling exceeded")
                h = sha256(body).hexdigest()
                target = self.root / "objects" / h[:2] / h[2:]
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.exists():
                    target.write_bytes(body)
                elif sha256(target.read_bytes()).hexdigest() != h:
                    raise ValueError("Corrupted checkpoint object")
                stat = path.stat()
                entries.append({"path": relative, "kind": "file", "sha256": h,
                                "mode": stat.st_mode & 0o777, "mtime_ns": stat.st_mtime_ns})
            else:
                raise ValueError("Running sockets/devices are not checkpointable workspace state")
        manifest = {"schema": "contextfish.workspace-snapshot.v1", "workspace": str(workspace),
                    "owner": owner, "bytes": total, "entries": entries}
        identity = digest(manifest)
        path = self.root / (identity + ".json")
        path.write_text(json.dumps(manifest, indent=2) + "\n")
        return identity

    def restore(self, identity):
        manifest = json.loads((self.root / (identity + ".json")).read_text())
        if digest(manifest) != identity:
            raise ValueError("Workspace snapshot manifest hash mismatch")
        workspace = Path(manifest["workspace"])
        if workspace.is_symlink() or not workspace.is_absolute() or not workspace.exists():
            raise ValueError("Restore requires the original disposable workspace path")
        if (workspace / OWNER_FILE).read_text() != manifest["owner"]:
            raise ValueError("Refusing restore into an unowned or replaced workspace")
        # Validate every object/path BEFORE removing the current branch contents.
        for e in manifest["entries"]:
            path = Path(e["path"])
            if path.is_absolute() or ".." in path.parts:
                raise ValueError("Unsafe checkpoint path")
            if e["kind"] == "file":
                h = e["sha256"]
                if not re.fullmatch(r"[a-f0-9]{64}", h) or sha256((self.root / "objects" / h[:2] / h[2:]).read_bytes()).hexdigest() != h:
                    raise ValueError("Corrupted checkpoint object")
            if e["kind"] == "symlink":
                target = Path(e["target"])
                if target.is_absolute() or not (workspace / path.parent / target).resolve().is_relative_to(workspace):
                    raise ValueError("Unsafe checkpoint symlink")
        for path in workspace.iterdir():
            if path.is_dir() and not path.is_symlink():
                shutil.rmtree(path)
            else:
                path.unlink()
        for e in manifest["entries"]:
            path = workspace / e["path"]
            path.parent.mkdir(parents=True, exist_ok=True)
            if e["kind"] == "directory":
                path.mkdir(exist_ok=True)
                path.chmod(e["mode"])
            elif e["kind"] == "file":
                h = e["sha256"]
                path.write_bytes((self.root / "objects" / h[:2] / h[2:]).read_bytes())
                path.chmod(e["mode"])
                os.utime(path, ns=(e["mtime_ns"], e["mtime_ns"]))
            elif e["kind"] == "symlink":
                path.symlink_to(e["target"])
        return workspace


def completed_tools(messages):
    tools = []
    for message in messages:
        for part in message.get("content", []):
            if part.get("type") != "tool":
                continue
            if part.get("state", {}).get("status") not in {"completed", "error"}:
                raise ValueError("Checkpoint contains an unsettled tool; no mutation may be in flight")
            tools.append({k: part[k] for k in ("id", "name", "state")})
    return tools


def truncate_after_search(export, call_id):
    """Historical plumbing input only; does not reconstruct its workspace."""
    value = deepcopy(export)
    for i, message in enumerate(value["messages"]):
        if any(p.get("type") == "tool" and p.get("id") == call_id and p.get("name") in {"grep", "glob"}
               for p in message.get("content", [])):
            if not message.get("time", {}).get("completed"):
                raise ValueError("The search assistant step has not settled")
            value["messages"] = value["messages"][:i + 1]
            completed_tools(value["messages"])
            return value
    raise ValueError("Requested substantive search is absent")


class OpenCodeServer(AbstractContextManager):
    """Private local v2 API, with generated authentication kept out of artifacts."""
    def __init__(self, root, workspace, executable="opencode", environment=None, restore_from=None, configuration=None):
        self.root, self.workspace = Path(root).resolve(), Path(workspace).resolve()
        self.executable = executable
        self.environment = environment or {}
        self.restore_from = restore_from
        self.configuration = configuration

    def __enter__(self):
        self.root.mkdir(parents=True, exist_ok=False)
        if self.restore_from is not None:
            restore_runtime(self.restore_from, self.root)
        env = dict(os.environ, **self.environment)
        for key, directory in (("XDG_CONFIG_HOME", "config"), ("XDG_DATA_HOME", "data"),
                               ("XDG_CACHE_HOME", "cache"), ("XDG_STATE_HOME", "state")):
            env[key] = str(self.root / directory)
        if self.configuration is not None:
            configuration=self.root/"config/opencode/opencode.json"
            configuration.parent.mkdir(parents=True,exist_ok=True)
            configuration.write_text(json.dumps(self.configuration,indent=2)+"\n")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        self.log = (self.root / "server.private.log").open("w+")
        os.chmod(self.root / "server.private.log", 0o600)
        self.process = subprocess.Popen([self.executable, "serve", "--hostname", "127.0.0.1", "--port", str(port)],
                                        cwd=self.workspace, env=env, stdout=self.log, stderr=self.log, start_new_session=True)
        try:
            deadline = time.monotonic() + 20
            while time.monotonic() < deadline:
                self.log.seek(0)
                match = re.search(r"server password\s+(\S+)", self.log.read())
                if match:
                    self.authorization = "Basic " + base64.b64encode(("opencode:" + match[1]).encode()).decode()
                    try:
                        self.openapi = self.request("GET", "/openapi.json", unwrap=False)
                        self.version = subprocess.check_output([self.executable, "--version"], text=True).strip()
                        return self
                    except (OSError, urllib.error.HTTPError):
                        pass
                if self.process.poll() is not None:
                    raise RuntimeError("Private OpenCode server exited; inspect private log locally")
                time.sleep(.05)
            raise TimeoutError("Private OpenCode server did not become ready")
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def request(self, method, path, body=None, *, unwrap=True):
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(self.url + path, method=method, data=data,
                                         headers={"Authorization": self.authorization, "Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=30) as response:
            raw = response.read()
        if not raw:
            return None
        value = json.loads(raw)
        return value["data"] if unwrap and isinstance(value, dict) and "data" in value else value

    def export(self, session):
        return self.request("GET", f"/api/experimental/session/{session}/export")

    def import_session(self, export):
        completed_tools(export["messages"])
        return self.request("POST", "/api/experimental/session/import", {**export, "location": {"directory": str(self.workspace)}})

    def fork(self, parent, before_message=None):
        before = self.export(parent)
        if before_message is not None:
            index = next(i for i, m in enumerate(before["messages"]) if m["id"] == before_message)
            before["messages"] = before["messages"][:index]
        completed_tools(before["messages"])
        child = self.request("POST", f"/api/session/{parent}/fork", {} if before_message is None else {"before": before_message})
        after = self.export(child["id"])
        if completed_tools(before["messages"]) != completed_tools(after["messages"]):
            raise ValueError("OpenCode fork changed or omitted a completed tool call")
        return child

    def wake_via_control_input(self, session, control_text):
        """Admit an explicitly logged execution control, filtered by the plugin.

        In v2.0.29 idempotent prompt reconciliation calls wake, which does not
        resume an imported prefix without pending input. The control is retained
        in the harness transcript but MUST be absent from all provider requests.
        First-request parity is a required audit, not assumed from this method.
        """
        if not control_text.startswith("[CONTEXTFISH INTERNAL RESUME "):
            raise ValueError("Explicit harness control identity required")
        return self.request("POST", f"/api/session/{session}/prompt",
                            {"text": control_text, "metadata": {"contextfish_execution_control": True}, "resume": True})

    def __exit__(self, *args):
        # All tools belong to this private server's process group. Terminate
        # that group before another branch can restore its owned workspace.
        try:
            os.killpg(self.process.pid,signal.SIGTERM)
        except ProcessLookupError:
            pass
        if self.process.poll() is None:
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(self.process.pid,signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self.process.wait()
        try:
            os.killpg(self.process.pid,signal.SIGKILL)
        except ProcessLookupError:
            pass
        self.log.close()
        # The generated server password is ephemeral and never published.
        private_log = self.root / "server.private.log"
        private_log.unlink(missing_ok=True)


def capture_checkpoint(store, workspace, session_export, next_request, *, metadata):
    tools = completed_tools(session_export["messages"])
    last_tools = completed_tools([session_export["messages"][-1]]) if session_export["messages"] else []
    if not tools or not any(t["name"] in {"grep", "glob"} for t in last_tools):
        raise ValueError("Checkpoint must follow a completed substantive search")
    workspace_id = store.capture(workspace)
    value = {"schema": CHECKPOINT_SCHEMA, "workspace_snapshot_sha256": workspace_id,
             "session_export": session_export, "provider_request": next_request,
             "completed_tools_sha256": digest(tools), "metadata": metadata,
             "boundary": "post-search/pre-provider", "status": "captured; branch-payload audit pending"}
    value["checkpoint_sha256"] = digest(value)
    return value


def check_quiescent_database(path):
    """No scheduler claims, pending input or credentials in portable snapshots."""
    with sqlite3.connect(f"file:{Path(path).resolve()}?mode=ro", uri=True) as database:
        if database.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise ValueError("OpenCode database integrity check failed")
        if database.execute("SELECT count(*) FROM session_v2 WHERE time_suspended IS NOT NULL").fetchone()[0]:
            raise ValueError("OpenCode still owns execution claims; wait for explicit interruption to settle")
        if database.execute("SELECT count(*) FROM session_pending").fetchone()[0]:
            raise ValueError("Pending inputs cannot silently resume in a restored checkpoint")
        if any(database.execute("SELECT count(*) FROM " + table).fetchone()[0] for table in ("credential", "account", "control_account")):
            raise ValueError("Portable checkpoint cannot include stored credentials")


def save_runtime(server_root, destination, *, checkpoint_sha256, session_id, workspace_snapshot_sha256, version):
    server_root, destination = Path(server_root), Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    database = server_root / "data/opencode/opencode.db"
    check_quiescent_database(database)
    with tempfile.TemporaryDirectory(prefix="contextfish-runtime-backup-") as temporary:
        backup = Path(temporary) / "opencode.db"
        with sqlite3.connect(f"file:{database.resolve()}?mode=ro", uri=True) as source:
            with sqlite3.connect(backup) as target:
                source.backup(target)
        files = {"data/opencode/opencode.db": backup}
        for directory in ("data", "cache", "state", "config"):
            for path in (server_root / directory).rglob("*"):
                relative = path.relative_to(server_root)
                if path.is_symlink():
                    raise ValueError("External/symlinked runtime state is not portable")
                if path.is_file() and relative.as_posix() not in files and path.name not in {"opencode.db-wal", "opencode.db-shm"} and "log" not in relative.parts:
                    files[relative.as_posix()] = path
        manifest = {"schema": "contextfish.opencode-runtime.v1", "checkpoint_sha256": checkpoint_sha256,
                    "session_id": session_id, "workspace_snapshot_sha256": workspace_snapshot_sha256,
                    "opencode_version": version,
                    "files": {name: {"sha256": sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size} for name, path in files.items()},
                    "credentials_included": False, "active_execution_claims": 0, "pending_inputs": 0}
        archive = destination / "runtime.tgz"
        with tarfile.open(archive, "w:gz") as stream:
            for name, path in files.items():
                stream.add(path, arcname=name, recursive=False)
        manifest["archive_sha256"] = sha256(archive.read_bytes()).hexdigest()
        (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        return manifest


def native_generation_audit(capture):
    """Recover native usage after relay failures without re-counting forked history.

    Native records are secondary evidence, not a replacement for provider-wire
    usage. Values retain OpenCode's field names; no pricing or token semantics
    are inferred here. Copied prefix messages share creation times and usage.
    """
    capture = Path(capture)
    database = capture / "server/data/opencode/opencode.db"
    if not database.is_file():
        return {"available": False, "new_unique_native_records": [], "provider_wire_coverage": "unknown"}
    checkpoint_path = capture / "checkpoint.json"
    checkpoint = json.loads(checkpoint_path.read_text()) if checkpoint_path.is_file() else None
    def identity(message):
        return digest({k: message.get(k) for k in ("time", "tokens", "model", "finish")})
    prefix = {identity(m) for m in checkpoint["session_export"]["messages"] if m.get("tokens")} if checkpoint else set()
    records = {}
    with sqlite3.connect(f"file:{database.resolve()}?mode=ro", uri=True) as connection:
        for session, raw in connection.execute("SELECT session_id, data FROM session_message WHERE type = 'assistant'"):
            message = json.loads(raw)
            if not message.get("tokens"):
                continue
            key = identity(message)
            record = records.setdefault(key, {"record_sha256": key, "native_tokens": message["tokens"],
                                              "native_time": message.get("time"), "copied_in_sessions": [],
                                              "in_checkpoint_prefix": key in prefix})
            record["copied_in_sessions"].append(session)
    new = [v for v in records.values() if not v["in_checkpoint_prefix"]]
    return {"available": True, "checkpoint_available": checkpoint is not None,
            "unique_native_records": len(records), "new_unique_native_records": new,
            "new_unique_native_record_count": len(new),
            "provider_wire_coverage": "must compare with relay records; native fields are secondary evidence"}


def restore_runtime(snapshot, destination):
    snapshot, destination = Path(snapshot), Path(destination)
    manifest = json.loads((snapshot / "manifest.json").read_text())
    archive = snapshot / "runtime.tgz"
    if manifest["schema"] != "contextfish.opencode-runtime.v1" or sha256(archive.read_bytes()).hexdigest() != manifest["archive_sha256"]:
        raise ValueError("Runtime snapshot hash/schema mismatch")
    if any(destination.iterdir()):
        raise ValueError("Runtime restore requires a new private server directory")
    with tarfile.open(archive, "r:gz") as stream:
        for item in stream:
            name = Path(item.name)
            if name.is_absolute() or ".." in name.parts or item.issym() or item.islnk() or item.name not in manifest["files"]:
                raise ValueError("Unsafe runtime snapshot entry")
            body = stream.extractfile(item).read()
            expected = manifest["files"][item.name]
            if len(body) != expected["bytes"] or sha256(body).hexdigest() != expected["sha256"]:
                raise ValueError("Runtime object hash mismatch")
            path = destination / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(body)
    for name in manifest["files"]:
        if not (destination / name).is_file():
            raise ValueError("Runtime snapshot file missing")
    check_quiescent_database(destination / "data/opencode/opencode.db")
    return manifest
