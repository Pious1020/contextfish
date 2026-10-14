"""Checkpoint restorations must preserve effects and reject unsafe replay state."""
from copy import deepcopy
import json
import os
import sqlite3

import pytest

from bench.neural.checkpoints import WorkspaceStore, completed_tools, own_workspace, truncate_after_search
from contextfish.neural.contract import text_hash


def test_workspace_restore_preserves_dirty_files_modes_and_removes_branch_effects(tmp_path):
    workspace = own_workspace(tmp_path / "workspace")
    (workspace / "src").mkdir()
    file = workspace / "src/tool.py"
    file.write_bytes(b"#!/usr/bin/python\nprint('dirty checkpoint')\n")
    file.chmod(0o755)
    (workspace / "link.py").symlink_to("src/tool.py")
    store = WorkspaceStore(tmp_path / "store")
    original = file.stat()
    checkpoint = store.capture(workspace)
    file.write_text("branch mutation")
    (workspace / "new-side-effect.txt").write_text("must disappear")
    store.restore(checkpoint)
    assert file.read_bytes() == b"#!/usr/bin/python\nprint('dirty checkpoint')\n"
    assert file.stat().st_mode & 0o777 == 0o755
    assert file.stat().st_mtime_ns == original.st_mtime_ns
    assert (workspace / "link.py").is_symlink()
    assert not (workspace / "new-side-effect.txt").exists()
    assert store.capture(workspace) == checkpoint


def test_corrupt_snapshot_or_replaced_workspace_fails_before_removing_files(tmp_path):
    workspace = own_workspace(tmp_path / "workspace")
    (workspace / "x").write_text("original")
    store = WorkspaceStore(tmp_path / "store")
    checkpoint = store.capture(workspace)
    manifest = json.loads((store.root / (checkpoint + ".json")).read_text())
    entry = next(e for e in manifest["entries"] if e["path"] == "x")
    h = entry["sha256"]
    (store.root / "objects" / h[:2] / h[2:]).write_text("corrupted")
    (workspace / "precious").write_text("branch evidence")
    with pytest.raises(ValueError, match="Corrupted"):
        store.restore(checkpoint)
    assert (workspace / "precious").read_text() == "branch evidence"
    (workspace / ".contextfish-owned-workspace").write_text("replacement owner")
    with pytest.raises(ValueError, match="unowned"):
        store.restore(checkpoint)


def test_external_symlinks_and_live_tools_are_not_replayable(tmp_path):
    workspace = own_workspace(tmp_path / "workspace")
    outside = tmp_path / "outside"
    outside.write_text("outside")
    (workspace / "escape").symlink_to(outside)
    with pytest.raises(ValueError, match="External workspace symlink"):
        WorkspaceStore(tmp_path / "store").capture(workspace)
    with pytest.raises(ValueError, match="unsettled tool"):
        completed_tools([{"content": [{"type": "tool", "id": "call", "name": "shell", "state": {"status": "running"}}]}])


def test_search_prefix_excludes_later_mutations_but_retains_completed_tool_identity():
    tool = {"type": "tool", "id": "original-search-call", "name": "grep", "state": {"status": "completed", "input": {"pattern": "x"}, "content": []}}
    export = {"info": {}, "messages": [{"type": "user", "text": "task"},
              {"type": "assistant", "time": {"completed": 10}, "content": [tool]},
              {"type": "assistant", "content": [{"type": "tool", "name": "edit", "state": {"status": "running"}}]}]}
    prefix = truncate_after_search(export, "original-search-call")
    assert len(prefix["messages"]) == 2
    assert completed_tools(prefix["messages"]) == [{k: tool[k] for k in ("id", "name", "state")}]
    prefix["messages"][1]["content"][0]["id"] = "changed copy"
    assert export["messages"][1]["content"][0]["id"] == "original-search-call"


def test_confirmation_source_and_cross_repository_duplicates_cannot_enter_training(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("tokenizers")
    from bench.neural.train import read_corpus
    text = "def f():\n    return 1\n"
    row = {"repository": "astropy/astropy", "base_commit": "0" * 40, "text": text,
           "source_sha256": text_hash(text), "split": "train", "verified_checkpoint_source": True}
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="Reserved confirmation"):
        read_corpus(corpus)
    a, b = {**row, "repository": "train/repo"}, {**row, "repository": "validation/repo", "split": "validation"}
    corpus.write_text(json.dumps(a) + "\n" + json.dumps(b) + "\n")
    with pytest.raises(ValueError, match="duplicate source crosses partitions"):
        read_corpus(corpus)


def test_runtime_roundtrip_preserves_database_and_rejects_active_or_corrupt_state(tmp_path):
    from bench.neural.checkpoints import check_quiescent_database, save_runtime, restore_runtime
    root = tmp_path / "runtime"
    database = root / "data/opencode/opencode.db"
    database.parent.mkdir(parents=True)
    with sqlite3.connect(database) as connection:
        connection.executescript("CREATE TABLE session_v2 (id TEXT, time_suspended INTEGER);"
                                 "CREATE TABLE session_pending (id TEXT);"
                                 "CREATE TABLE credential (id TEXT); CREATE TABLE account (id TEXT);"
                                 "CREATE TABLE control_account (id TEXT);"
                                 "INSERT INTO session_v2 VALUES ('frozen', NULL);")
    (root / "state").mkdir()
    (root / "state/provider.json").write_text('{"cursor":"observable"}')
    manifest = save_runtime(root, tmp_path / "snapshot", checkpoint_sha256="c" * 64,
                            session_id="frozen", workspace_snapshot_sha256="d" * 64, version="test")
    restored = tmp_path / "restored"
    restored.mkdir()
    assert restore_runtime(tmp_path / "snapshot", restored) == manifest
    assert (restored / "state/provider.json").read_bytes() == (root / "state/provider.json").read_bytes()
    with sqlite3.connect(restored / "data/opencode/opencode.db") as connection:
        assert connection.execute("SELECT id FROM session_v2").fetchone() == ("frozen",)
        connection.execute("UPDATE session_v2 SET time_suspended = 123")
    with pytest.raises(ValueError, match="execution claims"):
        check_quiescent_database(restored / "data/opencode/opencode.db")
    with sqlite3.connect(database) as connection:
        connection.execute("INSERT INTO credential VALUES ('never-portable')")
    with pytest.raises(ValueError, match="credentials"):
        check_quiescent_database(database)
    archive = tmp_path / "snapshot/runtime.tgz"
    archive.write_bytes(archive.read_bytes() + b"corruption")
    target = tmp_path / "corrupt-target"
    target.mkdir()
    with pytest.raises(ValueError, match="hash/schema"):
        restore_runtime(tmp_path / "snapshot", target)
    assert not list(target.iterdir())


def test_held_fork_audit_detects_bypassed_provider_or_reexecuted_tools():
    from bench.neural.live_checkpoint import fork_generation_audit
    before={"messages":[{"id":"old","type":"assistant","content":[],"tokens":{"output":12}}]}
    held={"id":"new","type":"assistant","content":[],"finish":"error"}
    audit=fork_generation_audit(before,{"messages":before["messages"]+[held]})
    assert audit["no_unlogged_provider_generation"] and audit["completed_tools_unchanged"]
    generated={**held,"tokens":{"output":9}}
    assert not fork_generation_audit(before,{"messages":before["messages"]+[generated]})["no_unlogged_provider_generation"]
    tool={"type":"tool","id":"reexecuted","name":"shell","state":{"status":"completed","input":{},"content":[]}}
    executed={**held,"content":[tool]}
    audit=fork_generation_audit(before,{"messages":before["messages"]+[executed]})
    assert not audit["no_unlogged_provider_generation"] and not audit["completed_tools_unchanged"]
