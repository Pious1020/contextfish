"""Real source transitions and repeated full-request transport semantics."""
from copy import deepcopy
import subprocess

import pytest

from bench.neural.repeated import RepeatedIntervention
from contextfish.neural.candidates import candidates
from contextfish.neural.contract import text_hash


def repository(tmp_path):
    (tmp_path / "module.py").write_text("def target(x):\n    return helper(x) + 1\n\ndef helper(x):\n    return x * 2\n")
    (tmp_path / "test_module.py").write_text("from module import target\n\ndef test_target():\n    assert target(2) == 5\n")
    (tmp_path / "broken.py").write_text("def incomplete(:\n    meaningful_body = target(2)\n")
    subprocess.run(["git", "init", "--quiet", str(tmp_path)], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "add", "."], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                    "-c", "commit.gpgSign=false", "commit", "--quiet", "-m", "fixture"], check=True)
    return tmp_path


def search(call, pattern):
    return [{"type": "function_call", "call_id": call, "name": "grep", "arguments": '{"pattern":"' + pattern + '"}'},
            {"type": "function_call_output", "call_id": call, "output": "module.py:1: def target(x):\n"}]


def test_candidate_pool_keeps_exact_bodies_parse_failures_and_untracked_edits(tmp_path):
    root = repository(tmp_path)
    (root / "new.py").write_text("def new_target():\n    return target(4)\n")
    pool, metadata = candidates(root, "Fix target()", "target|meaningful_body", limit=32)
    assert any(s.kind == "function" and "def target(" in s.text for s in pool)
    assert any(s.path == "broken.py" and not s.complete for s in pool)
    assert any(s.path == "new.py" for s in pool)
    for source in pool:
        original = (root / source.path).read_text()
        assert source.source_sha256 == text_hash(original)
        assert source.text == "".join(original.splitlines(keepends=True)[source.start_line - 1:source.end_line])
    previous = metadata["source_snapshot_sha256"]
    (root / "module.py").write_text((root / "module.py").read_text().replace("+ 1", "+ 3"))
    assert candidates(root, "Fix target()", "target")[1]["source_snapshot_sha256"] != previous


def test_repeated_search_replaces_pack_and_empty_action_removes_it(tmp_path):
    root = repository(tmp_path)
    positions = []

    def select(position, metadata):
        positions.append(position)
        choices = [i for i, s in enumerate(position.candidates) if s.path == "module.py" and s.kind == "function"]
        return {"selected": [choices[0]] if len(positions) == 1 else []}

    intervention = RepeatedIntervention(root, "Fix target()", selector=select)
    first = {"input": search("one", "target")}
    native = deepcopy(first)
    report = intervention.apply(first)
    assert report["decision_index"] == 0 and "[CONTEXTFISH SOURCE:" in first["input"][-1]["output"]
    assert intervention.apply(first) is None  # idempotent even on an augmented copy
    again = deepcopy(native)
    assert intervention.apply(again) is None
    assert again == first
    second = {"input": deepcopy(native["input"]) + search("two", "helper")}
    second_native = deepcopy(second)
    assert intervention.apply(second)["decision_index"] == 1
    assert second == second_native  # explicit empty action, old attachment removed
    assert positions[1].historical and positions[1].visibility == "unknown"
    assert len(positions) == 2
    with pytest.raises(ValueError, match="retained provider state"):
        intervention.apply({"previous_response_id": "hidden-remote-history", "input": []})


def test_repeated_pack_invalidates_on_source_mutation(tmp_path):
    root = repository(tmp_path)

    def select(position, metadata):
        return {"selected": [next(i for i, s in enumerate(position.candidates) if s.path == "module.py" and s.kind == "function")]}

    intervention = RepeatedIntervention(root, "Fix target()", selector=select)
    native = {"input": search("one", "target")}
    intervention.apply(deepcopy(native))
    (root / "module.py").write_text("# source changed\n")
    request = deepcopy(native)
    assert "invalidated" in intervention.apply(request)["source_integrity"]
    assert request == native and intervention.attachment == ""
