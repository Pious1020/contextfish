from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from contextfish.indexer import build_index
from contextfish.rendering import render_snippet
from contextfish.retrieval import retrieve
from contextfish.retrieval_global import (
    RELATIONSHIP_CAP,
    RETRIEVAL_VERSION,
    RETRIEVERS,
    retrieve_global,
)
from contextfish.tokenizer import TokenCounter


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return result.stdout.strip()


def _repo(tmp_path: Path, files: dict[str, str]) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "contextfish@example.invalid")
    _git(repo, "config", "user.name", "Contextfish Tests")
    for rel, source in files.items():
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8", newline="")
    _git(repo, "add", "--all")
    _git(repo, "commit", "-qm", "fixture")
    return repo


def _exact_cost(candidate: dict, counter: TokenCounter) -> int:
    return max(1, counter.count(render_snippet(candidate)) + 2)


def test_preserves_pins_direct_anchors_and_rare_complete_named_bodies(tmp_path: Path) -> None:
    repo = _repo(
        tmp_path,
        {
            "src/pinned.py": "PINNED_VALUE = 4\n",
            "src/direct.py": "def direct_operation(value):\n    return value + 1\n",
            "src/names.py": (
                "def ichunked(iterable):\n"
                "    for value in iterable:\n"
                "        yield value\n"
            ),
        },
    )
    index = build_index(repo)
    counter = TokenCounter()
    baseline = retrieve(
        index,
        "Repair ichunked behavior described in src/direct.py",
        pins=["src/pinned.py"],
        limit=32,
    )
    for candidate in baseline["candidates"]:
        candidate["cost"] = _exact_cost(candidate, counter)
    baseline_before = [dict(candidate) for candidate in baseline["candidates"]]

    result = retrieve_global(
        index,
        "Repair ichunked behavior described in src/direct.py",
        pins=["src/pinned.py"],
        counter=counter,
        baseline=baseline,
        limit=1,
    )
    by_id = {candidate["id"]: candidate for candidate in result["candidates"]}
    index_by_id = {snippet["id"]: snippet for snippet in index["snippets"]}
    pinned = next(item for item in baseline["candidates"] if item.get("mandatory") is True)
    direct_anchors = [
        item for item in baseline["candidates"]
        if any(reason.startswith("task names file src/direct.py") for reason in item["reasons"])
    ]
    body = next(
        item for item in index["snippets"]
        if item.get("path") == "src/names.py" and item.get("kind") == "function"
    )

    assert len(by_id) == 4  # preserved source anchors may exceed a tiny requested cap
    assert {pinned["id"], *(item["id"] for item in direct_anchors), body["id"]} <= set(by_id)
    assert result["retrieval_policy"]["version"] == RETRIEVAL_VERSION
    assert result["retrieval_policy"]["preserved_pin_count"] == 1
    assert result["retrieval_policy"]["preserved_direct_anchor_count"] == len(direct_anchors)
    assert result["retrieval_policy"]["preserved_named_definition_count"] == 1

    for ident in (pinned["id"], *(item["id"] for item in direct_anchors), body["id"]):
        for key in ("id", "path", "start_line", "end_line", "text", "sha256", "kind"):
            assert by_id[ident].get(key) == index_by_id[ident].get(key)
    assert by_id[pinned["id"]]["cost"] == pinned["cost"]
    for direct in direct_anchors:
        assert by_id[direct["id"]]["cost"] == direct["cost"]
    assert by_id[body["id"]]["cost"] == _exact_cost(body, counter)
    assert baseline["candidates"] == baseline_before  # evaluator did not mutate the caller's baseline
    assert result["scorer"]["version"] == "contextfish.evaluator.bm25f.v1"
    assert "all_scored_candidates" not in result
    assert "text" not in result["retrieval_policy"]

    full_result = retrieve_global(
        index,
        "Repair ichunked behavior described in src/direct.py",
        pins=["src/pinned.py"],
        counter=counter,
        baseline=baseline,
        limit=32,
    )
    full_by_id = {candidate["id"]: candidate for candidate in full_result["candidates"]}
    for candidate in baseline["candidates"]:
        if candidate["id"] in full_by_id:
            assert full_by_id[candidate["id"]]["cost"] == candidate["cost"]


def test_global_pool_uses_file_balanced_rounds_under_cap(tmp_path: Path) -> None:
    files = {}
    for path in ("src/one.py", "src/two.py"):
        functions = [
            f"def needle_operation_{number}(value):\n    return value + {number}\n"
            for number in range(8)
        ]
        files[path] = "\n".join(functions)
    repo = _repo(tmp_path, files)
    index = build_index(repo)

    result = retrieve_global(index, "Find the needle operation", limit=4)
    paths = [candidate["path"] for candidate in result["candidates"]]

    assert len(paths) == 4
    assert paths.count("src/one.py") == 2
    assert paths.count("src/two.py") == 2
    assert result["retrieval_policy"]["actual_pool_size"] == 4
    assert result["retrieval_policy"]["scored_candidate_count"] > 4
    assert result["omitted_count"] == result["retrieval_policy"]["scored_candidate_count"] - 4


def test_negated_names_do_not_anchor_unless_diagnostics_repeat_them(tmp_path: Path) -> None:
    repo = _repo(
        tmp_path,
        {
            "src/legacy.py": "def LegacyWriter(value):\n    return value\n",
            "src/current.py": "def CurrentWriter(value):\n    return value\n",
        },
    )
    index = build_index(repo)
    task = "Do not use LegacyWriter; use CurrentWriter."

    task_only = retrieve_global(index, task, limit=0)
    task_paths = {candidate["path"] for candidate in task_only["candidates"]}
    assert task_paths == {"src/current.py"}
    assert task_only["retrieval_policy"]["preserved_named_definition_count"] == 1

    stale_task = retrieve_global(
        index,
        "The LegacyWriter guide is outdated. Use CurrentWriter.",
        limit=0,
    )
    assert {candidate["path"] for candidate in stale_task["candidates"]} == {"src/current.py"}

    diagnostic_override = retrieve_global(
        index,
        task,
        diagnostics="LegacyWriter is named in the failure trace",
        limit=0,
    )
    diagnostic_paths = {candidate["path"] for candidate in diagnostic_override["candidates"]}
    assert diagnostic_paths == {"src/current.py", "src/legacy.py"}
    assert diagnostic_override["retrieval_policy"]["preserved_named_definition_count"] == 2


def test_relationships_are_rebuilt_trusted_endpoint_checked_and_capped() -> None:
    snippets = [
        {
            "id": f"candidate-{number:03d}",
            "path": f"src/module_{number:03d}.py",
            "start_line": 1,
            "end_line": 2,
            "kind": "function",
            "text": f"def target_{number}(value): return target_payload + {number}",
            "defined_symbols": [f"target_{number}"],
            "symbols": [f"target_{number}", "target_payload"],
        }
        for number in range(130)
    ]
    relationships = []
    for left in range(130):
        for right in range(left + 1, 130):
            a, b = snippets[left]["id"], snippets[right]["id"]
            relationships.append({"a": a, "b": b, "kind": "imports", "confidence": "static"})
            relationships.append({"a": b, "b": a, "kind": "references", "confidence": "static"})
    relationships.extend([
        {"a": snippets[0]["id"], "b": snippets[1]["id"], "kind": "imports", "confidence": "unknown"},
        {"a": snippets[0]["id"], "b": "absent", "kind": "imports", "confidence": "static"},
    ])
    index = {"repo": ".", "snippets": snippets, "relationships": relationships}

    result = retrieve_global(index, "Find target_payload", limit=128)
    ids = {candidate["id"] for candidate in result["candidates"]}

    assert len(ids) == 128
    assert len(result["relationships"]) == RELATIONSHIP_CAP
    assert all(edge["a"] in ids and edge["b"] in ids for edge in result["relationships"])
    assert all(edge["confidence"] == "static" for edge in result["relationships"])
    assert result["retrieval_policy"]["pool_relationship_count"] == RELATIONSHIP_CAP
    for candidate in result["candidates"]:
        assert set(candidate["conflicts"]) <= ids


def test_rejects_invalid_limit_and_baseline_candidates() -> None:
    index = {
        "repo": ".",
        "snippets": [{"id": "source", "path": "source.py", "start_line": 1, "end_line": 1,
                      "kind": "function", "text": "def target(): return 1"}],
        "relationships": [],
    }
    with pytest.raises(ValueError, match="non-negative integer"):
        retrieve_global(index, "target", limit=True)
    with pytest.raises(ValueError, match="refer to indexed source snippets"):
        retrieve_global(index, "target", baseline={"candidates": [{"id": "missing"}]})


def test_policy_registry_names_the_opt_in_global_retriever() -> None:
    assert RETRIEVERS == ("baseline", "bm25-global")
