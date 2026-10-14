from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from contextfish.indexer import build_index
from contextfish.retrieval import RETRIEVAL_VERSION, retrieve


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


def _by_path(result: dict, path: str) -> list[dict]:
    return [item for item in result["candidates"] if item["path"] == path]


def test_diagnostic_line_anchors_survive_optional_pool_truncation(tmp_path: Path) -> None:
    repo = _repo(
        tmp_path,
        {
            "src/core.py": (
                "def normalize_user_value(value):\n"
                "    return value.strip().lower()\n\n"
                "def unrelated_one():\n    return 'normalize'\n\n"
                "def unrelated_two():\n    return 'normalize'\n"
            ),
            "src/other.py": (
                "def normalize_user_value_again(value):\n"
                "    return value\n\n"
                "def normalize_user_value_third(value):\n"
                "    return value\n"
            ),
            "README.md": "The normalize operation changes user values.\n",
        },
    )
    index = build_index(repo)
    result = retrieve(
        index,
        task="normalize user values before storage",
        diagnostics='Traceback: File "src/core.py", line 2, in normalize_user_value',
        limit=2,
    )
    assert len(result["candidates"]) == 2
    assert _by_path(result, "src/core.py")
    assert any("diagnostic points to src/core.py:2" in reason for item in _by_path(result, "src/core.py") for reason in item["reasons"])
    assert result["omitted_count"] > 0
    assert all(item["kind"] != "file" for item in result["candidates"])


def test_pins_include_explicit_untracked_whole_file_and_are_mandatory(tmp_path: Path) -> None:
    repo = _repo(tmp_path, {"src/known.py": "def known():\n    return 1\n"})
    untracked = repo / "scratch.py"
    untracked.write_text("# explicit scratch file\ndef scratch():\n    return 2\n", encoding="utf-8")
    index = build_index(repo, include_paths=["scratch.py"])
    result = retrieve(index, task="", pins=["scratch.py"], limit=1)
    assert len(result["candidates"]) == 1
    pinned = result["candidates"][0]
    assert pinned["mandatory"] is True
    assert pinned["kind"] == "file"
    assert pinned["path"] == "scratch.py"
    assert pinned["text"] == untracked.read_text(encoding="utf-8")
    assert pinned["start_line"] == 1 and pinned["end_line"] == 3
    assert pinned["reasons"] == ["explicitly pinned whole file scratch.py"]


def test_missing_pin_fails_with_guidance_to_explicitly_index_untracked_file(tmp_path: Path) -> None:
    repo = _repo(tmp_path, {"tracked.py": "value = 1\n"})
    (repo / "scratch.py").write_text("value = 2\n", encoding="utf-8")
    index = build_index(repo)
    with pytest.raises(ValueError, match=r"build_index\(include_paths=\.\.\.\)"):
        retrieve(index, task="", pins=["scratch.py"])


def test_overlapping_candidates_report_symmetric_conflicts_for_pinned_file(tmp_path: Path) -> None:
    repo = _repo(
        tmp_path,
        {"src/special.py": "def special_token(value):\n    return value\n"},
    )
    index = build_index(repo)
    result = retrieve(index, task="special_token", pins=["src/special.py"], limit=8)
    pinned = next(item for item in result["candidates"] if item["kind"] == "file")
    function = next(item for item in result["candidates"] if item["kind"] == "function")
    assert function["id"] in pinned["conflicts"]
    assert pinned["id"] in function["conflicts"]
    for item in result["candidates"]:
        assert set(item["conflicts"]) <= {candidate["id"] for candidate in result["candidates"]}
        assert item["value"] >= 0
        assert all(isinstance(cover, str) for cover in item["covers"])


def test_test_and_import_relationships_have_transparent_reasons_and_pool_local_ids(tmp_path: Path) -> None:
    repo = _repo(
        tmp_path,
        {
            "src/calc.py": "def compute_total(values):\n    return sum(values)\n",
            "tests/test_calc.py": (
                "from src.calc import compute_total\n\n"
                "def test_compute_total():\n"
                "    assert compute_total([1, 2]) == 3\n"
            ),
        },
    )
    index = build_index(repo)
    result = retrieve(index, task="compute_total returns the wrong total", limit=24)
    ids = {item["id"] for item in result["candidates"]}
    assert result["relationships"]
    assert all(edge["a"] in ids and edge["b"] in ids for edge in result["relationships"])
    assert all(isinstance(edge["bonus"], int) and edge["bonus"] >= 0 for edge in result["relationships"])
    assert any("test" in reason for item in result["candidates"] for reason in item["reasons"])
    assert any("imports indexed implementation" in reason for item in result["candidates"] for reason in item["reasons"])


def test_candidate_pool_is_capped_at_128_and_limit_validation_is_clear(tmp_path: Path) -> None:
    files = {f"src/module_{i}.py": f"def normalize_{i}(value):\n    return value\n" for i in range(150)}
    repo = _repo(tmp_path, files)
    index = build_index(repo)
    result = retrieve(index, task="normalize value", limit=500)
    assert len(result["candidates"]) <= 128
    assert result["omitted_count"] > 0
    assert len({item["path"] for item in result["candidates"]}) == len(result["candidates"])
    with pytest.raises(ValueError, match="non-negative integer"):
        retrieve(index, task="normalize", limit=-1)


def test_exact_identifier_boost_requires_code_identifier_not_stopword_or_comment(tmp_path: Path) -> None:
    repo = _repo(
        tmp_path,
        {
            "src/comment_only.cpp": "// NNUE main search evaluation network.\nint ordinary_value = 0;\n",
            "src/actual_symbol.cpp": "int NNUE = 1;\n",
            "src/string_only.cpp": 'const char *value = "NNUE";\n',
            "src/main.cpp": "int main() { return 0; }\n",
            ".gitignore": "# neural network for NNUE evaluation\n**/*.nnue\n",
        },
    )
    index = build_index(repo)
    result = retrieve(index, task="NNUE main search evaluation network", limit=16)
    by_path = {item["path"]: item for item in result["candidates"]}

    assert "contains exact identifier(s): NNUE" in by_path["src/actual_symbol.cpp"]["reasons"]
    if "src/comment_only.cpp" in by_path:
        assert not any("contains exact identifier" in reason for reason in by_path["src/comment_only.cpp"]["reasons"])
    assert not any("contains exact identifier" in reason for reason in by_path["src/main.cpp"]["reasons"])
    assert "src/string_only.cpp" not in by_path
    assert ".gitignore" not in by_path
    assert "main" not in by_path["src/actual_symbol.cpp"]["covers"]
    if "src/comment_only.cpp" in by_path:
        assert "nnue" not in by_path["src/comment_only.cpp"]["covers"]
    assert ".gitignore" not in by_path


def test_repository_frequency_and_comment_signal_are_explained_and_bounded(tmp_path: Path) -> None:
    repo = _repo(
        tmp_path,
        {
            "src/rare.cpp": "int rare_accumulator = 1;\n",
            "src/common.cpp": "int common_value = 1;\n",
            "src/comment.cpp": "// rare_accumulator common_value third_concept\nint unrelated_value = 1;\n",
        },
    )
    index = build_index(repo)
    result = retrieve(index, task="rare_accumulator common_value third_concept", limit=16)
    by_path = {item["path"]: item for item in result["candidates"]}

    rare = by_path["src/rare.cpp"]
    comment = by_path["src/comment.cpp"]
    assert rare["value"] > comment["value"]
    assert "rare_accumulator" in rare["covers"]
    assert "rare_accumulator" not in comment["covers"]
    assert any("higher-information repository terms" in reason for reason in rare["reasons"])
    assert all(0 <= item["value"] <= 1000 for item in result["candidates"])


def test_unknown_relationship_edges_do_not_expand_the_candidate_pool(tmp_path: Path) -> None:
    repo = _repo(
        tmp_path,
        {
            "src/target.py": "def calculate_total(values):\n    return sum(values)\n",
            "src/unrelated.py": "def unrelated_operation():\n    return 0\n",
        },
    )
    index = build_index(repo)
    target = next(item for item in index["snippets"] if item.get("path") == "src/target.py" and item.get("kind") == "function")
    unrelated = next(item for item in index["snippets"] if item.get("path") == "src/unrelated.py" and item.get("kind") == "function")
    index["relationships"].append({
        "a": target["id"],
        "b": unrelated["id"],
        "kind": "references",
        "confidence": "unknown",
    })
    index["relationships"].append({
        "a": target["id"],
        "b": unrelated["id"],
        "kind": "references",
    })

    result = retrieve(index, task="calculate_total", limit=16)
    ids = {item["id"] for item in result["candidates"]}
    assert target["id"] in ids
    assert unrelated["id"] not in ids
    assert not result["relationships"]


def test_syntax_inferred_relationships_keep_confidence_and_caveated_reasons() -> None:
    index = {
        "repo": ".",
        "snippets": [
            {
                "id": "caller",
                "path": "src/caller.cpp",
                "start_line": 1,
                "end_line": 1,
                "kind": "function",
                "text": "int call() { return compute(); }",
                "symbols": ["call", "compute"],
                "defined_symbols": ["call"],
                "references": ["compute"],
            },
            {
                "id": "callee",
                "path": "src/callee.cpp",
                "start_line": 1,
                "end_line": 1,
                "kind": "function",
                "text": "int compute() { return 1; }",
                "symbols": ["compute"],
                "defined_symbols": ["compute"],
                "references": [],
            },
        ],
        "relationships": [{
            "a": "caller",
            "b": "callee",
            "kind": "references",
            "confidence": "syntax_inferred_unique_local_name",
        }],
    }

    result = retrieve(index, task="call()", limit=8)
    callee = next(item for item in result["candidates"] if item["id"] == "callee")
    assert result["relationships"][0]["confidence"] == "syntax_inferred_unique_local_name"
    assert any("syntax-inferred reference" in reason for reason in callee["reasons"])
    assert not any("resolved" in reason for reason in callee["reasons"])


def test_prose_period_does_not_mark_lowercase_word_as_exact_identifier() -> None:
    index = {
        "repo": ".",
        "snippets": [{
            "id": "score-logic",
            "path": "src/score.cpp",
            "start_line": 1,
            "end_line": 1,
            "kind": "function",
            "text": "int compute() { int logic = score; return logic; }",
            "symbols": ["compute", "logic", "score"],
            "defined_symbols": ["compute"],
            "references": ["logic", "score"],
        }],
    }

    result = retrieve(index, task="score. logic")
    assert len(result["candidates"]) == 1
    assert not any("contains exact identifier" in reason for reason in result["candidates"][0]["reasons"])


def test_star_include_fanout_does_not_inflate_or_displace_code_candidates() -> None:
    include = {
        "id": "common-include",
        "path": "src/caller.cpp",
        "start_line": 1,
        "end_line": 1,
        "kind": "include",
        "text": '#include "shared.hpp"\n',
        "symbols": [],
        "defined_symbols": [],
        "references": [],
    }
    caller = {
        "id": "caller",
        "path": "src/caller.cpp",
        "start_line": 2,
        "end_line": 2,
        "kind": "function",
        "text": "int caller() { return focus_handler() + sharedDispatch() + render() + engine; }",
        "symbols": ["caller", "focus_handler", "sharedDispatch", "render", "engine"],
        "defined_symbols": ["caller"],
        "references": ["focus_handler", "sharedDispatch", "render", "engine"],
    }
    definition = {
        "id": "focus-definition",
        "path": "include/shared.hpp",
        "start_line": 1,
        "end_line": 1,
        "kind": "declaration",
        "text": "int focus_handler() { return sharedDispatch() + render() + engine; }",
        "symbols": ["focus_handler", "sharedDispatch", "render", "engine"],
        "defined_symbols": ["focus_handler"],
        "references": ["sharedDispatch", "render", "engine"],
    }
    fillers = [
        {
            "id": f"filler-{i}",
            "path": "include/shared.hpp",
            "start_line": i + 2,
            "end_line": i + 2,
            "kind": "declaration",
            "text": f"int filler_{i}() {{ return sharedDispatch() + render() + engine; }}",
            "symbols": [f"filler_{i}", "sharedDispatch", "render", "engine"],
            "defined_symbols": [f"filler_{i}"],
            "references": ["sharedDispatch", "render", "engine"],
        }
        for i in range(125)
    ]
    targets = [definition, *fillers]
    relationships = [
        {
            "a": include["id"],
            "b": item["id"],
            "kind": "imports",
            "confidence": "local_include",
        }
        for item in targets
    ]
    relationships.append({
        "a": caller["id"],
        "b": definition["id"],
        "kind": "references",
        "confidence": "syntax_inferred_unique_local_name",
    })

    result = retrieve(
        {"repo": ".", "snippets": [include, caller, *targets], "relationships": relationships},
        task="focus_handler sharedDispatch render engine",
        limit=500,
    )
    by_id = {item["id"]: item for item in result["candidates"]}

    assert len(result["candidates"]) == 128
    assert {"caller", "focus-definition", "common-include"} <= set(by_id)
    assert by_id["common-include"]["value"] == 12
    assert by_id["common-include"]["value"] < by_id["caller"]["value"]
    assert len(by_id["common-include"]["reasons"]) <= 3
    assert any(edge["a"] == "common-include" and edge["b"] == "focus-definition" for edge in result["relationships"])


def test_common_code_match_does_not_seed_relationship_expansion(tmp_path: Path) -> None:
    repo = _repo(
        tmp_path,
        {
            "src/target.py": "def run():\n    return 1\n",
            "src/unrelated.py": "def unrelated_operation():\n    return 0\n",
        },
    )
    index = build_index(repo)
    target = next(item for item in index["snippets"] if item.get("path") == "src/target.py" and item.get("kind") == "function")
    unrelated = next(item for item in index["snippets"] if item.get("path") == "src/unrelated.py" and item.get("kind") == "function")
    index["relationships"].append({
        "a": target["id"],
        "b": unrelated["id"],
        "kind": "references",
        "confidence": "static",
    })

    result = retrieve(index, task="run", limit=16)
    ids = {item["id"] for item in result["candidates"]}
    assert target["id"] in ids
    assert unrelated["id"] not in ids
    assert not result["relationships"]


def test_partial_snippets_only_use_syntax_metadata_witnessed_in_visible_text() -> None:
    index = {
        "repo": ".",
        "snippets": [{
            "id": "partial-function",
            "path": "src/partial.cpp",
            "start_line": 1,
            "end_line": 1,
            "kind": "function",
            "text": "int process() { return visible_symbol; }",
            "partial": True,
            "symbols": ["process", "visible_symbol", "hidden_symbol"],
            "defined_symbols": ["process", "hidden_symbol"],
            "references": ["visible_symbol", "hidden_symbol"],
        }],
    }

    hidden = retrieve(index, task="hidden_symbol")
    visible = retrieve(index, task="visible_symbol")

    assert hidden["candidates"] == []
    assert len(visible["candidates"]) == 1
    assert "visible_symbol" in visible["candidates"][0]["covers"]
    assert "hidden_symbol" not in visible["candidates"][0]["covers"]
    assert visible["scorer"]["version"] == RETRIEVAL_VERSION

