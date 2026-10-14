from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from contextfish.indexer import build_index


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


def _snippet(index: dict, path: str, kind: str, symbol: str | None = None) -> dict:
    found = [
        item
        for item in index["snippets"]
        if item["path"] == path
        and item["kind"] == kind
        and (symbol is None or symbol in item.get("defined_symbols", []))
    ]
    assert found, (path, kind, symbol)
    return found[0]


def _assert_exact_source_spans(index: dict) -> None:
    root = Path(index["repo"])
    for item in index["snippets"]:
        source = (root / item["path"]).read_bytes().decode("utf-8").splitlines(keepends=True)
        expected = "".join(source[item["start_line"] - 1:item["end_line"]])
        assert item["text"] == expected, (item["path"], item["kind"], item["start_line"], item["end_line"])


def test_indexes_git_tracked_decorated_definitions_imports_and_exact_spans(tmp_path: Path) -> None:
    repo = _repo(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/helpers.py": "def normalize(value: str) -> str:\n    return value.strip()\n",
            "pkg/service.py": (
                "from .helpers import normalize\n\n"
                "def decorate(fn):\n    return fn\n\n"
                "@decorate\n"
                "def process_value(\n    value: str, *, strict: bool = True\n) -> str:\n"
                "    if strict:\n        value = value.strip()\n"
                "    return normalize(value)\n"
            ),
            "tests/test_service.py": (
                "from pkg.service import process_value\n\n"
                "def test_process_value():\n"
                "    assert process_value(' hi ') == 'hi'\n"
            ),
            "notes.md": "# Service behavior\nNormalize values before returning them.\n",
        },
    )

    index = build_index(repo)
    assert index["schema"] == "contextfish.index.v1"
    assert "pkg/service.py" in index["files"]
    assert "pkg/service.py" == _snippet(index, "pkg/service.py", "function", "process_value")["path"]

    process = _snippet(index, "pkg/service.py", "function", "process_value")
    assert process["start_line"] == 6  # includes the decorator
    assert process["signature"].startswith("@decorate\ndef process_value(")
    assert "value: str" in process["signature"]
    assert "normalize" in process["references"]
    assert process["sha256"] == hashlib.sha256((repo / process["path"]).read_bytes()).hexdigest()
    signature = _snippet(index, "pkg/service.py", "signature", "process_value")
    assert "normalize" not in signature["symbols"]  # body-only references don't leak into signatures
    assert signature["references"] == []

    imports = _snippet(index, "pkg/service.py", "import")
    assert imports["imports"][0]["module"] == "helpers"
    assert imports["imports"][0]["resolution"] == "resolved"
    assert any(edge["a"] == imports["id"] and edge["kind"] == "imports" for edge in index["relationships"])
    snippet_by_id = {item["id"]: item for item in index["snippets"]}
    assert any(
        edge["kind"] == "test_reference"
        and edge["b"] == process["id"]
        and snippet_by_id[edge["a"]]["path"] == "tests/test_service.py"
        for edge in index["relationships"]
    )
    assert index["files"]["pkg/service.py"]["module"] == "pkg.service"
    _assert_exact_source_spans(index)


def test_python_bom_and_crlf_spans_preserve_raw_utf8_source(tmp_path: Path) -> None:
    repo = _repo(
        tmp_path,
        {
            "src/crlf.py": (
                "\ufeff@trace\r\n"
                "def read_value(value: str) -> str:\r\n"
                "    return value\r\n"
            ),
        },
    )
    index = build_index(repo)
    function = _snippet(index, "src/crlf.py", "function", "read_value")
    assert function["text"].startswith("\ufeff@trace\r\n")
    assert "\r\n" in function["text"]
    signature = _snippet(index, "src/crlf.py", "signature", "read_value")
    assert signature["text"].endswith("-> str:\r\n")
    _assert_exact_source_spans(index)


def test_ambiguous_imported_symbol_is_marked_unknown_without_a_guessed_edge(tmp_path: Path) -> None:
    repo = _repo(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/client.py": "from pkg import Token\n\ndef make():\n    return Token()\n",
            "pkg/models.py": "class Token:\n    pass\n",
            "pkg/other.py": "class Token:\n    pass\n",
        },
    )
    index = build_index(repo)
    import_snippet = _snippet(index, "pkg/client.py", "import")
    # The package itself resolves, but it does not statically export Token and
    # the spelling occurs in two other modules. Leave that import unknown.
    assert import_snippet["imports"][0]["resolution"] == "unknown"
    target_ids = {
        item["id"]
        for item in index["snippets"]
        if item["kind"] == "class" and "Token" in item.get("defined_symbols", [])
    }
    guessed = [edge for edge in index["relationships"] if edge["a"] == import_snippet["id"] and edge["b"] in target_ids]
    assert guessed == []
    assert any(link.get("a") == import_snippet["id"] and link.get("name") == "Token" for link in index["unknown_links"])

    # The direct imported module resolution is valid; references by the
    # duplicate spelling in code remain ambiguous and are not emitted as
    # unique-symbol caller edges.
    make = _snippet(index, "pkg/client.py", "function", "make")
    assert not any(edge["a"] == make["id"] and edge["kind"] == "references" and edge["b"] in target_ids for edge in index["relationships"])


def test_caller_edges_require_import_bindings_and_respect_local_shadowing(tmp_path: Path) -> None:
    repo = _repo(
        tmp_path,
        {
            "src/parser.py": "def parse_count(value):\n    return int(value)\n",
            "src/use_parser.py": (
                "from src.parser import parse_count\n\n"
                "def imported_caller():\n    return parse_count('4')\n\n"
                "def shadowed_caller(parse_count):\n    return parse_count('4')\n"
            ),
            "src/unrelated.py": "def unbound_caller(parse_count):\n    return parse_count('4')\n",
        },
    )
    index = build_index(repo)
    by_id = {item["id"]: item for item in index["snippets"]}
    implementation = _snippet(index, "src/parser.py", "function", "parse_count")
    imported = _snippet(index, "src/use_parser.py", "function", "imported_caller")
    shadowed = _snippet(index, "src/use_parser.py", "function", "shadowed_caller")
    unbound = _snippet(index, "src/unrelated.py", "function", "unbound_caller")

    edges = index["relationships"]
    assert any(edge["a"] == imported["id"] and edge["b"] == implementation["id"] and edge["kind"] == "references" for edge in edges)
    assert not any(edge["a"] == shadowed["id"] and edge["b"] == implementation["id"] for edge in edges)
    assert not any(edge["a"] == unbound["id"] and edge["b"] == implementation["id"] for edge in edges)
    unknown = [link for link in index["unknown_links"] if link.get("a") in {shadowed["id"], unbound["id"]}]
    assert {by_id[link["a"]]["qualified_name"] for link in unknown} == {"shadowed_caller", "unbound_caller"}


def test_tracks_only_git_files_by_default_and_adds_explicit_untracked_paths(tmp_path: Path) -> None:
    repo = _repo(tmp_path, {"tracked.py": "def tracked():\n    return 1\n"})
    (repo / "scratch.py").write_text("def scratch():\n    return 2\n", encoding="utf-8")
    (repo / "node_modules" / "dep").mkdir(parents=True)
    (repo / "node_modules" / "dep" / "hidden.py").write_text("def secret():\n    pass\n", encoding="utf-8")

    default = build_index(repo)
    assert "tracked.py" in default["files"]
    assert "scratch.py" not in default["files"]
    assert "node_modules/dep/hidden.py" not in default["files"]

    explicit = build_index(repo, include_paths=["scratch.py"])
    assert explicit["files"]["scratch.py"]["tracked"] is False
    assert explicit["files"]["scratch.py"]["explicit"] is True
    assert any(item["path"] == "scratch.py" and item["kind"] == "file" for item in explicit["snippets"])


def test_content_hash_invalidates_changed_source_and_warm_build_reuses_unchanged_files(tmp_path: Path) -> None:
    repo = _repo(
        tmp_path,
        {
            "a.py": "def alpha():\n    return 'old'\n",
            "b.py": "def beta():\n    return 2\n",
        },
    )
    cold = build_index(repo)
    warm = build_index(repo)
    assert warm["stats"]["cache_reused_files"] == 2
    assert [item["id"] for item in cold["snippets"]] == [item["id"] for item in warm["snippets"]]

    (repo / "a.py").write_text("def alpha():\n    return 'new'\n", encoding="utf-8")
    changed = build_index(repo)
    assert changed["files"]["a.py"]["sha256"] != cold["files"]["a.py"]["sha256"]
    assert _snippet(changed, "a.py", "function", "alpha")["id"] != _snippet(cold, "a.py", "function", "alpha")["id"]
    assert changed["stats"]["cache_reused_files"] == 1


def test_syntax_error_uses_bounded_fallback_and_reports_the_reason(tmp_path: Path) -> None:
    repo = _repo(
        tmp_path,
        {
            "broken.py": "def broken(:\n" + "# line\n" * 130,
        },
    )
    index = build_index(repo)
    assert index["files"]["broken.py"]["fallback"] is True
    assert any("bounded text fallback" in warning for warning in index["warnings"])
    fallback = [item for item in index["snippets"] if item["path"] == "broken.py" and item["kind"] == "fallback"]
    assert len(fallback) >= 2
    assert all(len(item["text"]) <= 12_000 for item in fallback)
    _assert_exact_source_spans(index)


def test_worktree_cache_is_written_to_worktree_git_dir_and_never_indexed(tmp_path: Path) -> None:
    repo = _repo(tmp_path, {"module.py": "def value():\n    return 3\n"})
    worktree = tmp_path / "linked"
    _git(repo, "worktree", "add", "--detach", str(worktree), "HEAD")
    index = build_index(worktree)
    git_dir = Path(_git(worktree, "rev-parse", "--absolute-git-dir"))
    cache = git_dir / "contextfish" / "index-v1.json"
    assert cache.exists()
    assert Path(index["repo"]) == worktree.resolve()
    assert not any("contextfish" in item["path"] for item in index["snippets"])
    cached = json.loads(cache.read_text(encoding="utf-8"))
    assert cached["schema"] == index["schema"]


def test_cpp_syntax_indexing_preserves_spans_and_resolves_only_local_include_names(tmp_path: Path) -> None:
    repo = _repo(
        tmp_path,
        {
            "include/api.hpp": (
                "#pragma once\r\n"
                "namespace engine {\r\n"
                "struct Position { int file; };\r\n"
                "int parse(Position const& position);\r\n"
                "}\r\n"
            ),
            "src/use.cpp": (
                "\ufeff#include \"../include/api.hpp\"\r\n"
                "// boilerplate_comment_only\r\n"
                "const char* label = \"string_literal_only\";\r\n"
                "namespace engine {\r\n"
                "int run() { return parse(Position{}).file; }\r\n"
                "}\r\n"
            ),
        },
    )

    index = build_index(repo)
    _assert_exact_source_spans(index)
    assert index["files"]["include/api.hpp"]["parser"] == "tree-sitter-cpp"
    assert index["files"]["src/use.cpp"]["parser"] == "tree-sitter-cpp"
    for rel in ("include/api.hpp", "src/use.cpp"):
        assert index["files"][rel]["sha256"] == hashlib.sha256((repo / rel).read_bytes()).hexdigest()

    include = _snippet(index, "src/use.cpp", "include")
    assert include["includes"][0]["spelling"] == "../include/api.hpp"
    assert include["includes"][0]["resolution"] == "resolved"
    assert include["includes"][0]["target_path"] == "include/api.hpp"
    assert include["text"] == "\ufeff#include \"../include/api.hpp\"\r\n"

    run = _snippet(index, "src/use.cpp", "function", "run")
    assert run["qualified_name"] == "engine::run"
    assert "parse" in run["references"]
    assert "Position" in run["references"]
    assert "boilerplate_comment_only" not in run["symbols"]
    assert "string_literal_only" not in run["symbols"]
    parse_decl = _snippet(index, "include/api.hpp", "declaration", "parse")
    position = _snippet(index, "include/api.hpp", "class", "Position")
    assert any(edge["a"] == include["id"] and edge["b"] == parse_decl["id"] and edge["confidence"] == "local_include" for edge in index["relationships"])
    assert any(edge["a"] == run["id"] and edge["b"] == parse_decl["id"] and edge["confidence"] == "syntax_inferred_unique_local_name" for edge in index["relationships"])
    assert any(edge["a"] == run["id"] and edge["b"] == position["id"] and edge["confidence"] == "syntax_inferred_unique_local_name" for edge in index["relationships"])
    file_symbols = _snippet(index, "src/use.cpp", "file")["symbols"]
    assert "boilerplate_comment_only" not in file_symbols
    assert "string_literal_only" not in file_symbols

    warm = build_index(repo)
    assert warm["stats"]["cache_reused_files"] == 2
    assert [item["id"] for item in warm["snippets"]] == [item["id"] for item in index["snippets"]]


def test_cpp_qualified_member_names_keep_nested_namespace_and_owner(tmp_path: Path) -> None:
    repo = _repo(
        tmp_path,
        {
            "src/impl.cpp": (
                "namespace Foo::Bar {\n"
                "struct Type { int method(); };\n"
                "}\n"
                "namespace Foo::Bar {\n"
                "int Type::method() { return 1; }\n"
                "}\n"
            ),
        },
    )

    index = build_index(repo)
    _assert_exact_source_spans(index)
    source_snippets = [item for item in index["snippets"] if item["path"] == "src/impl.cpp"]
    namespaces = [item for item in source_snippets if item["kind"] == "namespace"]
    type_snippet = next(item for item in source_snippets if item["kind"] == "class")
    member_decl = next(item for item in source_snippets if item["kind"] == "declaration")
    member_def = next(
        item for item in source_snippets
        if item["kind"] == "function" and "Type::method" in item["text"]
    )

    assert len(namespaces) == 2
    assert {item["qualified_name"] for item in namespaces} == {"Foo::Bar"}
    assert type_snippet["qualified_name"] == "Foo::Bar::Type"
    assert member_decl["qualified_name"] == "Foo::Bar::Type::method"
    assert member_def["qualified_name"] == "Foo::Bar::Type::method"


def test_cpp_overloads_remain_unknown_and_long_function_keeps_body_windows(tmp_path: Path) -> None:
    long_body = ["int long_work() {", "  int accumulator = 0;"]
    long_body.extend(f"  accumulator += token_{line};" for line in range(260))
    long_body.extend(["  accumulator += late_marker;", "  return accumulator;", "}"])
    repo = _repo(
        tmp_path,
        {
            "include/api.hpp": (
                "namespace engine {\n"
                "int choose(int value);\n"
                "int choose(double value);\n"
                "}\n"
            ),
            "src/use.cpp": (
                "#include \"../include/api.hpp\"\n"
                "namespace engine {\n"
                "int call_choose() { return choose(1); }\n"
                + "\n".join(long_body)
                + "\n}\n"
            ),
        },
    )

    index = build_index(repo)
    _assert_exact_source_spans(index)
    call = _snippet(index, "src/use.cpp", "function", "call_choose")
    assert not any(
        edge["a"] == call["id"] and edge["kind"] == "references"
        for edge in index["relationships"]
    )
    assert any(
        item.get("a") == call["id"]
        and item.get("name") == "choose"
        and item.get("resolution") == "unknown"
        for item in index["unknown_links"]
    )

    windows = [
        item
        for item in index["snippets"]
        if item["path"] == "src/use.cpp"
        and item["kind"] == "function"
        and item.get("qualified_name") == "engine::long_work"
    ]
    assert len(windows) >= 2
    assert any(item.get("window_of") == "engine::long_work" and "late_marker" in item["symbols"] for item in windows)
    assert all(item["end_line"] - item["start_line"] + 1 <= 240 for item in windows)
    assert all(len(item["text"]) <= 24_000 for item in windows)

