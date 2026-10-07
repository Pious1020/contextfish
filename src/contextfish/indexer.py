"""Git-aware, non-executing source indexing for Contextfish.

The index is deliberately self contained: snippets carry their source text and
the complete-file digest they were read from.  The cached copy lives below the
repository's actual Git directory, which also works for linked worktrees.
"""

from __future__ import annotations

import ast
import hashlib
import io
import json
import os
import posixpath
import re
import stat
import subprocess
import tempfile
import tokenize
from importlib.metadata import PackageNotFoundError, version
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


def _package_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "missing"


def _indexer_source_tag() -> str:
    digest = hashlib.sha256()
    for path in (Path(__file__), Path(__file__).with_name("cpp_indexer.py")):
        try:
            digest.update(path.name.encode("utf-8"))
            digest.update(path.read_bytes())
        except OSError:
            digest.update(b"missing")
    return digest.hexdigest()[:12]


INDEX_SCHEMA = "contextfish.index.v1"
_INDEXER_VERSION = (
    "contextfish-syntax-indexer-v3"
    f"-src{_indexer_source_tag()}"
    f"-ts{_package_version('tree-sitter')}"
    f"-c{_package_version('tree-sitter-c')}"
    f"-cpp{_package_version('tree-sitter-cpp')}"
)
_MAX_FILE_BYTES = 1_048_576
_MAX_SNIPPET_CHARS = 24_000
_MAX_SNIPPET_LINES = 240
_MAX_FALLBACK_CHARS = 12_000
_MAX_FALLBACK_LINES = 80
_MAX_SNIPPETS_PER_FILE = 512
_MAX_AST_NODES = 50_000
_MAX_SYMBOLS = 1_024
_MAX_IMPORT_TARGETS = 32

_TEXT_EXTENSIONS = {
    ".py", ".pyi", ".md", ".rst", ".txt", ".toml", ".ini", ".cfg",
    ".yaml", ".yml", ".json", ".jsonc", ".xml", ".html", ".css",
    ".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs", ".sh", ".bash",
    ".sql", ".graphql", ".proto", ".lock", ".properties", ".conf",
    ".c", ".h", ".cc", ".cpp", ".cxx", ".hh", ".hpp", ".hxx",
}
_TEXT_FILENAMES = {
    "Dockerfile", "Makefile", "Justfile", "Procfile", "LICENSE",
    "NOTICE", "README", ".gitignore", ".dockerignore", ".editorconfig",
    ".gitattributes", ".gitmodules", "CMakeLists.txt",
}
_EXCLUDED_DIRS = {
    ".git", ".hg", ".svn", ".venv", "venv", "env", "node_modules",
    "vendor", "vendors", "third_party", "third-party", "dist", "build",
    "target", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache",
    ".tox", ".nox", ".cache", "site-packages", "bower_components",
}
_EXCLUDED_FILE_RE = re.compile(
    r"(?:\.min\.(?:js|css)$|(?:^|[._-])generated(?:[._-]|$)|"
    r"(?:^|[._-])(?:pb2|pb2_grpc)(?:\.py)?$|"
    r"(?:^|[._-])(?:coverage|lcov)(?:[._-]|$)|"
    r"(?:^|\.)env(?:\.|$)|(?:^|[._-])(?:secrets?|credentials?)(?:[._-]|$)|"
    r"\.(?:pem|key|p12|pfx)$)", re.IGNORECASE
)
_IDENTIFIER_RE = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")


class IndexError(ValueError):
    """Raised when a repository cannot be indexed safely."""


def build_index(repo: str | Path, include_paths: list[str] | None = None) -> dict[str, Any]:
    """Build or refresh a repository source index.

    Tracked paths are obtained from Git's index.  ``include_paths`` adds exact
    paths explicitly, including supported untracked or ignored text files.
    Files are read and hashed on every call; unchanged extraction can be reused
    only after the freshly read bytes match the cached digest.
    """

    root, git_dir = _repository_paths(repo)
    explicit_paths, explicit_warnings = _normalize_explicit_paths(root, include_paths or [])

    # A second complete pass handles an edit that races the first pass.  If the
    # tree keeps changing, fail with a useful stale-source error rather than
    # return a mixed index.
    for attempt in range(2):
        old = _load_cache(git_dir, root)
        index, observed = _build_once(root, git_dir, explicit_paths, explicit_warnings, old)
        changed = _changed_since_read(root, observed)
        if not changed:
            _write_cache(git_dir, index)
            return index
        if attempt == 1:
            paths = ", ".join(changed[:5])
            raise IndexError(f"repository changed during indexing; retry the index build ({paths})")

    raise AssertionError("unreachable")


def _repository_paths(repo: str | Path) -> tuple[Path, Path]:
    supplied = Path(repo).expanduser()
    try:
        supplied = supplied.resolve(strict=True)
    except OSError as exc:
        raise IndexError(f"repository path does not exist: {repo}") from exc
    if not supplied.is_dir():
        supplied = supplied.parent

    def git_value(args: list[str]) -> str:
        try:
            result = subprocess.run(
                ["git", "-C", str(supplied), *args],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
        except (OSError, subprocess.CalledProcessError) as exc:
            detail = getattr(exc, "stderr", "") or str(exc)
            raise IndexError(f"not a readable Git repository: {repo} ({detail.strip()})") from exc
        return result.stdout.strip()

    root_value = git_value(["rev-parse", "--show-toplevel"])
    git_dir_value = git_value(["rev-parse", "--absolute-git-dir"])
    return Path(root_value).resolve(), Path(git_dir_value).resolve()


def _normalize_explicit_paths(root: Path, paths: Iterable[str]) -> tuple[list[str], list[str]]:
    normalized: set[str] = set()
    warnings: list[str] = []
    for raw in paths:
        if not isinstance(raw, (str, os.PathLike)):
            warnings.append(f"ignored invalid include path: {raw!r}")
            continue
        candidate = Path(raw).expanduser()
        if not candidate.is_absolute():
            candidate = root / candidate
        lexical = Path(os.path.abspath(candidate))
        try:
            if os.path.commonpath((str(root), str(lexical))) != str(root):
                warnings.append(f"ignored include path outside repository: {raw}")
                continue
        except ValueError:
            warnings.append(f"ignored include path outside repository: {raw}")
            continue
        rel = lexical.relative_to(root).as_posix()
        if not rel or rel == ".":
            warnings.append(f"ignored include path that is not a file: {raw}")
            continue
        normalized.add(rel)
    return sorted(normalized), warnings


def _git_paths(root: Path) -> list[str]:
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "ls-files", "--cached", "-z"],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        detail = getattr(exc, "stderr", b"")
        if isinstance(detail, bytes):
            detail = detail.decode("utf-8", "replace")
        raise IndexError(f"could not enumerate tracked Git files: {str(detail).strip() or exc}") from exc
    paths: list[str] = []
    for raw in result.stdout.split(b"\0"):
        if not raw:
            continue
        try:
            path = raw.decode("utf-8")
        except UnicodeDecodeError:
            # JSON provenance is Unicode; refusing an unusual byte path is safer
            # than silently changing its identity.
            continue
        paths.append(path.replace(os.sep, "/"))
    return paths


def _build_once(
    root: Path,
    git_dir: Path,
    explicit_paths: list[str],
    initial_warnings: list[str],
    old: dict[str, Any] | None,
) -> tuple[dict[str, Any], dict[str, str]]:
    tracked = set(_git_paths(root))
    selected = sorted(tracked | set(explicit_paths))
    warnings = list(initial_warnings)
    files: dict[str, dict[str, Any]] = {}
    snippets: list[dict[str, Any]] = []
    observed: dict[str, str] = {}
    skipped = 0
    reused = 0
    reparsed = 0
    fallback_files = 0
    indexed_count = 0
    old_files = old.get("files", {}) if isinstance(old, dict) else {}
    old_snippets = old.get("snippets", []) if isinstance(old, dict) else []
    old_by_path: dict[str, list[dict[str, Any]]] = {}
    if isinstance(old_snippets, list):
        for snippet in old_snippets:
            if isinstance(snippet, dict) and isinstance(snippet.get("path"), str):
                old_by_path.setdefault(snippet["path"], []).append(snippet)

    for rel in selected:
        reason = _path_filter_reason(rel, explicit=(rel in explicit_paths))
        if reason:
            skipped += 1
            if rel in explicit_paths:
                warnings.append(f"explicit path {rel} was skipped: {reason}")
            continue
        path = root / Path(rel)
        if not _safe_regular_file(root, path):
            skipped += 1
            if rel in explicit_paths:
                warnings.append(f"explicit path {rel} is missing, a symlink, or outside the repository")
            continue
        try:
            raw, stable = _read_stable(path)
        except OSError as exc:
            skipped += 1
            warnings.append(f"could not read {rel}: {exc}")
            continue
        if not stable:
            skipped += 1
            warnings.append(f"{rel} changed repeatedly while being read; omitted from this pass")
            continue
        if len(raw) > _MAX_FILE_BYTES:
            skipped += 1
            warnings.append(f"{rel} exceeds the {_MAX_FILE_BYTES}-byte indexing limit")
            continue
        if b"\0" in raw:
            skipped += 1
            warnings.append(f"{rel} appears to be binary and was skipped")
            continue
        try:
            source = _decode_source(rel, raw)
        except (UnicodeError, SyntaxError) as exc:
            skipped += 1
            warnings.append(f"could not decode text file {rel}: {exc}")
            continue

        digest = hashlib.sha256(raw).hexdigest()
        observed[rel] = digest
        is_tracked = rel in tracked
        parser = _parser_for(rel)
        previous = old_files.get(rel) if isinstance(old_files, dict) else None
        if (
            isinstance(previous, dict)
            and previous.get("sha256") == digest
            and previous.get("parser") == parser
            and previous.get("indexer_version") == _INDEXER_VERSION
        ):
            file_meta = dict(previous)
            file_meta["tracked"] = is_tracked
            file_meta["explicit"] = rel in explicit_paths
            file_snippets = [dict(item) for item in old_by_path.get(rel, []) if item.get("sha256") == digest]
            if file_snippets:
                reused += 1
                old_warnings = file_meta.get("warnings", [])
                if isinstance(old_warnings, list):
                    warnings.extend(str(item) for item in old_warnings if isinstance(item, str))
            else:
                file_meta, file_snippets, found_fallback, found_warnings = _extract_file(rel, source, digest, parser)
                file_meta["tracked"] = is_tracked
                file_meta["explicit"] = rel in explicit_paths
                warnings.extend(found_warnings)
                reparsed += 1
        else:
            file_meta, file_snippets, found_fallback, found_warnings = _extract_file(rel, source, digest, parser)
            file_meta["tracked"] = is_tracked
            file_meta["explicit"] = rel in explicit_paths
            warnings.extend(found_warnings)
            reparsed += 1
        fallback_files += int(bool(file_meta.get("fallback")))
        if len(file_snippets) > _MAX_SNIPPETS_PER_FILE:
            omitted = len(file_snippets) - _MAX_SNIPPETS_PER_FILE
            file_snippets = file_snippets[:_MAX_SNIPPETS_PER_FILE]
            warnings.append(f"{rel} exceeded the snippet limit; omitted {omitted} snippets")
        file_meta["snippet_ids"] = [snippet["id"] for snippet in file_snippets]
        files[rel] = file_meta
        snippets.extend(file_snippets)
        indexed_count += 1

    snippets.sort(key=lambda item: (item["path"], item["start_line"], item["end_line"], item["kind"], item["id"]))
    relationships, unknown_links = _build_relationships(files, snippets)
    # Cache extraction-level resolution details with the file entries.
    snippet_map = {item["id"]: item for item in snippets}
    for rel, file_meta in files.items():
        imports = []
        for snippet_id in file_meta.get("snippet_ids", []):
            snippet = snippet_map.get(snippet_id)
            if snippet and snippet.get("kind") == "import":
                imports.extend(snippet.get("imports", []))
        if imports:
            file_meta["imports"] = imports
        includes = []
        for snippet_id in file_meta.get("snippet_ids", []):
            snippet = snippet_map.get(snippet_id)
            if snippet and snippet.get("kind") == "include":
                includes.extend(snippet.get("includes", []))
        if includes:
            file_meta["includes"] = includes

    index: dict[str, Any] = {
        "schema": INDEX_SCHEMA,
        "repo": str(root),
        "files": files,
        "snippets": snippets,
        "relationships": relationships,
        "unknown_links": unknown_links,
        "warnings": _dedupe(warnings),
        "stats": {
            "tracked_files_seen": len(tracked),
            "explicit_files_requested": len(explicit_paths),
            "files_indexed": indexed_count,
            "files_skipped": skipped,
            "snippets": len(snippets),
            "relationships": len(relationships),
            "unknown_links": len(unknown_links),
            "fallback_files": fallback_files,
            "cache_reused_files": reused,
            "files_reparsed": reparsed,
        },
        "indexer_version": _INDEXER_VERSION,
    }
    return index, observed


def _path_filter_reason(rel: str, explicit: bool) -> str | None:
    normalized = rel.replace("\\", "/")
    parts = normalized.split("/")
    if any(part in _EXCLUDED_DIRS for part in parts):
        return "dependency, generated, or cache directory"
    name = parts[-1]
    if _EXCLUDED_FILE_RE.search(name):
        return "generated or sensitive filename"
    if not explicit and Path(name).suffix.lower() not in _TEXT_EXTENSIONS and name not in _TEXT_FILENAMES:
        return "not a supported text or source file"
    if explicit and Path(name).suffix.lower() == ".env":
        return "environment files are excluded"
    return None


def _safe_regular_file(root: Path, path: Path) -> bool:
    try:
        relative = path.relative_to(root)
    except ValueError:
        return False
    cursor = root
    try:
        for part in relative.parts:
            cursor = cursor / part
            info = cursor.lstat()
            if stat.S_ISLNK(info.st_mode):
                return False
        return stat.S_ISREG(path.stat().st_mode)
    except OSError:
        return False


def _read_stable(path: Path) -> tuple[bytes, bool]:
    for attempt in range(3):
        before = path.stat()
        data = path.read_bytes()
        after = path.stat()
        left = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
        right = (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
        if left == right and len(data) == after.st_size:
            return data, True
        if attempt == 2:
            return data, False
    return b"", False


def _decode_source(rel: str, raw: bytes) -> str:
    if Path(rel).suffix.lower() in {".py", ".pyi"}:
        encoding, _ = tokenize.detect_encoding(io.BytesIO(raw).readline)
        # The returned source spans must compare byte-for-byte after UTF-8
        # decoding, so files declaring a different encoding are not indexed.
        if encoding.lower().replace("_", "-") not in {"utf-8", "utf-8-sig"}:
            raise UnicodeError(f"non-UTF-8 Python source encoding {encoding!r}")
    return raw.decode("utf-8")


def _parser_for(rel: str) -> str:
    suffix = Path(rel).suffix.lower()
    if suffix in {".py", ".pyi"}:
        return "python-ast"
    if suffix == ".c":
        return "tree-sitter-c"
    if suffix in {".h", ".cc", ".cpp", ".cxx", ".hh", ".hpp", ".hxx"}:
        return "tree-sitter-cpp"
    return "text-window"


def _extract_file(rel: str, source: str, digest: str, parser: str) -> tuple[dict[str, Any], list[dict[str, Any]], bool, list[str]]:
    warnings: list[str] = []
    if parser == "python-ast":
        file_meta, snippets, fallback, extraction_warnings = _extract_python(rel, source, digest)
        warnings.extend(extraction_warnings)
    elif parser in {"tree-sitter-c", "tree-sitter-cpp"}:
        from .cpp_indexer import extract_c_family

        file_meta, snippets, fallback, extraction_warnings = extract_c_family(
            rel,
            source,
            digest,
            "c" if parser == "tree-sitter-c" else "cpp",
            make_snippet=_make_snippet,
            bounded_source_span=_bounded_source_span,
            merge_symbols=_merge_symbols,
            max_ast_nodes=_MAX_AST_NODES,
            max_symbols=_MAX_SYMBOLS,
            max_snippet_chars=_MAX_SNIPPET_CHARS,
            max_snippet_lines=_MAX_SNIPPET_LINES,
            max_snippets=_MAX_SNIPPETS_PER_FILE,
            is_test=_is_test_path(rel),
        )
        warnings.extend(extraction_warnings)
    else:
        snippets, extraction_warnings = _extract_windows(rel, source, digest, kind="text")
        fallback = False
        warnings.extend(extraction_warnings)
        file_meta = {
            "sha256": digest,
            "size_bytes": len(source.encode("utf-8")),
            "parser": parser,
            "module": None,
            "defined_symbols": [],
            "imports": [],
            "fallback": False,
            "warnings": extraction_warnings,
        }
    file_meta.update({"indexer_version": _INDEXER_VERSION, "sha256": digest})
    file_meta["snippet_ids"] = [item["id"] for item in snippets]
    # Every file has an exact whole-file candidate for an explicit pin. It is
    # intentionally ignored by ordinary retrieval.
    whole_symbols = file_meta.pop("source_symbols", None)
    whole_metadata: dict[str, Any] = {"whole_file": True, "module": file_meta.get("module")}
    if parser in {"tree-sitter-c", "tree-sitter-cpp"}:
        whole_metadata.update(
            {
                "defined_symbols": list(file_meta.get("defined_symbols", [])),
                "references": [],
                "role": "test" if _is_test_path(rel) else "source",
            }
        )
    whole = _make_snippet(
        rel,
        1,
        max(1, len(source.splitlines())),
        source,
        digest,
        "file",
        symbols=whole_symbols if isinstance(whole_symbols, list) else _identifiers(source, _MAX_SYMBOLS),
        metadata=whole_metadata,
    )
    if whole is not None:
        snippets.append(whole)
    _disambiguate_snippet_ids(snippets)
    file_meta["snippet_ids"] = [item["id"] for item in snippets]
    return file_meta, snippets, fallback, warnings


def _extract_python(rel: str, source: str, digest: str) -> tuple[dict[str, Any], list[dict[str, Any]], bool, list[str]]:
    warnings: list[str] = []
    module = _module_name(rel)
    try:
        tree = ast.parse(source.removeprefix("\ufeff"), filename=rel, type_comments=True)
        node_count = sum(1 for _ in ast.walk(tree))
        if node_count > _MAX_AST_NODES:
            raise ValueError(f"AST node count {node_count} exceeds bounded parser limit")
    except (SyntaxError, ValueError, MemoryError, RecursionError) as exc:
        snippets, window_warnings = _extract_windows(rel, source, digest, kind="fallback")
        detail = str(exc).replace("\n", " ")[:240]
        warning = f"{rel} used bounded text fallback after Python parse failure: {detail}"
        warnings.append(warning)
        warnings.extend(window_warnings)
        return ({
            "sha256": digest,
            "size_bytes": len(source.encode("utf-8")),
            "parser": "python-ast",
            "module": module,
            "defined_symbols": [],
            "imports": [],
            "fallback": True,
            "parse_error": detail,
            "warnings": [warning, *window_warnings],
        }, snippets, True, warnings)

    lines = source.splitlines(keepends=True)
    if source and not lines:
        lines = [source]
    snippets: list[dict[str, Any]] = []
    definitions: list[dict[str, Any]] = []
    import_nodes: list[dict[str, Any]] = []
    module_imports: list[dict[str, Any]] = []
    module_assignments: list[ast.stmt] = []
    dynamic_imports: list[dict[str, Any]] = []

    def visit_scope(body: list[ast.stmt], parent: tuple[str, ...] = (), scope_kind: str = "module") -> None:
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                qualname = (*parent, node.name)
                definitions.append({"node": node, "parent": parent, "parent_kind": scope_kind, "qualname": qualname})
                child_kind = "class" if isinstance(node, ast.ClassDef) else "function"
                visit_scope(node.body, qualname, child_kind)
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                import_nodes.append({"node": node, "scope_name": ".".join(parent), "scope_kind": scope_kind})
            elif not parent and isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                module_assignments.append(node)

    visit_scope(tree.body)
    # Find statically visible dynamic-import attempts. Constant-string targets
    # are retained, while computed targets remain explicitly unknown.
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func_name = None
        if isinstance(node.func, ast.Name):
            func_name = node.func.id
        elif isinstance(node.func, ast.Attribute):
            if node.func.attr == "import_module" and _attribute_root_name(node.func) == "importlib":
                func_name = node.func.attr
        if func_name not in {"__import__", "import_module"}:
            continue
        target = None
        if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
            target = node.args[0].value
        dynamic_imports.append({"line": getattr(node, "lineno", 1), "target": target, "resolution": "unknown"})

    defined_symbols: list[str] = []
    test_role = _is_test_path(rel)
    for item in definitions:
        node = item["node"]
        start = _decorated_start_line(node)
        end = getattr(node, "end_lineno", getattr(node, "lineno", start))
        signature, signature_end_line = _signature_text(lines, node)
        signature_start = start
        # Candidate text must always match a whole, exact source-line slice.
        # Keep the compact header separately as metadata for symbol features.
        signature_source = _slice_lines(lines, signature_start, signature_end_line)
        if not signature_source:
            signature_source = signature
        qname = ".".join(item["qualname"])
        definition_kind = "class" if isinstance(node, ast.ClassDef) else "function"
        body_text, body_end, partial = _bounded_source_span(lines, start, end)
        refs = _definition_references(node)
        shadowed = _definition_bound_names(node)
        defs = [node.name]
        defined_symbols.extend(defs)
        definition = _make_snippet(
            rel,
            start,
            body_end,
            body_text,
            digest,
            definition_kind,
            symbols=_merge_symbols(defs, refs, signature_source),
            metadata={
                "module": module,
                "qualified_name": qname,
                "defined_symbols": defs,
                "references": refs,
                "signature": signature,
                "decorators": [_source_segment(source, decorator) for decorator in node.decorator_list],
                "role": "test" if test_role else "source",
                "partial": partial,
                "scope": "method" if item["parent"] and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) else ("nested" if item["parent"] else "module"),
                "scope_name": ".".join(item["parent"]),
                "scope_kind": item["parent_kind"],
                "shadowed_symbols": shadowed,
            },
            partial=partial,
        )
        if definition:
            snippets.append(definition)

        # A compact signature representation can be useful when a full body is
        # large. It overlaps the definition, so retrieval reports a conflict.
        sig_snippet = _make_snippet(
            rel,
            signature_start,
            signature_end_line,
            signature_source,
            digest,
            "signature",
            symbols=_merge_symbols(defs, signature),
            metadata={
                "module": module,
                "qualified_name": qname,
                "defined_symbols": defs,
                "references": [],
                "signature": signature,
                "definition_kind": definition_kind,
                "role": "test" if test_role else "source",
                "scope_name": ".".join(item["parent"]),
                "scope_kind": item["parent_kind"],
                "shadowed_symbols": shadowed,
            },
        )
        if sig_snippet:
            snippets.append(sig_snippet)

    # Keep import source as exact contiguous blocks; unrelated top-level code
    # is not smuggled into an import candidate.
    for group in _group_import_nodes(import_nodes):
        first, last = group[0]["node"], group[-1]["node"]
        start = getattr(first, "lineno", 1)
        end = getattr(last, "end_lineno", getattr(last, "lineno", start))
        text = _slice_lines(lines, start, end)
        records: list[dict[str, Any]] = []
        for import_item in group:
            records.extend(_import_records(import_item["node"], import_item["scope_name"], import_item["scope_kind"]))
        module_imports.extend(records)
        scope_name = group[0]["scope_name"]
        scope_kind = group[0]["scope_kind"]
        item = _make_snippet(
            rel,
            start,
            end,
            text,
            digest,
            "import",
            symbols=_merge_symbols([], [record.get("module", "") for record in records], text),
            metadata={
                "module": module,
                "imports": records,
                "defined_symbols": [],
                "references": [],
                "role": "test" if test_role else "source",
                "scope_name": scope_name,
                "scope_kind": scope_kind,
            },
        )
        if item:
            snippets.append(item)

    for node in module_assignments:
        start = getattr(node, "lineno", 1)
        end = getattr(node, "end_lineno", start)
        text, actual_end, partial = _bounded_source_span(lines, start, end)
        names = _assigned_names(node)
        defined_symbols.extend(names)
        item = _make_snippet(
            rel,
            start,
            actual_end,
            text,
            digest,
            "assignment",
            symbols=_merge_symbols(names, _definition_references(node), text),
            metadata={
                "module": module,
                "defined_symbols": names,
                "references": _definition_references(node),
                "role": "test" if test_role else "source",
                "partial": partial,
                "scope_name": "",
                "scope_kind": "module",
                "shadowed_symbols": names,
            },
            partial=partial,
        )
        if item:
            snippets.append(item)

    # Preserve module identity even for valid empty files. Dynamic links are
    # separately marked unknown and never guessed into graph edges.
    file_meta = {
        "sha256": digest,
        "size_bytes": len(source.encode("utf-8")),
        "parser": "python-ast",
        "module": module,
        "defined_symbols": sorted(set(defined_symbols), key=str.casefold),
        "module_shadowed_symbols": sorted(
            {
                node["node"].name
                for node in definitions
                if not node["parent"]
            }
            | {name for assignment in module_assignments for name in _assigned_names(assignment)},
            key=str.casefold,
        ),
        "imports": module_imports,
        "dynamic_imports": dynamic_imports,
        "fallback": False,
        "warnings": warnings,
    }
    for dynamic in dynamic_imports:
        warnings.append(f"{rel}:{dynamic['line']} has a dynamic import marked unknown")
    return file_meta, snippets, False, warnings


def _signature_text(lines: list[str], node: ast.AST) -> tuple[str, int]:
    """Return the compact header while tokenizing only this definition's header.

    Tokenizing from the start of the file for every definition is quadratic on
    large modules. The node's first body line bounds the source needed to find
    the header colon, and the token generator stops there without processing
    the function body.
    """
    start_line = getattr(node, "lineno", 1)
    keyword = "class" if isinstance(node, ast.ClassDef) else "def"
    body = getattr(node, "body", [])
    body_start = getattr(body[0], "lineno", start_line) if body else start_line
    token_source = "".join(lines[start_line - 1: max(start_line, body_start)])
    try:
        tokens = tokenize.generate_tokens(io.StringIO(token_source).readline)
        begin_found = False
        depth = 0
        colon: tokenize.TokenInfo | None = None
        for token in tokens:
            if not begin_found:
                if token.type == tokenize.NAME and token.string == keyword and token.start[0] == 1:
                    begin_found = True
                continue
            if token.type == tokenize.OP:
                if token.string in "([{":
                    depth += 1
                elif token.string in ")]}" and depth:
                    depth -= 1
                elif token.string == ":" and depth == 0:
                    colon = token
                    break
        if colon:
            end_line = start_line + colon.end[0] - 1
            start = _decorated_start_line(node)
            text = _slice_lines(lines, start, end_line, end_column=colon.end[1])
            return text, end_line
    except (StopIteration, tokenize.TokenError, IndentationError, SyntaxError):
        pass
    start = _decorated_start_line(node)
    end_line = max(start, body_start - 1) if body else start
    return _slice_lines(lines, start, end_line), end_line


def _decorated_start_line(node: ast.AST) -> int:
    decorators = getattr(node, "decorator_list", [])
    return min([getattr(item, "lineno", getattr(node, "lineno", 1)) for item in decorators] + [getattr(node, "lineno", 1)])


def _slice_lines(lines: list[str], start: int, end: int, end_column: int | None = None) -> str:
    if start < 1 or end < start or start > len(lines):
        return ""
    end = min(end, len(lines))
    selected = lines[start - 1:end]
    if end_column is not None and selected:
        current = selected[-1]
        selected[-1] = current[:end_column]
    return "".join(selected)


def _bounded_source_span(lines: list[str], start: int, end: int) -> tuple[str, int, bool]:
    if not lines or start < 1 or start > len(lines):
        return "", start, False
    stop = min(end, len(lines), start + _MAX_SNIPPET_LINES - 1)
    kept: list[str] = []
    count = 0
    partial = stop < end
    for line_no in range(start, stop + 1):
        line = lines[line_no - 1]
        if len("".join(kept)) + len(line) > _MAX_SNIPPET_CHARS:
            partial = True
            break
        kept.append(line)
        count += 1
    if count == 0:
        return "", start, True
    actual_end = start + count - 1
    if actual_end < end:
        partial = True
    return "".join(kept), actual_end, partial


def _extract_windows(rel: str, source: str, digest: str, kind: str) -> tuple[list[dict[str, Any]], list[str]]:
    source_lines = source.splitlines(keepends=True)
    if not source_lines:
        source_lines = [""]
    chunks: list[tuple[int, int, str]] = []
    warnings: list[str] = []
    index = 0
    while index < len(source_lines):
        start_index = index
        chunk: list[str] = []
        chars = 0
        while index < len(source_lines) and len(chunk) < _MAX_FALLBACK_LINES:
            line = source_lines[index]
            if len(line) > _MAX_FALLBACK_CHARS:
                if chunk:
                    break
                warnings.append(f"{rel}:{index + 1} contains an oversized line and was omitted")
                index += 1
                start_index = index
                continue
            if chars + len(line) > _MAX_FALLBACK_CHARS:
                break
            chunk.append(line)
            chars += len(line)
            index += 1
        if chunk:
            chunks.append((start_index + 1, start_index + len(chunk), "".join(chunk)))
        elif index == start_index:
            # Defensive progress for odd line-splitting edge cases.
            index += 1
    snippets: list[dict[str, Any]] = []
    for i, (start, end, text) in enumerate(chunks):
        item = _make_snippet(
            rel,
            start,
            end,
            text,
            digest,
            kind,
            symbols=_identifiers(text, _MAX_SYMBOLS),
            metadata={"fallback": kind == "fallback", "window": i + 1, "window_count": len(chunks), "role": "source"},
            partial=(len(chunks) > 1),
        )
        if item:
            snippets.append(item)
    return snippets, warnings


def _make_snippet(
    rel: str,
    start: int,
    end: int,
    text: str,
    digest: str,
    kind: str,
    *,
    symbols: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
    partial: bool = False,
) -> dict[str, Any] | None:
    if not text and kind != "file":
        return None
    if len(text) > _MAX_SNIPPET_CHARS and kind != "file":
        return None
    key = f"{rel}\0{start}\0{end}\0{kind}\0{digest}"
    ident = hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]
    item: dict[str, Any] = {
        "id": f"s-{ident}",
        "path": rel,
        "start_line": max(1, int(start)),
        "end_line": max(max(1, int(start)), int(end)),
        "text": text,
        "sha256": digest,
        "kind": kind,
        "symbols": _dedupe(symbols or [])[:_MAX_SYMBOLS],
    }
    if partial:
        item["partial"] = True
    if metadata:
        item.update(metadata)
    return item


def _disambiguate_snippet_ids(snippets: list[dict[str, Any]]) -> None:
    counts: dict[str, int] = {}
    for item in snippets:
        base = item["id"]
        count = counts.get(base, 0) + 1
        counts[base] = count
        if count > 1:
            item["id"] = f"{base}-{count}"


def _group_import_nodes(nodes: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    groups: list[list[ast.stmt]] = []
    ordered = sorted(nodes, key=lambda item: (getattr(item["node"], "lineno", 1), getattr(item["node"], "end_lineno", 1)))
    for item in ordered:
        node = item["node"]
        line = getattr(node, "lineno", 1)
        previous = groups[-1][-1] if groups else None
        same_scope = previous and (item["scope_name"], item["scope_kind"]) == (previous["scope_name"], previous["scope_kind"])
        same_indent = previous and getattr(node, "col_offset", 0) == getattr(previous["node"], "col_offset", 0)
        if previous and same_scope and same_indent and line - getattr(previous["node"], "end_lineno", getattr(previous["node"], "lineno", 1)) <= 2:
            groups[-1].append(item)
        else:
            groups.append([item])
    return groups


def _import_records(node: ast.stmt, scope_name: str, scope_kind: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if isinstance(node, ast.Import):
        for alias in node.names:
            binding = alias.asname or alias.name.split(".", 1)[0]
            records.append({"module": alias.name, "name": None, "alias": alias.asname, "binding": binding, "level": 0, "line": node.lineno, "scope_name": scope_name, "scope_kind": scope_kind, "resolution": "unknown"})
    elif isinstance(node, ast.ImportFrom):
        for alias in node.names:
            binding = None if alias.name == "*" else (alias.asname or alias.name)
            records.append({"module": node.module or "", "name": alias.name, "alias": alias.asname, "binding": binding, "level": node.level, "line": node.lineno, "scope_name": scope_name, "scope_kind": scope_kind, "resolution": "unknown"})
    return records


def _definition_references(node: ast.AST) -> list[str]:
    references: set[str] = set()

    class Visitor(ast.NodeVisitor):
        def visit_FunctionDef(self, item: ast.FunctionDef) -> None:
            if item is node:
                for decorator in item.decorator_list:
                    self.visit(decorator)
                for argument in [*item.args.posonlyargs, *item.args.args, *item.args.kwonlyargs]:
                    if argument.annotation:
                        self.visit(argument.annotation)
                if item.args.vararg and item.args.vararg.annotation:
                    self.visit(item.args.vararg.annotation)
                if item.args.kwarg and item.args.kwarg.annotation:
                    self.visit(item.args.kwarg.annotation)
                for default in [*item.args.defaults, *[value for value in item.args.kw_defaults if value is not None]]:
                    self.visit(default)
                if item.returns:
                    self.visit(item.returns)
                for statement in item.body:
                    self.visit(statement)
            # Do not fold a nested function's body into its parent.
        visit_AsyncFunctionDef = visit_FunctionDef

        def visit_ClassDef(self, item: ast.ClassDef) -> None:
            if item is node:
                for expression in [*item.decorator_list, *item.bases, *[kw.value for kw in item.keywords]]:
                    self.visit(expression)
                for statement in item.body:
                    self.visit(statement)
            # A nested class is analyzed as its own definition.

        def visit_Name(self, item: ast.Name) -> None:
            if isinstance(item.ctx, ast.Load):
                references.add(item.id)

        def visit_Attribute(self, item: ast.Attribute) -> None:
            references.add(item.attr)
            self.generic_visit(item)

    Visitor().visit(node)
    if isinstance(node, ast.ClassDef):
        references.discard(node.name)
    elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        references.discard(node.name)
    return sorted(references, key=str.casefold)[:_MAX_SYMBOLS]


def _definition_bound_names(node: ast.AST) -> list[str]:
    bound: set[str] = set()
    declared_global: set[str] = set()
    declared_nonlocal: set[str] = set()

    class Visitor(ast.NodeVisitor):
        def visit_FunctionDef(self, item: ast.FunctionDef) -> None:
            if item is not node:
                bound.add(item.name)
                return
            arguments = item.args
            bound.update(arg.arg for arg in [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs])
            if arguments.vararg:
                bound.add(arguments.vararg.arg)
            if arguments.kwarg:
                bound.add(arguments.kwarg.arg)
            for statement in item.body:
                self.visit(statement)

        visit_AsyncFunctionDef = visit_FunctionDef

        def visit_ClassDef(self, item: ast.ClassDef) -> None:
            if item is not node:
                bound.add(item.name)
                return
            for statement in item.body:
                self.visit(statement)

        def visit_Lambda(self, item: ast.Lambda) -> None:
            # Lambda locals do not bind names in the containing definition.
            return

        def visit_Name(self, item: ast.Name) -> None:
            if isinstance(item.ctx, (ast.Store, ast.Del)):
                bound.add(item.id)

        def visit_Global(self, item: ast.Global) -> None:
            declared_global.update(item.names)

        def visit_Nonlocal(self, item: ast.Nonlocal) -> None:
            declared_nonlocal.update(item.names)

        def visit_ExceptHandler(self, item: ast.ExceptHandler) -> None:
            if item.name:
                bound.add(item.name)
            if item.type:
                self.visit(item.type)
            for statement in item.body:
                self.visit(statement)

    Visitor().visit(node)
    bound.difference_update(declared_global)
    bound.difference_update(declared_nonlocal)
    return sorted(bound, key=str.casefold)


def _attribute_root_name(node: ast.Attribute) -> str | None:
    current: ast.expr = node.value
    while isinstance(current, ast.Attribute):
        current = current.value
    return current.id if isinstance(current, ast.Name) else None


def _assigned_names(node: ast.AST) -> list[str]:
    names: set[str] = set()

    class Visitor(ast.NodeVisitor):
        def visit_Name(self, item: ast.Name) -> None:
            if isinstance(item.ctx, (ast.Store, ast.Param)):
                names.add(item.id)

    Visitor().visit(node)
    return sorted(names, key=str.casefold)


def _source_segment(source: str, node: ast.AST) -> str:
    try:
        # The AST is parsed after stripping a UTF-8 BOM. Its first-line byte
        # columns therefore refer to the BOM-free source too.
        return ast.get_source_segment(source.removeprefix("\ufeff"), node) or ""
    except (AttributeError, TypeError):
        return ""


def _identifiers(text: str, cap: int = _MAX_SYMBOLS) -> list[str]:
    return _dedupe(_IDENTIFIER_RE.findall(text))[:cap]


def _merge_symbols(*items: Iterable[str] | str) -> list[str]:
    result: list[str] = []
    for item in items:
        values = _IDENTIFIER_RE.findall(item) if isinstance(item, str) else item
        result.extend(values)
    return _dedupe(result)[:_MAX_SYMBOLS]


def _dedupe(items: Iterable[Any]) -> list[Any]:
    seen: set[Any] = set()
    result: list[Any] = []
    for item in items:
        try:
            key = item if isinstance(item, (str, int, float, tuple)) else json.dumps(item, sort_keys=True, ensure_ascii=True)
        except (TypeError, ValueError):
            key = repr(item)
        if key not in seen:
            seen.add(key)
            result.append(item)
    return result


def _module_name(rel: str) -> str:
    path = Path(rel)
    parts = list(path.with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _is_test_path(rel: str) -> bool:
    parts = rel.lower().split("/")
    name = parts[-1]
    suffix = Path(name).suffix.lower()
    return "tests" in parts or name.startswith("test_") or name.endswith(f"_test{suffix}")


def _build_relationships(files: dict[str, dict[str, Any]], snippets: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    snippets_by_id = {item["id"]: item for item in snippets}
    python_files = {path: meta for path, meta in files.items() if meta.get("parser") == "python-ast" and meta.get("module") is not None}
    modules: dict[str, list[str]] = {}
    for path, meta in python_files.items():
        modules.setdefault(meta.get("module", ""), []).append(path)
    definitions_by_module_name: dict[tuple[str, str], list[str]] = {}
    definitions_by_name: dict[str, set[str]] = {}
    top_level_by_module: dict[str, list[str]] = {}
    import_snippets: list[dict[str, Any]] = []
    imports_by_path: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for snippet in snippets:
        kind = snippet.get("kind")
        module = snippet.get("module")
        if kind == "import":
            import_snippets.append(snippet)
        if kind not in {"function", "class", "assignment"}:
            continue
        qname = snippet.get("qualified_name", "")
        if kind == "assignment":
            qname = ""
        if qname and "." in qname:
            continue
        for name in snippet.get("defined_symbols", []):
            definitions_by_module_name.setdefault((module or "", name), []).append(snippet["id"])
            definitions_by_name.setdefault(name, set()).add(snippet["id"])
        if qname and "." not in qname or kind == "assignment":
            top_level_by_module.setdefault(module or "", []).append(snippet["id"])

    edges: dict[tuple[str, str, str], dict[str, Any]] = {}
    unknown_links: list[dict[str, Any]] = []
    for snippet in import_snippets:
        rel = snippet["path"]
        current_module = files.get(rel, {}).get("module", "")
        resolved_records: list[dict[str, Any]] = []
        for record in snippet.get("imports", []):
            target_module = _resolve_import_module(current_module, rel, record)
            record = dict(record)
            record["target_module"] = target_module
            paths = modules.get(target_module, []) if target_module is not None else []
            targets: list[str] = []
            binding_targets: list[str] = []
            resolved = False
            if len(paths) == 1:
                base_module = target_module or ""
                name = record.get("name")
                if name is None:
                    resolved = True
                    targets = top_level_by_module.get(base_module, [])[:_MAX_IMPORT_TARGETS]
                elif name != "*":
                    named_definitions = definitions_by_module_name.get((base_module, name), [])
                    if len(named_definitions) == 1:
                        targets = list(named_definitions)
                        binding_targets = list(named_definitions)
                        resolved = True
                    elif not named_definitions:
                        submodule = f"{base_module}.{name}" if base_module else name
                        subpaths = modules.get(submodule, [])
                        if len(subpaths) == 1:
                            targets = top_level_by_module.get(submodule, [])[:_MAX_IMPORT_TARGETS]
                            resolved = True
                    # A duplicate definition, star import, or unresolved
                    # package attribute remains unknown rather than guessed.
            record["resolution"] = "resolved" if resolved else "unknown"
            record["target_ids"] = targets
            record["binding_targets"] = binding_targets
            if resolved:
                for target_id in targets:
                    if target_id == snippet["id"]:
                        continue
                    edge_kind = "imports"
                    edges[(snippet["id"], target_id, edge_kind)] = {
                        "a": snippet["id"], "b": target_id, "kind": edge_kind, "confidence": "static"
                    }
            else:
                unknown_links.append({
                    "a": snippet["id"],
                    "path": rel,
                    "line": record.get("line", snippet["start_line"]),
                    "kind": "import",
                    "target": record.get("module") or target_module,
                    "name": name,
                    "resolution": "unknown",
                })
            resolved_records.append(record)
        snippet["imports"] = resolved_records
        imports_by_path[rel].extend(resolved_records)

    for rel, file_meta in files.items():
        for dynamic in file_meta.get("dynamic_imports", []):
            unknown_links.append({
                "path": rel,
                "line": dynamic.get("line", 1),
                "kind": "dynamic_import",
                "target": dynamic.get("target"),
                "resolution": "unknown",
            })

    # A caller/test edge requires a resolved from-import binding in the
    # candidate's visible scope. A matching identifier elsewhere in the repo
    # alone is insufficient, and local parameters/assignments shadow imports.
    for snippet in snippets:
        if snippet.get("kind") not in {"function", "class", "assignment"}:
            continue
        rel = snippet["path"]
        file_meta = files.get(rel, {})
        local_shadowed = set(snippet.get("shadowed_symbols", []))
        module_shadowed = set(file_meta.get("module_shadowed_symbols", []))
        qname = str(snippet.get("qualified_name", ""))
        source_imports = imports_by_path.get(rel, [])
        for name in snippet.get("references", []):
            possible = definitions_by_name.get(name, set())
            external_possible = {
                target_id for target_id in possible
                if snippets_by_id.get(target_id, {}).get("path") != rel
            }
            if not external_possible:
                continue

            matched: list[tuple[int, dict[str, Any]]] = []
            shadow_blocked = name in local_shadowed
            for record in source_imports:
                if record.get("binding") != name:
                    continue
                scope_kind = record.get("scope_kind")
                scope_name = str(record.get("scope_name", ""))
                rank: int | None = None
                if scope_kind == "module":
                    if name in module_shadowed:
                        shadow_blocked = True
                    else:
                        rank = 0
                elif scope_kind == "function" and scope_name and (qname == scope_name or qname.startswith(scope_name + ".")):
                    rank = 2 if qname == scope_name else 1
                elif scope_kind == "class" and snippet.get("kind") == "class" and qname == scope_name:
                    rank = 1
                if rank is not None:
                    matched.append((rank, record))

            if shadow_blocked:
                _append_unknown_reference(unknown_links, snippet, name, "name is shadowed by a local or module binding")
                continue
            if not matched:
                _append_unknown_reference(unknown_links, snippet, name, "no statically resolved import binding")
                continue

            best_rank = max(rank for rank, _ in matched)
            nearest = [record for rank, record in matched if rank == best_rank]
            target_sets = [
                set(record.get("binding_targets", []))
                for record in nearest
                if record.get("resolution") == "resolved"
            ]
            if len(nearest) != 1 or len(target_sets) != 1 or len(target_sets[0]) != 1:
                _append_unknown_reference(unknown_links, snippet, name, "import target is unresolved or ambiguous")
                continue
            target_id = next(iter(target_sets[0]))
            target = snippets_by_id.get(target_id)
            if not target or target.get("path") == rel:
                continue
            kind = "test_reference" if snippet.get("role") == "test" else "references"
            edges[(snippet["id"], target_id, kind)] = {
                "a": snippet["id"], "b": target_id, "kind": kind, "confidence": "resolved_import_binding"
            }

    cpp_edges, cpp_unknown = _build_c_family_relationships(files, snippets)
    for edge in cpp_edges:
        edges[(edge["a"], edge["b"], edge["kind"])] = edge
    unknown_links.extend(cpp_unknown)

    relationships = sorted(edges.values(), key=lambda edge: (edge["a"], edge["b"], edge["kind"]))
    unknown_links = _dedupe_dicts(unknown_links)
    return relationships, unknown_links


def _build_c_family_relationships(
    files: dict[str, dict[str, Any]], snippets: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Resolve exact local includes and conservative syntax-based references.

    Call/type references use syntax plus a unique spelling in the current file
    or directly included local headers. This is useful evidence, not C++ name
    resolution: overloads, ADL, macros, templates, receiver types, and build
    configuration can change the target.
    """

    cpp_paths = {
        path
        for path, meta in files.items()
        if meta.get("parser") in {"tree-sitter-c", "tree-sitter-cpp"}
    }
    if not cpp_paths:
        return [], []

    snippets_by_path: dict[str, list[dict[str, Any]]] = defaultdict(list)
    snippets_by_id = {item["id"]: item for item in snippets}
    for snippet in snippets:
        if snippet.get("path") in cpp_paths:
            snippets_by_path[snippet["path"]].append(snippet)

    edges: dict[tuple[str, str, str], dict[str, Any]] = {}
    unknown: list[dict[str, Any]] = []
    direct_includes: dict[str, set[str]] = defaultdict(set)

    for rel in sorted(cpp_paths):
        for snippet in snippets_by_path.get(rel, []):
            if snippet.get("kind") != "include":
                continue
            resolved_records: list[dict[str, Any]] = []
            for raw_record in snippet.get("includes", []):
                record = dict(raw_record)
                spelling = str(record.get("spelling") or record.get("path") or "")
                if record.get("system"):
                    record.update({"resolution": "external", "target_path": None, "target_ids": []})
                    resolved_records.append(record)
                    continue
                target_path = _local_include_path(rel, spelling)
                if target_path is None or target_path not in files:
                    record.update({"resolution": "unknown", "target_path": None, "target_ids": []})
                    unknown.append(
                        {
                            "a": snippet["id"],
                            "path": rel,
                            "line": record.get("line", snippet.get("start_line", 1)),
                            "kind": "include",
                            "target": spelling,
                            "name": spelling,
                            "reason": "quoted include does not map to one indexed repository path",
                            "resolution": "unknown",
                        }
                    )
                    resolved_records.append(record)
                    continue

                record.update({"resolution": "resolved", "target_path": target_path})
                direct_includes[rel].add(target_path)
                targets = [
                    item
                    for item in snippets_by_path.get(target_path, [])
                    if item.get("kind") in {"function", "declaration", "class", "type", "macro", "namespace"}
                    and item.get("scope_kind") in {"translation_unit", "namespace"}
                    and item.get("defined_symbols")
                    and not item.get("window_of")
                ]
                targets.sort(key=lambda item: (item.get("start_line", 1), item.get("qualified_name", ""), item["id"]))
                if not targets:
                    targets = [item for item in snippets_by_path.get(target_path, []) if item.get("kind") == "file"]
                target_ids = [item["id"] for item in targets[:_MAX_IMPORT_TARGETS]]
                record["target_ids"] = target_ids
                for target_id in target_ids:
                    if target_id == snippet["id"]:
                        continue
                    edges[(snippet["id"], target_id, "imports")] = {
                        "a": snippet["id"],
                        "b": target_id,
                        "kind": "imports",
                        "confidence": "local_include",
                    }
                resolved_records.append(record)
            snippet["includes"] = resolved_records

    # Resolve only simple call names and syntax-marked type identifiers. The
    # declaration inventory is restricted to the source file and its direct
    # quoted includes; spelling matches elsewhere never make an edge.
    declaration_candidates: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for path in sorted(cpp_paths):
        for item in snippets_by_path.get(path, []):
            symbol_kinds = item.get("symbol_kinds", {})
            if not isinstance(symbol_kinds, dict):
                continue
            for symbol, kinds in symbol_kinds.items():
                if not isinstance(symbol, str) or not isinstance(kinds, list):
                    continue
                for symbol_kind in kinds:
                    if symbol_kind in {"function", "type"}:
                        declaration_candidates[(symbol_kind, symbol)].append(item)

    for rel in sorted(cpp_paths):
        visible_paths = {rel, *direct_includes.get(rel, set())}
        for snippet in snippets_by_path.get(rel, []):
            if snippet.get("kind") not in {"function", "declaration"} or snippet.get("window_of"):
                continue
            scope_name = str(snippet.get("scope_name", ""))
            shadowed = set(snippet.get("shadowed_symbols", []))
            records = snippet.get("reference_records", [])
            if not isinstance(records, list):
                continue
            seen: set[tuple[str, str]] = set()
            for record in records:
                if not isinstance(record, dict):
                    continue
                name = record.get("name")
                reference_kind = record.get("kind")
                if not isinstance(name, str) or reference_kind not in {"call", "type"}:
                    continue
                key = (name, reference_kind)
                if key in seen:
                    continue
                seen.add(key)
                symbol_kind = "function" if reference_kind == "call" else "type"
                candidates = [
                    target
                    for target in declaration_candidates.get((symbol_kind, name), [])
                    if target.get("path") in visible_paths
                    and target["id"] != snippet["id"]
                    and _c_family_scope_visible(scope_name, str(target.get("scope_name", "")))
                ]
                if reference_kind == "call" and name in shadowed:
                    _append_c_family_unknown(unknown, snippet, name, record, "name may be shadowed by a local declaration")
                    continue
                candidate_ids = sorted({item["id"] for item in candidates})
                if len(candidate_ids) == 1:
                    target_id = candidate_ids[0]
                    if target_id == snippet["id"]:
                        continue
                    kind = "test_reference" if snippet.get("role") == "test" else "references"
                    edges[(snippet["id"], target_id, kind)] = {
                        "a": snippet["id"],
                        "b": target_id,
                        "kind": kind,
                        "confidence": "syntax_inferred_unique_local_name",
                    }
                elif len(candidate_ids) > 1:
                    _append_c_family_unknown(unknown, snippet, name, record, "multiple local declarations or overload candidates")

    return list(edges.values()), _dedupe_dicts(unknown)


def _local_include_path(including_path: str, spelling: str) -> str | None:
    if not spelling or "\0" in spelling or spelling.startswith(("/", "\\")):
        return None
    normalized_spelling = spelling.replace("\\", "/")
    if len(normalized_spelling) >= 2 and normalized_spelling[1] == ":":
        return None
    candidate = posixpath.normpath(posixpath.join(posixpath.dirname(including_path), normalized_spelling))
    if candidate in {"", ".", ".."} or candidate.startswith("../"):
        return None
    return candidate


def _c_family_scope_visible(source_scope: str, target_scope: str) -> bool:
    if not target_scope:
        return True
    return source_scope == target_scope or source_scope.startswith(target_scope + "::")


def _append_c_family_unknown(
    unknown: list[dict[str, Any]],
    snippet: dict[str, Any],
    name: str,
    reference: dict[str, Any],
    reason: str,
) -> None:
    unknown.append(
        {
            "a": snippet["id"],
            "path": snippet.get("path"),
            "line": reference.get("line", snippet.get("start_line", 1)),
            "kind": "reference",
            "target": name,
            "name": name,
            "reason": reason,
            "resolution": "unknown",
        }
    )


def _append_unknown_reference(unknown_links: list[dict[str, Any]], snippet: dict[str, Any], name: str, reason: str) -> None:
    unknown_links.append({
        "a": snippet["id"],
        "path": snippet.get("path"),
        "line": snippet.get("start_line", 1),
        "kind": "reference",
        "target": name,
        "name": name,
        "reason": reason,
        "resolution": "unknown",
    })


def _resolve_import_module(current_module: str, rel: str, record: dict[str, Any]) -> str | None:
    level = int(record.get("level", 0) or 0)
    module = str(record.get("module", "") or "")
    if level <= 0:
        return module or None
    path = Path(rel)
    if path.name == "__init__.py":
        package = current_module.split(".") if current_module else []
    else:
        package = current_module.split(".")[:-1] if current_module else []
    drop = level - 1
    if drop > len(package):
        return None
    base = package[: len(package) - drop] if drop else package
    suffix = module.split(".") if module else []
    parts = [part for part in [*base, *suffix] if part]
    return ".".join(parts) if parts else None


def _dedupe_dicts(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in items:
        key = json.dumps(item, sort_keys=True, ensure_ascii=True)
        if key not in seen:
            seen.add(key)
            result.append(item)
    return result


def _changed_since_read(root: Path, observed: dict[str, str]) -> list[str]:
    changed: list[str] = []
    for rel, digest in observed.items():
        path = root / Path(rel)
        try:
            if not _safe_regular_file(root, path):
                changed.append(rel)
                continue
            current = hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError:
            changed.append(rel)
            continue
        if current != digest:
            changed.append(rel)
    return changed


def _cache_path(git_dir: Path) -> Path:
    return git_dir / "contextfish" / "index-v1.json"


def _load_cache(git_dir: Path, root: Path) -> dict[str, Any] | None:
    path = _cache_path(git_dir)
    try:
        if path.stat().st_size > 128 * 1024 * 1024:
            return None
        with path.open("r", encoding="utf-8") as source:
            value = json.load(source)
    except (OSError, ValueError, json.JSONDecodeError):
        return None
    if (
        isinstance(value, dict)
        and value.get("schema") == INDEX_SCHEMA
        and value.get("repo") == str(root)
        and value.get("indexer_version") == _INDEXER_VERSION
    ):
        return value
    return None


def _write_cache(git_dir: Path, index: dict[str, Any]) -> None:
    destination = _cache_path(git_dir)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix="index-", suffix=".json.tmp", dir=destination.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as target:
            json.dump(index, target, ensure_ascii=True, separators=(",", ":"))
            target.flush()
            os.fsync(target.fileno())
        os.replace(temporary, destination)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass

