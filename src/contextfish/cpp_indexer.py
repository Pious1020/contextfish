"""Bounded Tree-sitter extraction for C and C++ source files.

This module reports syntax facts only. It does not preprocess source, load
project build configuration, or claim C++ name resolution. Relationship
building happens in :mod:`contextfish.indexer` after local include paths have
been checked against the indexed file set.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Callable

from tree_sitter import Language, Parser

import tree_sitter_c
import tree_sitter_cpp


_IDENTIFIER_TYPES = {
    "identifier",
    "field_identifier",
    "type_identifier",
    "namespace_identifier",
    "statement_identifier",
}
_STRING_OR_COMMENT_TYPES = {
    "char_literal",
    "comment",
    "concatenated_string",
    "escape_sequence",
    "raw_string_literal",
    "string_content",
    "string_literal",
    "system_lib_string",
}
_SCOPE_TYPE_NAMES = {"class_specifier", "struct_specifier", "union_specifier"}
_TYPE_DEFINITION_NAMES = {
    "alias_declaration",
    "type_definition",
    "using_declaration",
}
_DECLARATION_NAMES = {"declaration", "field_declaration"}
_CALL_NAME_TYPES = _IDENTIFIER_TYPES | {"operator_name", "destructor_name"}
_MAX_INCLUDES_PER_FILE = 256
_MAX_SUBTREE_NODES = 20_000
_MAX_FUNCTION_WINDOWS = 4


@lru_cache(maxsize=2)
def _language(name: str) -> Language:
    grammar = tree_sitter_c if name == "c" else tree_sitter_cpp
    return Language(grammar.language())


def _parser(name: str) -> Parser:
    # The current py-tree-sitter API accepts a Language in Parser's
    # constructor; both grammar wheels expose the language() capsule.
    return Parser(_language(name))


def extract_c_family(
    rel: str,
    source: str,
    digest: str,
    language_name: str,
    *,
    make_snippet: Callable[..., dict[str, Any] | None],
    bounded_source_span: Callable[[list[str], int, int], tuple[str, int, bool]],
    merge_symbols: Callable[..., list[str]],
    max_ast_nodes: int,
    max_symbols: int,
    max_snippet_chars: int,
    max_snippet_lines: int,
    max_snippets: int,
    is_test: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]], bool, list[str]]:
    """Parse one UTF-8 C/C++ file and return exact line-based candidates.

    Tree-sitter ranges are byte based, but emitted candidate spans remain
    complete original source lines so CRLF, BOMs, and renderer verification
    retain the existing index contract.
    """

    warnings: list[str] = []
    lines = source.splitlines(keepends=True) or [""]
    raw = source.encode("utf-8")
    try:
        tree = _parser(language_name).parse(raw)
    except (ValueError, TypeError, RuntimeError, MemoryError) as exc:
        detail = str(exc).replace("\n", " ")[:240]
        warning = f"{rel} used bounded text fallback after Tree-sitter setup failure: {detail}"
        return _fallback_result(
            rel,
            source,
            digest,
            language_name,
            lines,
            warning,
            make_snippet,
            max_snippet_chars,
            max_snippet_lines,
        )

    # One iterative walk both bounds work and carries lexical scope. C/C++
    # files are capped at one MiB by the caller, and this second limit prevents
    # pathological parse trees from creating unbounded extraction work.
    pending: list[tuple[Any, tuple[str, ...], str]] = [(tree.root_node, (), "translation_unit")]
    node_count = 0
    units: list[dict[str, Any]] = []
    includes: list[dict[str, Any]] = []
    file_symbols: list[str] = []
    all_definitions: list[str] = []
    visit_limited = False
    append_unit = lambda *args, **kwargs: _append_unit(
        *args, make_snippet=make_snippet, rel=rel, digest=digest, **kwargs
    )

    while pending:
        node, scope_parts, scope_kind = pending.pop()
        node_count += 1
        if node_count > max_ast_nodes:
            visit_limited = True
            break

        node_type = node.type
        node_name = _node_name(node, raw)
        child_scope = scope_parts
        child_scope_kind = scope_kind

        if node_type == "namespace_definition":
            namespace_components = _scope_components(node_name)
            namespace_name = namespace_components[-1] if namespace_components else ""
            qualified_name = _qualify(scope_parts, node_name) if namespace_name else ""
            append_unit(
                units,
                node,
                "namespace",
                source,
                raw,
                lines,
                scope_parts,
                scope_kind,
                defined=[namespace_name] if namespace_name else [],
                qualified_name=qualified_name or None,
                references=[],
                reference_records=[],
                symbols=_syntax_symbols(node, raw, max_symbols),
                shadowed=[],
                bounded_source_span=bounded_source_span,
                max_snippet_chars=max_snippet_chars,
                max_snippet_lines=max_snippet_lines,
                max_symbols=max_symbols,
                role="test" if is_test else "source",
            )
            if namespace_name:
                all_definitions.append(namespace_name)
            child_scope = (*scope_parts, *namespace_components) if namespace_components else scope_parts
            child_scope_kind = "namespace"

        elif node_type in _SCOPE_TYPE_NAMES:
            type_name = _plain_name(node_name)
            child_scope = (*scope_parts, *_scope_components(type_name)) if type_name else scope_parts
            child_scope_kind = "class"
            # A struct/class nested in a typedef is represented by the
            # enclosing type_definition, which can carry both the tag and the
            # typedef alias. A direct declaration supplies its trailing ';'.
            span_node = _type_span_node(node)
            if span_node is not None and type_name:
                qname = _qualify(scope_parts, type_name)
                append_unit(
                    units,
                    span_node,
                    "class",
                    source,
                    raw,
                    lines,
                    scope_parts,
                    scope_kind,
                    defined=[type_name],
                    qualified_name=qname or None,
                    references=[],
                    reference_records=[],
                    symbols=_syntax_symbols(span_node, raw, max_symbols),
                    shadowed=[],
                    bounded_source_span=bounded_source_span,
                    max_snippet_chars=max_snippet_chars,
                    max_snippet_lines=max_snippet_lines,
                    max_symbols=max_symbols,
                    role="test" if is_test else "source",
                )
                all_definitions.append(type_name)

        elif node_type in _TYPE_DEFINITION_NAMES:
            names = _defined_names(node, raw)
            qname = _qualify(scope_parts, names[0]) if len(names) == 1 else ""
            append_unit(
                units,
                node,
                "type",
                source,
                raw,
                lines,
                scope_parts,
                scope_kind,
                defined=names,
                qualified_name=qname or None,
                references=[],
                reference_records=[],
                symbols=_syntax_symbols(node, raw, max_symbols),
                shadowed=[],
                bounded_source_span=bounded_source_span,
                max_snippet_chars=max_snippet_chars,
                max_snippet_lines=max_snippet_lines,
                max_symbols=max_symbols,
                role="test" if is_test else "source",
            )
            all_definitions.extend(names)

        elif node_type == "function_definition":
            name = _declarator_name(node.child_by_field_name("declarator"), raw)
            simple_name = _plain_name(name)
            qname = _qualified_declarator_name(name, scope_parts)
            if simple_name:
                function_snippet = append_unit(
                    units,
                    node,
                    "function",
                    source,
                    raw,
                    lines,
                    scope_parts,
                    scope_kind,
                    defined=[simple_name],
                    qualified_name=qname or None,
                    references=[],
                    reference_records=[],
                    symbols=_syntax_symbols(node, raw, max_symbols),
                    shadowed=[],
                    bounded_source_span=bounded_source_span,
                    max_snippet_chars=max_snippet_chars,
                    max_snippet_lines=max_snippet_lines,
                    max_symbols=max_symbols,
                    role="test" if is_test else "source",
                    signature=_function_signature(node, raw),
                )
                if function_snippet is not None:
                    _append_function_body_windows(
                        units,
                        function_snippet,
                        node,
                        source,
                        raw,
                        lines,
                        simple_name,
                        qname,
                        scope_parts,
                        scope_kind,
                        role="test" if is_test else "source",
                        max_symbols=max_symbols,
                        max_snippet_chars=max_snippet_chars,
                        max_snippet_lines=max_snippet_lines,
                        max_windows=_MAX_FUNCTION_WINDOWS,
                        make_snippet=make_snippet,
                        rel=rel,
                        digest=digest,
                    )
                all_definitions.append(simple_name)
                _append_signature_unit(
                    units,
                    node,
                    source,
                    raw,
                    lines,
                    simple_name,
                    qname,
                    scope_parts,
                    scope_kind,
                    [],
                    [],
                    max_symbols,
                    max_snippet_chars,
                    max_snippet_lines,
                    max_snippets,
                    is_test,
                    make_snippet,
                    rel,
                    digest,
                )
                child_scope = (*scope_parts, *_scope_components(simple_name))
                child_scope_kind = "function"

        elif node_type in _DECLARATION_NAMES and scope_kind in {"translation_unit", "namespace", "class"}:
            # A direct class definition is already emitted as a class unit.
            # Function prototypes remain declaration units, including methods.
            declarations = _declarators(node, raw)
            nested_type = any(item.type in _SCOPE_TYPE_NAMES and item.child_by_field_name("body") is not None for item in _descendants(node))
            function_declarations = [
                (decl, _declarator_name(decl, raw))
                for decl in declarations
                if _contains_node_type(decl, "function_declarator")
            ]
            if function_declarations and scope_kind in {"translation_unit", "namespace", "class"}:
                names = [_plain_name(name) for _, name in function_declarations]
                names = [name for name in names if name]
                qname = _qualify(scope_parts, names[0]) if len(names) == 1 else ""
                append_unit(
                    units,
                    node,
                    "declaration",
                    source,
                    raw,
                    lines,
                    scope_parts,
                    scope_kind,
                    defined=names,
                    qualified_name=qname or None,
                    references=[],
                    reference_records=[],
                    symbols=_syntax_symbols(node, raw, max_symbols),
                    shadowed=[],
                    bounded_source_span=bounded_source_span,
                    max_snippet_chars=max_snippet_chars,
                    max_snippet_lines=max_snippet_lines,
                    max_symbols=max_symbols,
                    role="test" if is_test else "source",
                    symbol_kind="function",
                )
                all_definitions.extend(names)
            elif scope_kind in {"translation_unit", "namespace"} and not nested_type:
                names = _defined_names(node, raw)
                # Ignore declarations without declarators (e.g. access or
                # forward tags), since their type has its own syntax node.
                if names:
                    qname = _qualify(scope_parts, names[0]) if len(names) == 1 else ""
                    append_unit(
                        units,
                        node,
                        "declaration",
                        source,
                        raw,
                        lines,
                        scope_parts,
                        scope_kind,
                        defined=names,
                        qualified_name=qname or None,
                        references=[],
                        reference_records=[],
                        symbols=_syntax_symbols(node, raw, max_symbols),
                        shadowed=[],
                        bounded_source_span=bounded_source_span,
                        max_snippet_chars=max_snippet_chars,
                        max_snippet_lines=max_snippet_lines,
                        max_symbols=max_symbols,
                        role="test" if is_test else "source",
                        symbol_kind="variable",
                    )
                    all_definitions.extend(names)

        elif node_type in {"preproc_def", "preproc_function_def"}:
            name = _plain_name(_node_name(node, raw))
            if name:
                append_unit(
                    units,
                    node,
                    "macro",
                    source,
                    raw,
                    lines,
                    scope_parts,
                    scope_kind,
                    defined=[name],
                    qualified_name=_qualify(scope_parts, name) or None,
                    references=[],
                    reference_records=[],
                    symbols=_syntax_symbols(node, raw, max_symbols),
                    shadowed=[],
                    bounded_source_span=bounded_source_span,
                    max_snippet_chars=max_snippet_chars,
                    max_snippet_lines=max_snippet_lines,
                    max_symbols=max_symbols,
                    role="test" if is_test else "source",
                )
                all_definitions.append(name)

        elif node_type == "preproc_include":
            path_node = node.child_by_field_name("path")
            spelling = _include_spelling(path_node, raw) if path_node is not None else ""
            system = bool(path_node is not None and path_node.type == "system_lib_string")
            record = {
                "spelling": spelling,
                "path": spelling,
                "system": system,
                "line": node.start_point.row + 1,
                "resolution": "external" if system else "unknown",
            }
            if len(includes) < _MAX_INCLUDES_PER_FILE:
                includes.append(record)
            else:
                warnings.append(f"{rel} exceeded the {_MAX_INCLUDES_PER_FILE}-include extraction limit")
            start_line, end_line = _line_range(node)
            text, actual_end, partial = bounded_source_span(lines, start_line, end_line)
            item = make_snippet(
                rel,
                start_line,
                actual_end,
                text,
                digest,
                "include",
                symbols=[],
                metadata={
                    "includes": [record],
                    "defined_symbols": [],
                    "references": [],
                    "role": "test" if is_test else "source",
                    "scope_name": "::".join(scope_parts),
                    "scope_kind": scope_kind,
                },
                partial=partial,
            )
            if item is not None:
                units.append({"snippet": item, "start_line": start_line})

        # Gather terminal identifiers from syntax nodes only. Comments,
        # string literals, and preprocessor argument blobs are never scanned
        # with a text regex.
        if node.type in _IDENTIFIER_TYPES:
            value = _node_text(node, raw)
            if value:
                file_symbols.append(value)

        for child in reversed(node.children):
            pending.append((child, child_scope, child_scope_kind))

    if visit_limited:
        warning = f"{rel} exceeded the bounded C/C++ syntax-node limit ({max_ast_nodes})"
        warnings.append(warning)
        return _fallback_result(
            rel,
            source,
            digest,
            language_name,
            lines,
            warning,
            make_snippet,
            max_snippet_chars,
            max_snippet_lines,
            source_symbols=sorted(set(file_symbols), key=str.casefold)[:max_symbols],
            includes=includes,
        )

    if tree.root_node.has_error:
        warnings.append(f"{rel} contains syntax errors; Tree-sitter recovered available C/C++ declarations")

    # Bound snippets before converting the units into index records. Sorting
    # by source position keeps deterministic output while preferring the
    # earliest declarations in files with unusually many candidates.
    units.sort(key=lambda item: (item.get("start_line", 1), item.get("kind", ""), item.get("id", "")))
    if len(units) > max_snippets:
        warnings.append(f"{rel} exceeded the snippet limit; omitted {len(units) - max_snippets} syntax snippets")
        units = units[:max_snippets]
    snippets = [item["snippet"] if "snippet" in item else item for item in units]
    snippets.sort(key=lambda item: (item["path"], item["start_line"], item["end_line"], item["kind"], item["id"]))

    if not snippets and source:
        fallback, fallback_warnings = _fallback_windows(
            rel, source, digest, lines, make_snippet, max_snippet_chars, max_snippet_lines
        )
        snippets.extend(fallback)
        warnings.extend(fallback_warnings)

    file_meta = {
        "sha256": digest,
        "size_bytes": len(raw),
        "parser": f"tree-sitter-{language_name}",
        "module": None,
        "defined_symbols": sorted(set(all_definitions), key=str.casefold)[:max_symbols],
        "includes": includes,
        "fallback": False,
        "warnings": warnings,
        "source_symbols": sorted(set(file_symbols), key=str.casefold)[:max_symbols],
    }
    return file_meta, snippets, False, warnings


def _append_unit(
    units: list[dict[str, Any]],
    node: Any,
    kind: str,
    source: str,
    raw: bytes,
    lines: list[str],
    scope_parts: tuple[str, ...],
    scope_kind: str,
    *,
    defined: list[str],
    qualified_name: str | None,
    references: list[str],
    reference_records: list[dict[str, Any]],
    symbols: list[str],
    shadowed: list[str],
    bounded_source_span: Callable[[list[str], int, int], tuple[str, int, bool]],
    max_snippet_chars: int,
    max_snippet_lines: int,
    max_symbols: int,
    role: str,
    make_snippet: Callable[..., dict[str, Any] | None],
    rel: str,
    digest: str,
    signature: str | None = None,
    symbol_kind: str | None = None,
) -> dict[str, Any] | None:
    start_line, end_line = _line_range(node)
    text, actual_end, partial = bounded_source_span(lines, start_line, end_line)
    if not text:
        return None
    # The callback applies the same exact-span character limit as Python
    # extraction. This guard covers edge cases where a single source line is
    # too large to fit the bounded candidate contract.
    if len(text) > max_snippet_chars or actual_end - start_line + 1 > max_snippet_lines:
        return None
    span_end_byte = min(node.end_byte, sum(len(line.encode("utf-8")) for line in lines[:actual_end]))
    span_start_byte = node.start_byte
    bounded_references, bounded_reference_records = _reference_data(
        node,
        raw,
        max_symbols,
        after_byte=span_start_byte,
        before_byte=span_end_byte,
    )
    bounded_symbols = _syntax_symbols(
        node,
        raw,
        max_symbols,
        after_byte=span_start_byte,
        before_byte=span_end_byte,
    )
    bounded_shadowed = [
        item for item in _bound_names(node, raw, before_byte=span_end_byte)
        if item not in defined
    ]
    metadata: dict[str, Any] = {
        "defined_symbols": defined[:max_symbols],
        "references": bounded_references,
        "reference_records": bounded_reference_records,
        "role": role,
        "partial": partial,
        "scope_name": "::".join(scope_parts),
        "scope_kind": scope_kind,
        "shadowed_symbols": bounded_shadowed[:max_symbols],
    }
    if qualified_name:
        metadata["qualified_name"] = qualified_name
    if signature is not None:
        body = node.child_by_field_name("body")
        signature_end = min(body.start_byte, span_end_byte) if body is not None else span_end_byte
        metadata["signature"] = raw[node.start_byte:signature_end].decode("utf-8", "replace")[:max_snippet_chars]
    if symbol_kind:
        metadata["symbol_kinds"] = {name: [symbol_kind] for name in defined[:max_symbols]}
    elif kind in {"function", "class", "type", "macro", "namespace"}:
        symbol_kind = "type" if kind in {"class", "type", "namespace"} else kind
        metadata["symbol_kinds"] = {name: [symbol_kind] for name in defined[:max_symbols]}
    # Keep `source` in the interface so callers can pass the decoded original
    # buffer without the helper retaining it beyond this extraction pass.
    del source, raw
    snippet = make_snippet(
        rel,
        start_line,
        actual_end,
        text,
        digest,
        kind,
        symbols=bounded_symbols,
        metadata=metadata,
        partial=partial,
    )
    if snippet is not None:
        units.append({"snippet": snippet, "start_line": start_line})
    return snippet


def _append_signature_unit(
    units: list[dict[str, Any]],
    node: Any,
    source: str,
    raw: bytes,
    lines: list[str],
    name: str,
    qualified_name: str,
    scope_parts: tuple[str, ...],
    scope_kind: str,
    references: list[str],
    shadowed: list[str],
    max_symbols: int,
    max_snippet_chars: int,
    max_snippet_lines: int,
    max_snippets: int,
    is_test: bool,
    make_snippet: Callable[..., dict[str, Any] | None],
    rel: str,
    digest: str,
) -> None:
    body = node.child_by_field_name("body")
    if body is None:
        return
    start_line = node.start_point.row + 1
    body_start_line = body.start_point.row + 1
    end_line = body_start_line - 1
    if end_line < start_line:
        return
    signature_text = "".join(lines[start_line - 1:end_line])
    if not signature_text or len(signature_text) > max_snippet_chars or end_line - start_line + 1 > max_snippet_lines:
        return
    signature_end_byte = sum(len(line.encode("utf-8")) for line in lines[:end_line])
    full_signature = raw[node.start_byte:min(body.start_byte, signature_end_byte)].decode("utf-8", "replace")
    symbols = _syntax_symbols(
        node,
        raw,
        max_symbols,
        before_byte=min(body.start_byte, signature_end_byte),
        after_byte=node.start_byte,
    )
    metadata: dict[str, Any] = {
        "defined_symbols": [name],
        "references": [],
        "reference_records": [],
        "role": "test" if is_test else "source",
        "scope_name": "::".join(scope_parts),
        "scope_kind": scope_kind,
        "shadowed_symbols": shadowed[:max_symbols],
        "signature": full_signature[:max_snippet_chars],
        "definition_kind": "function",
        "symbol_kinds": {name: ["function"]},
    }
    if qualified_name:
        metadata["qualified_name"] = qualified_name
    snippet = make_snippet(
        rel,
        start_line,
        end_line,
        signature_text,
        digest,
        "signature",
        symbols=symbols,
        metadata=metadata,
    )
    if snippet is not None:
        units.append({"snippet": snippet, "start_line": start_line})


def _append_function_body_windows(
    units: list[dict[str, Any]],
    head: dict[str, Any],
    node: Any,
    source: str,
    raw: bytes,
    lines: list[str],
    name: str,
    qualified_name: str,
    scope_parts: tuple[str, ...],
    scope_kind: str,
    *,
    role: str,
    max_symbols: int,
    max_snippet_chars: int,
    max_snippet_lines: int,
    max_windows: int,
    make_snippet: Callable[..., dict[str, Any] | None],
    rel: str,
    digest: str,
) -> None:
    """Add a few exact interior/tail windows for long function bodies.

    The first function candidate is the bounded head. These extra windows
    retain searchable code from later parts without copying an unbounded body.
    Their symbol and reference metadata comes only from each emitted window.
    """

    start_line, end_line = _line_range(node)
    body = node.child_by_field_name("body")
    if body is None:
        return
    head_end = int(head.get("end_line", start_line))
    remaining_start = max(head_end + 1, body.start_point.row + 1)
    if remaining_start > end_line:
        return
    remaining_length = end_line - remaining_start + 1
    max_lines = max(1, min(max_snippet_lines, 240))
    offsets = [
        remaining_start,
        remaining_start + max_lines,
        remaining_start + max(0, (remaining_length - max_lines) // 2),
        max(remaining_start, end_line - max_lines + 1),
    ]
    starts = sorted(set(value for value in offsets if remaining_start <= value <= end_line))[:max_windows]
    windows: list[tuple[int, int, str]] = []
    for window_start in starts:
        text, window_end, _ = _bounded_span(lines, window_start, end_line, max_snippet_chars, max_lines)
        if not text or any(window_start <= previous_end and window_end >= previous_start for previous_start, previous_end, _ in windows):
            continue
        windows.append((window_start, window_end, text))
    if not windows:
        return

    total = len(windows)
    for index, (window_start, window_end, text) in enumerate(windows, start=2):
        start_byte = sum(len(line.encode("utf-8")) for line in lines[:window_start - 1])
        end_byte = min(node.end_byte, sum(len(line.encode("utf-8")) for line in lines[:window_end]))
        symbols = _syntax_symbols(
            node,
            raw,
            max_symbols,
            after_byte=start_byte,
            before_byte=end_byte,
        )
        references, reference_records = _reference_data(
            node,
            raw,
            max_symbols,
            after_byte=start_byte,
            before_byte=end_byte,
        )
        shadowed = _bound_names(
            node,
            raw,
            after_byte=start_byte,
            before_byte=end_byte,
        )
        metadata: dict[str, Any] = {
            "defined_symbols": [],
            "references": references,
            "reference_records": reference_records,
            "role": role,
            "partial": True,
            "scope_name": "::".join(scope_parts),
            "scope_kind": scope_kind,
            "shadowed_symbols": shadowed[:max_symbols],
            "window_of": qualified_name or name,
            "window_index": index,
            "window_count": total + 1,
            "definition_window": True,
        }
        if qualified_name:
            metadata["qualified_name"] = qualified_name
        snippet = make_snippet(
            rel,
            window_start,
            window_end,
            text,
            digest,
            "function",
            symbols=symbols,
            metadata=metadata,
            partial=True,
        )
        if snippet is not None:
            units.append({"snippet": snippet, "start_line": window_start})


def _bounded_span(
    lines: list[str], start: int, end: int, max_chars: int, max_lines: int
) -> tuple[str, int, bool]:
    if start < 1 or start > len(lines):
        return "", start, False
    stop = min(end, len(lines), start + max_lines - 1)
    pieces: list[str] = []
    char_count = 0
    for line_number in range(start, stop + 1):
        line = lines[line_number - 1]
        if char_count + len(line) > max_chars:
            break
        pieces.append(line)
        char_count += len(line)
    if not pieces:
        return "", start, True
    actual_end = start + len(pieces) - 1
    return "".join(pieces), actual_end, actual_end < end


def _fallback_result(
    rel: str,
    source: str,
    digest: str,
    language_name: str,
    lines: list[str],
    warning: str,
    make_snippet: Callable[..., dict[str, Any] | None],
    max_snippet_chars: int,
    max_snippet_lines: int,
    *,
    source_symbols: list[str] | None = None,
    includes: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], bool, list[str]]:
    snippets, extra_warnings = _fallback_windows(
        rel, source, digest, lines, make_snippet, max_snippet_chars, max_snippet_lines
    )
    warnings = [warning, *extra_warnings]
    return (
        {
            "sha256": digest,
            "size_bytes": len(source.encode("utf-8")),
            "parser": f"tree-sitter-{language_name}",
            "module": None,
            "defined_symbols": [],
            "includes": includes or [],
            "fallback": True,
            "warnings": warnings,
            "source_symbols": source_symbols or [],
        },
        snippets,
        True,
        warnings,
    )


def _fallback_windows(
    rel: str,
    source: str,
    digest: str,
    lines: list[str],
    make_snippet: Callable[..., dict[str, Any] | None],
    max_snippet_chars: int,
    max_snippet_lines: int,
) -> tuple[list[dict[str, Any]], list[str]]:
    snippets: list[dict[str, Any]] = []
    warnings: list[str] = []
    index = 0
    window = 0
    max_chars = min(max_snippet_chars, 12_000)
    max_lines = min(max_snippet_lines, 80)
    while index < len(lines):
        start_index = index
        pieces: list[str] = []
        chars = 0
        while index < len(lines) and len(pieces) < max_lines:
            line = lines[index]
            if len(line) > max_chars:
                if pieces:
                    break
                warnings.append(f"{rel}:{index + 1} contains an oversized line and was omitted")
                index += 1
                start_index = index
                continue
            if chars + len(line) > max_chars:
                break
            pieces.append(line)
            chars += len(line)
            index += 1
        if not pieces:
            if index == start_index:
                index += 1
            continue
        window += 1
        start = start_index + 1
        end = start_index + len(pieces)
        item = make_snippet(
            rel,
            start,
            end,
            "".join(pieces),
            digest,
            "fallback",
            symbols=[],
            metadata={
                "fallback": True,
                "window": window,
                "role": "source",
                "defined_symbols": [],
                "references": [],
            },
            partial=True,
        )
        if item is not None:
            snippets.append(item)
    return snippets, warnings


def _line_range(node: Any) -> tuple[int, int]:
    start_line = node.start_point.row + 1
    end_line = node.end_point.row + 1
    # Tree-sitter reports the next row when a directive or declaration ends
    # exactly after its trailing newline. The indexed snippet remains the
    # source line containing the final token, not the following declaration.
    if node.end_point.column == 0 and node.end_point.row > node.start_point.row:
        end_line -= 1
    return start_line, max(start_line, end_line)


def _node_text(node: Any, raw: bytes) -> str:
    return raw[node.start_byte:node.end_byte].decode("utf-8", "replace")


def _node_name(node: Any, raw: bytes) -> str:
    name = node.child_by_field_name("name")
    if name is None:
        name = node.child_by_field_name("declarator")
    if name is None:
        return ""
    if name.type in {"function_declarator", "pointer_declarator", "reference_declarator", "parenthesized_declarator"}:
        return _declarator_name(name, raw)
    return _node_text(name, raw)


def _declarator_name(node: Any, raw: bytes) -> str:
    if node is None:
        return ""
    if node.type in _CALL_NAME_TYPES:
        return _node_text(node, raw)
    if node.type in {"qualified_identifier", "scoped_identifier", "operator_cast"}:
        # Keep the full nested-name-specifier for out-of-class definitions,
        # e.g. `Type::method`, before callers reduce it to a simple symbol.
        return _node_text(node, raw)
    # Declarations wrap the binding identifier through pointer, array,
    # function, reference, and qualified declarator nodes. Follow the explicit
    # declarator field where available before looking through named children.
    child = node.child_by_field_name("declarator")
    if child is not None and child is not node:
        return _declarator_name(child, raw)
    candidates = [item for item in node.named_children if item.type in _CALL_NAME_TYPES or item.child_by_field_name("declarator") is not None]
    if len(candidates) == 1:
        return _declarator_name(candidates[0], raw)
    if candidates:
        return _declarator_name(candidates[-1], raw)
    return ""


def _plain_name(name: str) -> str:
    value = name.strip()
    if "::" in value:
        value = value.rsplit("::", 1)[-1]
    if value.startswith("~"):
        return value
    return value


def _scope_components(name: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in name.split("::") if part.strip())


def _qualify(scope_parts: tuple[str, ...], name: str) -> str:
    if not name:
        return ""
    value = name.strip()
    if value.startswith("::"):
        return "::".join(_scope_components(value))
    components = _scope_components(value)
    if components[:len(scope_parts)] == scope_parts:
        return "::".join(components)
    return "::".join((*scope_parts, *components))


def _qualified_declarator_name(name: str, scope_parts: tuple[str, ...]) -> str:
    return _qualify(scope_parts, name)


def _type_span_node(node: Any) -> Any | None:
    parent = node.parent
    while parent is not None and parent.type in {"template_declaration", "declaration", "type_definition"}:
        if parent.type == "type_definition":
            # The enclosing typedef statement emits both the tag and alias.
            return None
        if parent.type in {"template_declaration", "declaration"}:
            return parent
        parent = parent.parent
    return node


def _defined_names(node: Any, raw: bytes) -> list[str]:
    names: list[str] = []
    if node.type in {"type_definition", "alias_declaration", "using_declaration"}:
        alias = node.child_by_field_name("declarator") or node.child_by_field_name("name") or node.child_by_field_name("alias")
        if alias is not None:
            alias_name = _declarator_name(alias, raw)
            if alias_name:
                names.append(_plain_name(alias_name))
        # Preserve a tag introduced by a typedef struct/enum declaration.
        for descendant in _descendants(node):
            if descendant.type in _SCOPE_TYPE_NAMES:
                tag = descendant.child_by_field_name("name")
                if tag is not None:
                    names.append(_plain_name(_node_text(tag, raw)))
    else:
        for declarator in _declarators(node, raw):
            name = _declarator_name(declarator, raw)
            if name:
                names.append(_plain_name(name))
        type_node = node.child_by_field_name("type")
        if type_node is not None and type_node.type in _SCOPE_TYPE_NAMES:
            tag = type_node.child_by_field_name("name")
            if tag is not None:
                names.append(_plain_name(_node_text(tag, raw)))
    return _unique(names)


def _declarators(node: Any, raw: bytes) -> list[Any]:
    result: list[Any] = []
    for index, child in enumerate(node.children):
        if node.field_name_for_child(index) == "declarator":
            if child.type == "init_declarator":
                inner = child.child_by_field_name("declarator")
                if inner is not None:
                    result.append(inner)
            else:
                result.append(child)
        elif child.type == "init_declarator":
            inner = child.child_by_field_name("declarator")
            if inner is not None:
                result.append(inner)
    if not result:
        direct = node.child_by_field_name("declarator")
        if direct is not None:
            result.append(direct)
    return result


def _binding_ranges(node: Any, raw: bytes) -> set[tuple[int, int]]:
    ranges: set[tuple[int, int]] = set()
    for current in _descendants(node):
        if current.type in _DECLARATION_NAMES | {"parameter_declaration", "init_declarator"}:
            for declarator in _declarators(current, raw):
                name_node = _terminal_name_node(declarator)
                if name_node is not None:
                    ranges.add((name_node.start_byte, name_node.end_byte))
        if current.type in _SCOPE_TYPE_NAMES | {"namespace_definition"}:
            name = current.child_by_field_name("name")
            if name is not None:
                ranges.add((name.start_byte, name.end_byte))
        if current.type == "function_definition":
            declarator = current.child_by_field_name("declarator")
            name_node = _terminal_name_node(declarator)
            if name_node is not None:
                ranges.add((name_node.start_byte, name_node.end_byte))
        if current.type in _TYPE_DEFINITION_NAMES:
            for name in _defined_name_nodes(current, raw):
                ranges.add((name.start_byte, name.end_byte))
    return ranges


def _bound_names(
    node: Any,
    raw: bytes,
    *,
    after_byte: int | None = None,
    before_byte: int | None = None,
) -> list[str]:
    result: list[str] = []
    ranges = _binding_ranges(node, raw)
    for current in _descendants(node):
        if after_byte is not None and current.end_byte <= after_byte:
            continue
        if before_byte is not None and current.start_byte >= before_byte:
            continue
        if current.type in _IDENTIFIER_TYPES and (current.start_byte, current.end_byte) in ranges:
            result.append(_node_text(current, raw))
    return _unique(result)


def _defined_name_nodes(node: Any, raw: bytes) -> list[Any]:
    result: list[Any] = []
    alias = node.child_by_field_name("declarator") or node.child_by_field_name("name") or node.child_by_field_name("alias")
    if alias is not None:
        terminal = _terminal_name_node(alias)
        if terminal is not None:
            result.append(terminal)
    for descendant in _descendants(node):
        if descendant.type in _SCOPE_TYPE_NAMES:
            name = descendant.child_by_field_name("name")
            if name is not None:
                result.append(name)
    return result


def _terminal_name_node(node: Any) -> Any | None:
    if node is None:
        return None
    if node.type in _IDENTIFIER_TYPES | {"operator_name", "destructor_name"}:
        if node.type in {"qualified_identifier", "scoped_identifier"}:
            children = [item for item in node.named_children if item.type in _IDENTIFIER_TYPES | {"operator_name", "destructor_name"}]
            return _terminal_name_node(children[-1]) if children else node
        return node
    child = node.child_by_field_name("declarator")
    if child is not None:
        return _terminal_name_node(child)
    candidates = [item for item in node.named_children if _contains_identifier(item)]
    if candidates:
        return _terminal_name_node(candidates[-1])
    return None


def _contains_identifier(node: Any) -> bool:
    stack = [node]
    visited = 0
    while stack and visited < _MAX_SUBTREE_NODES:
        current = stack.pop()
        visited += 1
        if current.type in _IDENTIFIER_TYPES | {"operator_name", "destructor_name"}:
            return True
        stack.extend(current.children)
    return False


def _syntax_symbols(
    node: Any,
    raw: bytes,
    max_symbols: int,
    before_byte: int | None = None,
    after_byte: int | None = None,
) -> list[str]:
    result: list[str] = []
    stack = [node]
    visited = 0
    while stack and len(result) < max_symbols:
        current = stack.pop()
        visited += 1
        if visited > 50_000:
            break
        if after_byte is not None and current.end_byte <= after_byte:
            continue
        if before_byte is not None and current.start_byte >= before_byte:
            continue
        if current.type in _STRING_OR_COMMENT_TYPES or current.type == "preproc_arg":
            continue
        if current.type in _IDENTIFIER_TYPES:
            text = _node_text(current, raw)
            if text:
                result.append(text)
            continue
        stack.extend(reversed(current.children))
    return _unique(result)[:max_symbols]


def _reference_data(
    node: Any,
    raw: bytes,
    max_symbols: int,
    *,
    after_byte: int | None = None,
    before_byte: int | None = None,
) -> tuple[list[str], list[dict[str, Any]]]:
    bindings = _binding_ranges(node, raw)
    references: list[str] = []
    records: list[dict[str, Any]] = []
    for current in _descendants(node):
        if after_byte is not None and current.end_byte <= after_byte:
            continue
        if before_byte is not None and current.start_byte >= before_byte:
            continue
        if current.type in _IDENTIFIER_TYPES | {"call_expression"}:
            if after_byte is not None and current.start_byte < after_byte:
                continue
            if before_byte is not None and current.end_byte > before_byte:
                continue
        if current.type in _STRING_OR_COMMENT_TYPES or current.type == "preproc_arg":
            continue
        if current.type in _IDENTIFIER_TYPES and (current.start_byte, current.end_byte) not in bindings:
            text = _node_text(current, raw)
            if text:
                references.append(text)
        if current.type == "call_expression":
            callee = current.child_by_field_name("function")
            if callee is not None and callee.type in _CALL_NAME_TYPES:
                text = _node_text(callee, raw)
                simple = _plain_name(text)
                if simple and not text.startswith("operator"):
                    records.append({"name": simple, "kind": "call", "line": callee.start_point.row + 1})
        elif current.type in {"type_identifier", "sized_type_specifier"}:
            # Type references are useful for local declaration links. Only
            # actual type_identifier leaves are accepted below.
            if current.type == "type_identifier" and (current.start_byte, current.end_byte) not in bindings:
                text = _node_text(current, raw)
                if text:
                    records.append({"name": text, "kind": "type", "line": current.start_point.row + 1})
        if len(references) >= max_symbols and len(records) >= max_symbols:
            break
    refs = _unique(references)[:max_symbols]
    record_map: dict[tuple[str, str], dict[str, Any]] = {}
    for record in records:
        key = (record["name"], record["kind"])
        record_map.setdefault(key, record)
    ordered_records = sorted(record_map.values(), key=lambda item: (item["line"], item["name"], item["kind"]))[:max_symbols]
    return refs, ordered_records


def _function_signature(node: Any, raw: bytes) -> str:
    body = node.child_by_field_name("body")
    if body is None:
        return ""
    return raw[node.start_byte:body.start_byte].decode("utf-8", "replace")


def _include_spelling(node: Any, raw: bytes) -> str:
    if node is None:
        return ""
    value = _node_text(node, raw).strip()
    if node.type == "system_lib_string" and value.startswith("<") and value.endswith(">"): 
        return value[1:-1]
    if value.startswith('"') and value.endswith('"'):
        return value[1:-1]
    return value


def _descendants(node: Any):
    stack = [node]
    visited = 0
    while stack and visited < _MAX_SUBTREE_NODES:
        current = stack.pop()
        visited += 1
        yield current
        stack.extend(reversed(current.children))


def _contains_node_type(node: Any, node_type: str) -> bool:
    return any(current.type == node_type for current in _descendants(node))


def _unique(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result
