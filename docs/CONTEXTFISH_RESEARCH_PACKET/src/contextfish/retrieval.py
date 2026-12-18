"""Transparent lexical and diagnostic candidate retrieval."""

from __future__ import annotations

import io
import os
import re
import tokenize
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


_MAX_POOL = 128
_DEFAULT_LIMIT = 128
RETRIEVAL_VERSION = "contextfish.retrieval.lexical.v2"
_SCORER_METADATA = {
    "version": RETRIEVAL_VERSION,
    "value_ceiling": 1000,
    "candidate_minimum_value": 12,
    "exact_identifier_bonus": 28,
    "exact_identifier_bonus_ceiling": 84,
    "document_frequency_unit": "distinct indexed files",
    "term_weight": {"base": 8, "rarity_scale": 32},
    "channel_weight_percent": {"path": 55, "code": 100, "other_text": 62, "comments_docstrings": 30},
    "include_context_factor_percent": 35,
    "graph_candidate_bonus": {"imports": 42, "test_reference": 68, "references": 38, "include_context": 12},
    "graph_bonus_policy": "best applicable edge bonus once per candidate; at most three graph reasons",
    "boilerplate_factor_percent": {"ignore_pattern_files": 35, "hidden_files": 65, "configuration_files": 75, "other": 100},
    "diagnostic_multiplier_percent": 150,
    "coverage_value": 100,
    "coverage_max_document_fraction_percent": 30,
    "coverage_max_per_candidate": 4,
    "coverage_policy": "visible code or ordinary body text only; excludes comments, common terms, and terms over the document-frequency threshold",
    "comments_can_cover": False,
    "exact_identifier_query_policy": "identifier-shaped or explicitly formatted query names must match a visible code identifier; stopwords, common names, and language keywords are excluded",
    "relationship_policy": "whitelisted kinds require a recognized explicit confidence",
    "pool_max": 128,
    "pool_order": "pins and direct anchors first, then file-balanced score passes",
}
_WORD_RE = re.compile(r"[A-Za-z_][A-Za-z_0-9]*|\d+")
_CAMEL_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z]|\b)|[A-Z]?[a-z]+|[A-Z]+|\d+")
_EXPLICIT_IDENTIFIER_FOLLOW_RE = re.compile(
    r"\s*(?:\(|(?:::|->)\s*[A-Za-z_][A-Za-z_0-9]*|\.[A-Za-z_][A-Za-z_0-9]*)"
)
_PATH_RE = re.compile(
    r"(?P<path>(?:[A-Za-z]:)?(?:[A-Za-z0-9_.@+~-]+[/\\])+[A-Za-z0-9_.@+~-]+"
    r"|[A-Za-z0-9_.@+~-]+\.(?:pyi?|md|rst|txt|toml|ya?ml|json|cfg|ini|cpp|cxx|cc|hpp|hxx|hh|c|h))"
    r"(?:(?::|\()(?P<line>\d+)(?::\d+)?\)?)?",
    re.IGNORECASE,
)
_TRACEBACK_PATH_RE = re.compile(r"File\s+[\"'](?P<path>[^\"']+)[\"']\s*,\s*line\s+(?P<line>\d+)", re.IGNORECASE)

_STOPWORDS = {
    "a", "about", "above", "after", "again", "all", "also", "am", "an",
    "and", "any", "are", "as", "at", "be", "because", "been", "before",
    "being", "below", "between", "both", "but", "by", "can", "cannot",
    "could", "did", "do", "does", "doing", "down", "during", "each",
    "few", "for", "from", "further", "get", "got", "had", "has", "have",
    "having", "he", "her", "here", "hers", "him", "his", "how", "i", "if",
    "in", "into", "is", "it", "its", "itself", "just", "me", "more", "most",
    "my", "no", "nor", "not", "of", "off", "on", "once", "only", "or",
    "other", "our", "out", "over", "own", "please", "same", "she", "should",
    "so", "some", "such", "than", "that", "the", "their", "them", "then",
    "there", "these", "they", "this", "those", "through", "to", "too", "under",
    "until", "up", "very", "was", "we", "were", "what", "when", "where",
    "which", "while", "who", "whom", "why", "will", "with", "would", "you",
    "your", "bug", "issue", "fix", "code", "test", "tests", "failure", "error",
    "source", "sources", "snippet", "snippets", "function", "functions", "method", "methods",
    "called", "calls", "implementation", "implementations", "return", "returns",
    "trace", "identify", "needed", "need", "explain", "describe", "show",
}
_COMMON_SYMBOLS = {
    "args", "kwargs", "self", "cls", "main", "run", "get", "set", "load",
    "save", "update", "create", "delete", "test", "setup", "teardown", "name",
    "value", "data", "result", "item", "items", "path", "file", "read", "write",
}
_EXACT_IDENTIFIER_STOPWORDS = {
    "auto", "bool", "case", "char", "const", "else", "enum", "false", "float",
    "for", "if", "int", "long", "namespace", "nullptr", "return", "short", "signed",
    "static", "struct", "switch", "template", "this", "true", "typedef", "typename",
    "unsigned", "using", "void", "volatile", "while",
}
_CONFIG_SUFFIXES = {".cfg", ".conf", ".ini", ".json", ".jsonc", ".lock", ".properties", ".toml", ".xml", ".yaml", ".yml"}
_TRUSTED_RELATIONSHIP_KINDS = {"imports", "test_reference", "references"}
_TRUSTED_RELATIONSHIP_CONFIDENCE = {
    "static", "resolved_import_binding", "local_include", "syntax_inferred_unique_local_name",
}


def retrieve(
    index: dict[str, Any],
    task: str,
    diagnostics: str = "",
    pins: list[str] | None = None,
    limit: int = _DEFAULT_LIMIT,
) -> dict[str, Any]:
    """Retrieve a bounded, explainable set of source snippets.

    Diagnostic line anchors and explicit pins are retained before optional
    lexical candidates are ranked.  Pins are resolved to whole-file snippets
    produced by :func:`contextfish.indexer.build_index`.
    """

    if not isinstance(index, dict) or not isinstance(index.get("snippets"), list):
        raise ValueError("index must contain a snippets list")
    if not isinstance(task, str) or not isinstance(diagnostics, str):
        raise ValueError("task and diagnostics must be strings")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        raise ValueError("limit must be a non-negative integer")

    pool_limit = min(limit, _MAX_POOL)
    pin_paths = _normalize_pins(index, pins or [])
    snippets = [item for item in index["snippets"] if isinstance(item, dict) and isinstance(item.get("id"), str)]
    by_id = {item["id"]: item for item in snippets}
    by_path: dict[str, list[dict[str, Any]]] = defaultdict(list)
    file_snippets: dict[str, dict[str, Any]] = {}
    for item in snippets:
        path = _norm_rel(item.get("path", ""))
        if not path:
            continue
        by_path[path].append(item)
        if item.get("kind") == "file":
            file_snippets[path] = item

    missing_pins = [path for path in pin_paths if path not in file_snippets]
    if missing_pins:
        missing = ", ".join(missing_pins)
        raise ValueError(
            f"pinned file(s) are not indexed: {missing}; pass them to build_index(include_paths=...) "
            "and check that each path is a supported, safe text file"
        )

    task_terms = _concept_terms(task)
    diagnostic_terms = _concept_terms(diagnostics)
    lexical_data = {item["id"]: _snippet_lexical_data(item) for item in snippets}
    term_frequencies, corpus_size = _corpus_term_frequencies(
        snippets,
        {ident: data[0] for ident, data in lexical_data.items()},
    )
    exact_query_names = _explicit_query_identifiers(task + "\n" + diagnostics)
    # Diagnostics carry stronger weight when repeated in a stack trace or
    # failure message, but each concept is still represented only once.
    all_terms = set(task_terms) | set(diagnostic_terms)
    anchors = _extract_path_anchors(index, task, diagnostics, by_path)
    pin_ids = {file_snippets[path]["id"] for path in pin_paths}
    candidates: dict[str, dict[str, Any]] = {}
    anchor_ids: set[str] = set()
    relation_seed_ids: set[str] = set()

    for snippet in snippets:
        ident = snippet["id"]
        path = _norm_rel(snippet.get("path", ""))
        kind = snippet.get("kind")
        if kind == "file" and ident not in pin_ids:
            continue
        if kind == "file" and ident in pin_ids:
            pin_channels = lexical_data[ident][0]
            terms = pin_channels["code"] | pin_channels["other"]
            pin_cover_terms = terms & all_terms & _informative_terms(all_terms, term_frequencies, corpus_size)
            covers = sorted(
                pin_cover_terms,
                key=lambda term: (-_term_weight(term, term_frequencies, corpus_size), term),
            )[:4]
            candidates[ident] = _candidate_copy(
                snippet,
                value=0,
                covers=covers,
                mandatory=True,
                reasons=[f"explicitly pinned whole file {path}"],
            )
            continue

        channels, source_identifiers = lexical_data[ident]
        all_snippet_terms = set().union(*channels.values())
        matched_task = task_terms & all_snippet_terms
        matched_diagnostic = diagnostic_terms & all_snippet_terms
        value, matched_by_channel = _lexical_value(
            matched_task,
            matched_diagnostic,
            channels,
            term_frequencies,
            corpus_size,
            path,
        )
        if kind == "include":
            value = value * 35 // 100
        informative = _informative_terms(
            all_terms,
            term_frequencies,
            corpus_size,
        )
        cover_evidence = channels["code"]
        if _file_content_factor(path) >= 80:
            cover_evidence |= channels["other"]
        # Comments can add weak lexical evidence, but they cannot claim that a
        # candidate covers a task concept.
        cover_terms = (matched_task | matched_diagnostic) & informative & cover_evidence
        # Covers feed a fixed 100-point objective downstream. Keep only the
        # strongest few concepts so broad or repetitive spans cannot collect
        # a large bonus from weak lexical overlap.
        covers = sorted(
            cover_terms,
            key=lambda term: (-_term_weight(term, term_frequencies, corpus_size), term),
        )[:4]
        reasons: list[str] = []
        if matched_task:
            examples = _first(matched_task, 5)
            reasons.append("matches task terms: " + ", ".join(examples))
        if matched_diagnostic:
            examples = _first(matched_diagnostic, 5)
            reasons.append("matches diagnostic terms: " + ", ".join(examples))

        code_matches = matched_by_channel["code"]
        comment_matches = matched_by_channel["comment"]
        if code_matches:
            reasons.append("matches code identifiers or syntax: " + ", ".join(_first(code_matches, 4)))
        if comment_matches:
            reasons.append("some lexical matches occur in comments or docstrings")
        rare_matches = {
            term for term in matched_task | matched_diagnostic
            if _is_informative_term(term, term_frequencies, corpus_size)
        }
        if rare_matches:
            examples = _first(rare_matches, 4)
            frequency_text = ", ".join(
                f"{term} in {term_frequencies.get(term, 0)}/{corpus_size} files"
                for term in examples
            )
            reasons.append("higher-information repository terms: " + frequency_text)

        if _is_partial(snippet):
            value = int(value * 0.85)
            reasons.append("source span is partial")
        if snippet.get("fallback") or kind == "fallback":
            value = int(value * 0.8)
            reasons.append("source used bounded text fallback")

        is_anchor, anchor_boost, anchor_reasons = _is_anchor(snippet, path, anchors)
        if is_anchor:
            value += anchor_boost
            reasons.extend(anchor_reasons)
            anchor_ids.add(ident)

        # Exact identifier spellings are especially useful when diagnostics
        # identify a symbol that has a nearby definition or reference.
        exact_symbols = _matching_exact_symbols(exact_query_names, source_identifiers)
        if exact_symbols:
            value += min(84, 28 * len(exact_symbols))
            reasons.append("contains exact identifier(s): " + ", ".join(_first(exact_symbols, 3)))

        path_matches = (matched_task | matched_diagnostic) & channels["path"]
        if is_anchor or exact_symbols or (code_matches & informative):
            relation_seed_ids.add(ident)
        if _is_ignore_pattern_file(path) and not path_matches and not is_anchor and not exact_symbols:
            continue
        if value >= 12 or is_anchor or exact_symbols:
            candidates[ident] = _candidate_copy(
                snippet,
                value=max(0, min(1000, value)),
                covers=covers,
                mandatory=False,
                reasons=_unique_strings(reasons),
            )

    # Pins are explicit and mandatory even if the task contains no searchable
    # words. They have already been inserted above.
    for ident in pin_ids:
        if ident in candidates:
            continue
        snippet = by_id[ident]
        candidates[ident] = _candidate_copy(
            snippet,
            value=0,
            covers=[],
            mandatory=True,
            reasons=[f"explicitly pinned whole file {_norm_rel(snippet.get('path', ''))}"],
        )

    relationships: list[dict[str, Any]] = []
    graph = [item for item in index.get("relationships", []) if isinstance(item, dict)]
    graph_bonus_by_id: dict[str, int] = {}
    graph_reasons_by_id: dict[str, list[str]] = {}
    # Static graph edges expand high-confidence anchors by one hop. They earn a
    # modest value so a test or imported implementation survives pool capping.
    for edge in graph:
        a, b = edge.get("a"), edge.get("b")
        if a not in by_id or b not in by_id:
            continue
        kind = str(edge.get("kind", "related"))
        if not _trusted_relationship(edge):
            continue
        source, target = by_id[a], by_id[b]
        if _is_partial(source) or _is_partial(target):
            continue
        if a in relation_seed_ids:
            _add_graph_candidate(
                candidates, target, kind, source, outgoing=True, confidence=edge["confidence"],
                graph_bonus_by_id=graph_bonus_by_id, graph_reasons_by_id=graph_reasons_by_id,
            )
        if b in relation_seed_ids:
            _add_graph_candidate(
                candidates, source, kind, target, outgoing=False, confidence=edge["confidence"],
                graph_bonus_by_id=graph_bonus_by_id, graph_reasons_by_id=graph_reasons_by_id,
            )

    # Return only edges whose endpoints both survived the candidate-pool cap.
    # This keeps the downstream Rust protocol free of unknown candidate IDs.
    # The final filtering is done after capping below.
    all_relevant_ids = set(candidates)
    for edge in graph:
        a, b = edge.get("a"), edge.get("b")
        if a not in all_relevant_ids or b not in all_relevant_ids:
            continue
        kind = str(edge.get("kind", "related"))
        if not _trusted_relationship(edge):
            continue
        if _is_partial(by_id[a]) or _is_partial(by_id[b]):
            continue
        relationships.append({
            "a": a,
            "b": b,
            "bonus": _relationship_bonus(kind),
            "kind": kind,
            "confidence": edge["confidence"],
        })

    pin_order = sorted(pin_ids)
    anchor_order = sorted(
        (ident for ident in anchor_ids if ident in candidates and ident not in pin_ids),
        key=lambda ident: (-candidates[ident]["value"], ident),
    )
    other_order = sorted(
        (ident for ident in candidates if ident not in pin_ids and ident not in anchor_ids),
        key=lambda ident: (-candidates[ident]["value"], ident),
    )
    ordered: list[str] = []
    seen: set[str] = set()
    for ident in [*pin_order, *anchor_order, *other_order]:
        if ident not in seen:
            seen.add(ident)
            ordered.append(ident)

    # Pins and direct diagnostic/task anchors receive the available slots first.
    # If explicit pins alone exceed the requested cap they are all retained.
    mandatory_ids = [ident for ident in ordered if candidates[ident]["mandatory"]]
    selected_ids = list(mandatory_ids)
    remaining = max(0, pool_limit - len(selected_ids))
    for ident in anchor_order:
        if ident in selected_ids:
            continue
        if remaining <= 0:
            break
        selected_ids.append(ident)
        remaining -= 1
    diverse_order = _diversified_order(other_order, candidates, remaining)
    for ident in diverse_order:
        if ident in selected_ids:
            continue
        if remaining <= 0:
            break
        selected_ids.append(ident)
        remaining -= 1

    selected_set = set(selected_ids)
    omitted_count = max(0, len(candidates) - len(selected_set))
    if len(mandatory_ids) > pool_limit:
        warnings = [f"{len(mandatory_ids)} mandatory pinned files exceed retrieval limit {pool_limit}; all pins were retained"]
    else:
        warnings = []
    if any(ident in anchor_ids and ident not in selected_set for ident in anchor_ids):
        warnings.append("some direct anchors exceeded the retrieval limit; strongest anchors were retained")

    final_candidates = [candidates[ident] for ident in selected_ids]
    _add_overlap_conflicts(final_candidates)
    relationships = [edge for edge in relationships if edge["a"] in selected_set and edge["b"] in selected_set]
    relationships.sort(key=lambda edge: (edge["a"], edge["b"], edge["kind"]))

    index_warnings = index.get("warnings", [])
    if isinstance(index_warnings, list):
        warnings.extend(str(item) for item in index_warnings if isinstance(item, str))
    return {
        "candidates": final_candidates,
        "relationships": relationships,
        "omitted_count": omitted_count,
        "warnings": _unique_strings(warnings),
        "scorer": {
            **_SCORER_METADATA,
            "term_weight": dict(_SCORER_METADATA["term_weight"]),
            "channel_weight_percent": dict(_SCORER_METADATA["channel_weight_percent"]),
            "boilerplate_factor_percent": dict(_SCORER_METADATA["boilerplate_factor_percent"]),
        },
    }


def _normalize_pins(index: dict[str, Any], pins: list[str]) -> list[str]:
    if not isinstance(pins, list):
        raise ValueError("pins must be a list of repository-relative file paths")
    root = Path(str(index.get("repo", "."))).expanduser()
    try:
        root = root.resolve()
    except OSError:
        pass
    result: set[str] = set()
    for raw in pins:
        if not isinstance(raw, (str, os.PathLike)):
            raise ValueError(f"invalid pinned path: {raw!r}")
        path = Path(raw).expanduser()
        if path.is_absolute():
            absolute = Path(os.path.abspath(path))
        else:
            absolute = Path(os.path.abspath(root / path))
        try:
            if os.path.commonpath((str(root), str(absolute))) != str(root):
                raise ValueError(f"pinned path is outside the repository: {raw}")
        except ValueError as exc:
            if str(exc).startswith("pinned path"):
                raise
            raise ValueError(f"pinned path is outside the repository: {raw}") from exc
        relative = absolute.relative_to(root).as_posix()
        if not relative or relative == ".":
            raise ValueError(f"pinned path is not a file: {raw}")
        result.add(_norm_rel(relative))
    return sorted(result)


def _extract_path_anchors(
    index: dict[str, Any],
    task: str,
    diagnostics: str,
    by_path: dict[str, list[dict[str, Any]]],
) -> dict[str, list[dict[str, Any]]]:
    root = Path(str(index.get("repo", "."))).expanduser()
    anchors: dict[str, list[dict[str, Any]]] = defaultdict(list)
    paths = set(by_path)
    basename_paths: dict[str, list[str]] = defaultdict(list)
    for path in paths:
        basename_paths[Path(path).name.casefold()].append(path)
    for text, source in ((task, "task"), (diagnostics, "diagnostic")):
        found = [(match.group("path"), match.group("line")) for match in _PATH_RE.finditer(text)]
        found.extend((match.group("path"), match.group("line")) for match in _TRACEBACK_PATH_RE.finditer(text))
        for raw_value, line_text in found:
            raw_path = raw_value.replace("\\", "/")
            possible: list[str] = []
            candidate = Path(raw_path)
            if candidate.is_absolute():
                try:
                    relative = Path(os.path.abspath(candidate)).relative_to(root.resolve()).as_posix()
                    possible.append(_norm_rel(relative))
                except (OSError, ValueError):
                    pass
            else:
                possible.append(_norm_rel(raw_path.removeprefix("./")))
            matches = [path for path in possible if path in paths]
            if not matches:
                name_matches = basename_paths.get(Path(raw_path).name.casefold(), [])
                if len(name_matches) == 1:
                    matches = name_matches
            for path in matches:
                anchors[path].append({
                    "source": source,
                    "line": int(line_text) if line_text else None,
                    "raw": raw_path,
                })
    return anchors


def _is_anchor(snippet: dict[str, Any], path: str, anchors: dict[str, list[dict[str, Any]]]) -> tuple[bool, int, list[str]]:
    refs = anchors.get(path, [])
    if not refs:
        return False, 0, []
    if snippet.get("kind") == "file":
        return False, 0, []
    value = 0
    reasons: list[str] = []
    start, end = int(snippet.get("start_line", 1)), int(snippet.get("end_line", 1))
    for ref in refs:
        source = ref["source"]
        line = ref.get("line")
        if line is None:
            value = max(value, 110 if source == "task" else 130)
            reasons.append(f"{source} names file {path}")
        elif start <= line <= end:
            value = max(value, 320 if source == "diagnostic" else 260)
            reasons.append(f"{source} points to {path}:{line}")
        elif start <= line + 3 and end >= line - 3:
            value = max(value, 150 if source == "diagnostic" else 120)
            reasons.append(f"{source} points near {path}:{line}")
    return value > 0, value, reasons


def _concept_terms(text: str) -> set[str]:
    result: set[str] = set()
    for token in _WORD_RE.findall(text):
        if token.isdigit():
            continue
        parts = _split_identifier(token)
        for part in parts:
            normalized = part.casefold()
            if len(normalized) >= 2 and normalized not in _STOPWORDS:
                result.add(normalized)
    return result


def _corpus_term_frequencies(
    snippets: list[dict[str, Any]],
    channels_by_id: dict[str, dict[str, set[str]]] | None = None,
) -> tuple[Counter[str], int]:
    """Count how many distinct indexed files contain each lexical concept."""
    terms_by_path: dict[str, set[str]] = defaultdict(set)
    for snippet in snippets:
        path = _norm_rel(snippet.get("path", ""))
        if path:
            channels = (channels_by_id or {}).get(snippet["id"])
            if channels is None:
                channels = _snippet_term_channels(snippet)
            terms_by_path[path].update(set().union(*channels.values()))
    frequencies: Counter[str] = Counter()
    for terms in terms_by_path.values():
        frequencies.update(terms)
    return frequencies, max(1, len(terms_by_path))


def _snippet_lexical_data(snippet: dict[str, Any]) -> tuple[dict[str, set[str]], set[str]]:
    """Return cached lexical channels and source-side identifier spellings."""
    path = _concept_terms(str(snippet.get("path", "")))
    code: set[str] = set()
    comments: set[str] = set()
    other: set[str] = set()
    code_identifiers: set[str] = set()
    text = str(snippet.get("text", ""))

    # Syntax metadata is cross-checked against the emitted source slice below.
    metadata_identifiers: set[str] = set()
    for key in ("defined_symbols", "references", "signature"):
        value = snippet.get(key)
        if isinstance(value, str):
            metadata_identifiers.update(_WORD_RE.findall(value))
        elif isinstance(value, list):
            metadata_identifiers.update(
                token
                for item in value if isinstance(item, str)
                for token in _WORD_RE.findall(item)
            )
    symbols = snippet.get("symbols", [])
    if isinstance(symbols, list):
        metadata_identifiers.update(
            token
            for item in symbols if isinstance(item, str)
            for token in _WORD_RE.findall(item)
        )
    metadata_comments: set[str] = set()
    for key in ("comment_text", "comments", "docstrings"):
        value = snippet.get(key)
        if isinstance(value, str):
            metadata_comments.update(_concept_terms(value))
        elif isinstance(value, list):
            metadata_comments.update(_concept_terms(" ".join(item for item in value if isinstance(item, str))))

    suffix = Path(_norm_rel(snippet.get("path", ""))).suffix.casefold()
    if suffix in {".py", ".pyi"}:
        source_code, source_comments = _python_lexical_channels(text)
        code.update(_concept_terms(source_code))
        code_identifiers.update(_WORD_RE.findall(source_code))
        comments.update(_concept_terms(source_comments))
    elif suffix in {".c", ".h", ".cc", ".cpp", ".cxx", ".hh", ".hpp", ".hxx", ".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs"}:
        source_code, source_comments = _c_lexical_channels(text)
        code.update(_concept_terms(source_code))
        code_identifiers.update(_WORD_RE.findall(source_code))
        comments.update(_concept_terms(source_comments))
    elif suffix in {".sh", ".bash"}:
        source_code, source_comments = _hash_comment_channels(text)
        code.update(_concept_terms(source_code))
        code_identifiers.update(_WORD_RE.findall(source_code))
        comments.update(_concept_terms(source_comments))
    elif _is_ignore_pattern_file(str(snippet.get("path", ""))):
        source_code, source_comments = _hash_comment_channels(text)
        other.update(_concept_terms(source_code))
        comments.update(_concept_terms(source_comments))
    else:
        other.update(_concept_terms(text))

    # Syntax indexers may describe a larger definition than the emitted span.
    # Admit metadata identifiers and comments only after their tokens are
    # witnessed in the corresponding visible, comment/string-filtered text.
    visible_identifiers = set(code_identifiers)
    verified_metadata = metadata_identifiers & visible_identifiers
    structured_symbols = any(
        key in snippet for key in ("defined_symbols", "references", "symbols", "signature")
    )
    if structured_symbols:
        code_identifiers = verified_metadata
    visible_code_terms = code.copy()
    code.update(_concept_terms(" ".join(verified_metadata)) & visible_code_terms)
    visible_comment_terms = comments.copy()
    comments.update(metadata_comments & visible_comment_terms)

    # Explicit comment fields and parsed comments may overlap source text. A
    # syntax-derived code identifier remains code evidence if it also appears
    # in a comment (for example, a documented function name).
    comments.difference_update(code)
    if not code and not comments and not other:
        other.update(_concept_terms(text))
    return {"path": path, "code": code, "comment": comments, "other": other}, code_identifiers


def _snippet_term_channels(snippet: dict[str, Any]) -> dict[str, set[str]]:
    return _snippet_lexical_data(snippet)[0]


def _python_lexical_channels(text: str) -> tuple[str, str]:
    code_parts: list[str] = []
    comment_parts: list[str] = []
    try:
        tokens = tokenize.generate_tokens(io.StringIO(text).readline)
        for token in tokens:
            if token.type == tokenize.COMMENT:
                comment_parts.append(token.string)
            elif token.type == tokenize.STRING:
                # Docstrings and string literals are prose rather than code
                # identifiers, so they receive the same weak signal as comments.
                comment_parts.append(token.string)
            elif token.type not in {tokenize.ENCODING, tokenize.ENDMARKER, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT}:
                code_parts.append(token.string)
    except (IndentationError, tokenize.TokenError):
        pass
    return " ".join(code_parts), " ".join(comment_parts)


def _c_lexical_channels(text: str) -> tuple[str, str]:
    code_parts: list[str] = []
    comment_parts: list[str] = []
    i = 0
    code_start = 0
    while i < len(text):
        if text.startswith("//", i):
            code_parts.append(text[code_start:i])
            end = text.find("\n", i + 2)
            if end < 0:
                comment_parts.append(text[i:])
                i = len(text)
            else:
                comment_parts.append(text[i:end])
                i = end + 1
                code_start = i
            continue
        if text.startswith("/*", i):
            code_parts.append(text[code_start:i])
            end = text.find("*/", i + 2)
            if end < 0:
                comment_parts.append(text[i:])
                i = len(text)
            else:
                comment_parts.append(text[i:end + 2])
                i = end + 2
                code_start = i
            continue
        if text[i] in {'"', "'"}:
            code_parts.append(text[code_start:i])
            quote = text[i]
            i += 1
            while i < len(text):
                if text[i] == "\\":
                    i += 2
                elif text[i] == quote:
                    i += 1
                    break
                else:
                    i += 1
            code_start = i
            continue
        i += 1
    code_parts.append(text[code_start:])
    return " ".join(code_parts), " ".join(comment_parts)


def _hash_comment_channels(text: str) -> tuple[str, str]:
    code_parts: list[str] = []
    comment_parts: list[str] = []
    for line in text.splitlines():
        before, separator, after = line.partition("#")
        code_parts.append(before)
        if separator:
            comment_parts.append(after)
    return " ".join(code_parts), " ".join(comment_parts)


def _is_ignore_pattern_file(path: str) -> bool:
    name = Path(path).name.casefold()
    return name in {".gitignore", ".dockerignore", ".ignore"} or name.endswith(".ignore")


def _term_weight(term: str, frequencies: Counter[str], corpus_size: int) -> int:
    documents = min(corpus_size, max(0, frequencies.get(term, 0)))
    # Integer-only rarity weighting keeps scorer values portable and bounded.
    return 8 + (32 * max(0, corpus_size - documents) // max(1, corpus_size))


def _is_informative_term(term: str, frequencies: Counter[str], corpus_size: int) -> bool:
    normalized = term.casefold()
    if normalized in _STOPWORDS or normalized in _COMMON_SYMBOLS or len(normalized) < 3:
        return False
    threshold = max(2, corpus_size * 3 // 10)
    return frequencies.get(normalized, 0) <= threshold


def _informative_terms(terms: set[str], frequencies: Counter[str], corpus_size: int) -> set[str]:
    return {term for term in terms if _is_informative_term(term, frequencies, corpus_size)}


def _lexical_value(
    task_terms: set[str],
    diagnostic_terms: set[str],
    channels: dict[str, set[str]],
    frequencies: Counter[str],
    corpus_size: int,
    path: str,
) -> tuple[int, dict[str, set[str]]]:
    by_channel = {
        name: (task_terms | diagnostic_terms) & terms
        for name, terms in channels.items()
    }
    priorities = {"path": 55, "code": 100, "other": 62, "comment": 30}
    matched_channel: dict[str, set[str]] = {"code": set(), "comment": set()}
    value = 0
    for term in task_terms | diagnostic_terms:
        present = [name for name, terms in by_channel.items() if term in terms]
        if not present:
            continue
        best = max(present, key=lambda name: (priorities[name], name == "code", name))
        if best == "code":
            matched_channel["code"].add(term)
        elif best == "comment":
            matched_channel["comment"].add(term)
        points = _term_weight(term, frequencies, corpus_size) * priorities[best] // 100
        if term in task_terms:
            value += points
        if term in diagnostic_terms:
            value += points * 3 // 2
    value = value * _file_content_factor(path) // 100
    return value, matched_channel


def _file_content_factor(path: str) -> int:
    name = Path(path).name.casefold()
    if _is_ignore_pattern_file(path):
        return 35
    if name.startswith("."):
        return 65
    if Path(path).suffix.casefold() in _CONFIG_SUFFIXES:
        return 75
    return 100


def _split_identifier(token: str) -> list[str]:
    pieces = re.split(r"_+", token)
    result: list[str] = []
    for piece in pieces:
        if not piece:
            continue
        matches = _CAMEL_RE.findall(piece)
        result.extend(matches or [piece])
        # Preserve an exact composite spelling as a concept too. That gives
        # source identifiers one exact lexical feature in addition to parts.
        if piece != token and len(piece) >= 3:
            result.append(piece)
    if len(token) >= 3 and ("_" in token or any(c.isupper() for c in token[1:])):
        result.append(token)
    return result


def _snippet_terms(snippet: dict[str, Any]) -> set[str]:
    channels = _snippet_term_channels(snippet)
    return set().union(*channels.values())


def _matching_exact_symbols(query_names: set[str], source_names: set[str]) -> set[str]:
    names = query_names
    if not names:
        return set()
    excluded = _STOPWORDS | _COMMON_SYMBOLS | _EXACT_IDENTIFIER_STOPWORDS
    exact = {
        source_name
        for source_name in source_names
        if len(source_name) >= 3
        and source_name in names
        and source_name.casefold() not in excluded
        and not source_name.isdigit()
    }
    return exact


def _explicit_query_identifiers(text: str) -> set[str]:
    result: set[str] = set()
    excluded = _STOPWORDS | _COMMON_SYMBOLS | _EXACT_IDENTIFIER_STOPWORDS
    for match in re.finditer(r"[A-Za-z_][A-Za-z_0-9]*", text):
        raw = match.group()
        if len(raw) < 3 or raw.casefold() in excluded:
            continue
        start, end = match.start(), match.end()
        preceding = text[start - 1] if start > 0 else ""
        following = text[end] if end < len(text) else ""
        explicitly_formatted = (
            (preceding == "`" and following == "`")
            or (preceding in {"'", '"'} and following == preceding)
            or bool(_EXPLICIT_IDENTIFIER_FOLLOW_RE.match(text, end))
        )
        has_identifier_shape = (
            "_" in raw
            or any(char.isupper() for char in raw[1:])
            or any(char.isdigit() for char in raw)
            or raw.isupper()
        )
        if explicitly_formatted or has_identifier_shape:
            result.add(raw)
    return result


def _add_graph_candidate(
    candidates: dict[str, dict[str, Any]],
    snippet: dict[str, Any],
    kind: str,
    source: dict[str, Any],
    *,
    outgoing: bool,
    confidence: str,
    graph_bonus_by_id: dict[str, int],
    graph_reasons_by_id: dict[str, list[str]],
) -> None:
    ident = snippet["id"]
    if snippet.get("kind") == "file":
        return
    reasons: list[str] = []
    symbol_names = snippet.get("defined_symbols") or snippet.get("symbols") or []
    symbol = next((item for item in symbol_names if isinstance(item, str)), None)
    source_path = _norm_rel(source.get("path", ""))
    target_path = _norm_rel(snippet.get("path", ""))
    if kind == "imports":
        if outgoing:
            label = snippet.get("qualified_name") or symbol or target_path
            reasons.append(f"imports indexed implementation {label} from {source_path}")
        elif snippet.get("kind") == "include":
            label = source.get("qualified_name") or source.get("defined_symbols") or source_path
            if isinstance(label, list):
                label = next((item for item in label if isinstance(item, str)), source_path)
            reasons.append(f"local include in {target_path} provides context for {label} from {source_path}")
        else:
            label = source.get("qualified_name") or symbol or source_path
            reasons.append(f"indexed import in {source_path} resolves to {label}")
        bonus = 42
    elif kind == "test_reference":
        name = symbol or source.get("qualified_name") or "a symbol"
        if outgoing:
            reasons.append(f"test snippet in {source_path} references {name}")
        else:
            reasons.append(f"test in {target_path} references this symbol")
        bonus = 68
    else:
        name = symbol or source.get("qualified_name") or "a symbol"
        if confidence == "syntax_inferred_unique_local_name":
            if outgoing:
                reasons.append(f"syntax-inferred reference to {name} in {target_path} by unique local name")
            else:
                reasons.append(f"syntax-inferred reference from {source_path} by unique local name")
        elif outgoing:
            reasons.append(f"references {name} defined in {target_path}")
        else:
            reasons.append(f"referenced by code in {source_path}")
        bonus = 38
    if snippet.get("kind") == "include":
        bonus = 12
    existing = candidates.get(ident)
    prior_bonus = graph_bonus_by_id.get(ident, 0)
    bonus_delta = max(0, bonus - prior_bonus)
    if existing is None:
        candidates[ident] = _candidate_copy(
            snippet,
            value=bonus,
            covers=[],
            mandatory=False,
            reasons=reasons[:3],
        )
        graph_bonus_by_id[ident] = bonus
        graph_reasons_by_id[ident] = reasons[:3]
    else:
        existing["value"] = min(1000, int(existing.get("value", 0)) + bonus_delta)
        graph_bonus_by_id[ident] = max(prior_bonus, bonus)
        recorded = graph_reasons_by_id.setdefault(ident, [])
        added = [reason for reason in reasons if reason not in recorded][:max(0, 3 - len(recorded))]
        recorded.extend(added)
        existing["reasons"] = _unique_strings([*existing.get("reasons", []), *added])


def _candidate_copy(
    snippet: dict[str, Any],
    *,
    value: int,
    covers: list[str],
    mandatory: bool,
    reasons: list[str],
) -> dict[str, Any]:
    candidate = dict(snippet)
    candidate.update({
        "value": max(0, int(value)),
        "covers": sorted(set(covers)),
        "mandatory": bool(mandatory),
        "reasons": _unique_strings(reasons),
        "conflicts": [],
    })
    return candidate


def _relationship_bonus(kind: str) -> int:
    return {
        "test_reference": 70,
        "imports": 45,
        "references": 40,
    }.get(kind, 25)


def _trusted_relationship(edge: dict[str, Any]) -> bool:
    kind = str(edge.get("kind", "")).casefold()
    if kind not in _TRUSTED_RELATIONSHIP_KINDS:
        return False
    confidence = edge.get("confidence")
    if not isinstance(confidence, str) or confidence.casefold() not in _TRUSTED_RELATIONSHIP_CONFIDENCE:
        return False
    resolution = edge.get("resolution")
    if isinstance(resolution, str) and resolution.casefold() in {"unknown", "unresolved", "ambiguous"}:
        return False
    return True


def _add_overlap_conflicts(candidates: list[dict[str, Any]]) -> None:
    ordered = sorted(
        candidates,
        key=lambda item: (_norm_rel(item.get("path", "")), int(item.get("start_line", 1)), int(item.get("end_line", 1)), item["id"]),
    )
    active: list[dict[str, Any]] = []
    conflicts: dict[str, set[str]] = {item["id"]: set() for item in candidates}
    current_path = None
    for item in ordered:
        path = _norm_rel(item.get("path", ""))
        start = int(item.get("start_line", 1))
        end = int(item.get("end_line", start))
        if path != current_path:
            active = []
            current_path = path
        active = [other for other in active if int(other.get("end_line", 1)) >= start]
        for other in active:
            other_start = int(other.get("start_line", 1))
            other_end = int(other.get("end_line", other_start))
            if start <= other_end and other_start <= end:
                conflicts[item["id"]].add(other["id"])
                conflicts[other["id"]].add(item["id"])
        active.append(item)
    for item in candidates:
        item["conflicts"] = sorted(conflicts[item["id"]])


def _is_partial(snippet: dict[str, Any]) -> bool:
    return bool(snippet.get("partial"))


def _norm_rel(path: Any) -> str:
    if not isinstance(path, str):
        return ""
    value = path.replace("\\", "/")
    while value.startswith("./"):
        value = value[2:]
    normalized = os.path.normpath(value).replace("\\", "/")
    return "" if normalized in {".", ".."} or normalized.startswith("../") else normalized


def _first(values: set[str] | list[str], count: int) -> list[str]:
    return sorted(values, key=lambda item: (len(item), item))[:count]


def _diversified_order(
    ordered_ids: list[str],
    candidates: dict[str, dict[str, Any]],
    slots: int,
) -> list[str]:
    """Rank candidates in file-balanced passes to limit repeated windows."""
    if slots <= 0 or not ordered_ids:
        return []
    by_path: dict[str, list[str]] = defaultdict(list)
    for ident in ordered_ids:
        by_path[_norm_rel(candidates[ident].get("path", ""))].append(ident)
    for path_ids in by_path.values():
        path_ids.sort(key=lambda ident: (-candidates[ident]["value"], ident))

    result: list[str] = []
    rank = 0
    while len(result) < slots:
        pass_ids = [items[rank] for items in by_path.values() if rank < len(items)]
        if not pass_ids:
            break
        pass_ids.sort(key=lambda ident: (-candidates[ident]["value"], _norm_rel(candidates[ident].get("path", "")), ident))
        result.extend(pass_ids)
        rank += 1
    return result[:slots]


def _unique_strings(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value and value not in seen:
            seen.add(value)
            result.append(value)
    return result

