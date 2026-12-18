"""BM25F rescoring for a fixed Contextfish retrieval pool.

This module deliberately owns only relevance scoring.  It neither retrieves
new candidates nor edits source provenance, exact rendered costs, mandatory
status, or overlap conflicts.  All tokenization and scoring uses the supplied
index and source snippets; no repository code is imported or executed.
"""

from __future__ import annotations

import ast
from collections import Counter, defaultdict
from copy import deepcopy
import io
import math
from pathlib import PurePosixPath
import re
import tokenize
from typing import Any


EVALUATOR_VERSION = "contextfish.evaluator.bm25f.v1"

# BM25F field weights and length-normalization parameters.  A signature is a
# declaration-only view of a source span; the modest multiplier keeps an exact
# name hit useful while preferring a body that also explains behavior.
_K1 = 1.2
_FIELD_CONFIG = {
    "code": {"weight": 1.0, "b": 0.72},
    "other": {"weight": 0.78, "b": 0.55},
    "comment": {"weight": 0.58, "b": 0.55},
    "docs": {"weight": 0.10, "b": 0.55},
    "path": {"weight": 0.42, "b": 0.0},
}
_KIND_MULTIPLIER = {
    "signature": 0.45,
    "include": 0.72,
    "import": 0.78,
    "file": 0.78,
    "fallback": 0.82,
}
_COMPOSITE_QUERY_WEIGHT = 0.35
_DIAGNOSTIC_QUERY_WEIGHT = 1.45
_BOTH_QUERY_WEIGHT = 1.55
_EXCLUDED_QUERY_WEIGHT = 0.20
_PARTIAL_MULTIPLIER = 0.85
_SCORE_SCALE = 5.0
_COVER_LIMIT = 4
_RELATIONSHIP_LIMIT = 4096
_REASON_LIMIT = 4
_REASON_CHARS = 220

_WORD_RE = re.compile(r"[A-Za-z_][A-Za-z_0-9]*|[0-9]+")
_CAMEL_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z]|\b)|[A-Z]?[a-z]+|[A-Z]+|[0-9]+")
_EXPLICIT_PATH_RE = re.compile(
    r"(?P<path>(?:[A-Za-z0-9_.@+~-]+[/\\])+[A-Za-z0-9_.@+~-]+"
    r"|[A-Za-z0-9_.@+~-]+\.(?:pyi?|md|rst|txt|toml|ya?ml|json|cfg|ini|cpp|cxx|cc|hpp|hxx|hh|c|h|js|ts|tsx|sh))"
    r"(?:(?::|\()(?P<line>\d+)(?::\d+)?\)?)?",
    re.IGNORECASE,
)
_TRACEBACK_LINE_RE = re.compile(
    r"File\s+[\"'](?P<path>[^\"']+)[\"']\s*,\s*line\s+(?P<line>\d+)",
    re.IGNORECASE,
)

_STOPWORDS = frozenset(
    "a about above after again all also am an and any are as at be because been before "
    "being below between both but by can cannot could did do does doing down during each "
    "few for from further get got had has have having he her here hers him his how i if "
    "in into is it its itself just me more most my no nor not of off on once only or other "
    "our out over own please same she should so some such than that the their them then "
    "there these they this those through to too under until up very was we were what when "
    "where which while who whom why will with would you your bug issue fix code test tests "
    "failure error source sources snippet snippets function functions method methods called "
    "calls implementation implementations return returns trace identify needed need explain "
    "describe show add change use using make update work file files line lines result results "
    "value data item items path read write request task project repository codebase current "
    "correct expected actual system context behavior behaves ensure support handle should"
    .split()
)
_COMMON_CODE_TERMS = frozenset(
    {"args", "kwargs", "self", "cls", "main", "run", "get", "set", "load", "save", "update",
     "create", "delete", "name", "value", "data", "result", "item", "items", "path", "file",
     "read", "write", "test", "tests", "true", "false", "none", "null", "string", "int", "bool"}
)
_CODE_SUFFIXES = frozenset(
    {".py", ".pyi", ".c", ".h", ".cc", ".cpp", ".cxx", ".hh", ".hpp", ".hxx",
     ".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs", ".sh", ".bash"}
)
_DOC_SUFFIXES = frozenset({".md", ".markdown", ".rst", ".txt"})
_PYTHON_SUFFIXES = frozenset({".py", ".pyi"})
_C_LIKE_SUFFIXES = frozenset(
    {".c", ".h", ".cc", ".cpp", ".cxx", ".hh", ".hpp", ".hxx",
     ".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs"}
)
_TRUSTED_RELATIONSHIPS = frozenset({"imports", "test_reference", "references"})
_DOCUMENT_WARNING_TERMS = frozenset({"doc", "docs", "documentation", "guide", "readme", "prose", "manual", "wiki", "comment", "comments", "docstring", "docstrings"})


def evaluate(
    index: dict[str, Any],
    task: str,
    diagnostics: str,
    retrieved: dict[str, Any],
) -> dict[str, Any]:
    """Return a BM25F-rescored deep copy of a baseline retrieval result.

    Candidate membership and provenance are treated as fixed input.  Scoring
    parameters are intentionally explicit in the returned ``scorer`` object.
    """

    if not isinstance(index, dict) or not isinstance(retrieved, dict):
        raise ValueError("index and retrieved must be dictionaries")
    if not isinstance(task, str) or not isinstance(diagnostics, str):
        raise ValueError("task and diagnostics must be strings")
    raw_candidates = retrieved.get("candidates")
    if not isinstance(raw_candidates, list) or any(not isinstance(item, dict) for item in raw_candidates):
        raise ValueError("retrieved must contain a candidates list of objects")
    candidates = deepcopy(raw_candidates)
    ids = [item.get("id") for item in candidates]
    if any(not isinstance(ident, str) or not ident for ident in ids) or len(ids) != len(set(ids)):
        raise ValueError("retrieved candidates must have unique non-empty string IDs")

    query_weights = _query_weights(task, diagnostics)
    query_terms = set(query_weights)
    documents, corpus_size = _corpus_document_terms(index, query_terms)
    if not documents:
        documents = _pool_document_terms(candidates, query_terms)
        corpus_size = len(documents)
    document_frequency = Counter()
    for present_terms in documents.values():
        document_frequency.update(present_terms)
    if corpus_size < 1:
        corpus_size = max(1, len({str(item.get("path", "")) for item in candidates}))

    optional_candidates = [item for item in candidates if item.get("mandatory") is not True]
    fields_by_id = {item["id"]: _candidate_fields(item) for item in optional_candidates}
    averages = _average_lengths(fields_by_id.values())
    anchors = _explicit_anchors(task, diagnostics)
    raw_scores: dict[str, float] = {}
    term_contributions: dict[str, dict[str, float]] = {}
    matched_fields: dict[str, set[str]] = {}
    covers_by_id: dict[str, list[str]] = {}
    matched_terms_by_id: dict[str, list[str]] = {}
    raw_scores.update({item["id"]: 0.0 for item in candidates if item.get("mandatory") is True})

    for candidate in optional_candidates:
        ident = candidate["id"]
        fields = fields_by_id[ident]
        score, contributions, fields_matched = _bm25f_score(
            fields, averages, query_weights, document_frequency, corpus_size
        )
        anchor_score, anchor_reason = _anchor_score(candidate, anchors)
        kind = "fallback" if candidate.get("fallback") else candidate.get("kind")
        score *= _KIND_MULTIPLIER.get(kind, 1.0)
        if candidate.get("partial") is True:
            score *= _PARTIAL_MULTIPLIER
        score += anchor_score
        raw_scores[ident] = score
        term_contributions[ident] = contributions
        matched_fields[ident] = fields_matched
        matched_terms = sorted(contributions, key=lambda term: (-contributions[term], term))
        matched_terms_by_id[ident] = matched_terms
        covers_by_id[ident] = _covers(fields, query_weights, document_frequency, corpus_size)

    graph_boosts, graph_reasons = _graph_boosts(
        retrieved.get("relationships", []), raw_scores, set(ids)
    )

    result = deepcopy(retrieved)
    rescored: list[dict[str, Any]] = []
    for candidate in candidates:
        ident = candidate["id"]
        # Existing pinned whole files are mandatory context.  They cannot be
        # displaced, so preserve their baseline value, coverage, and reason.
        if candidate.get("mandatory") is True:
            rescored.append(candidate)
            continue
        total = raw_scores[ident] + graph_boosts.get(ident, 0.0)
        candidate["value"] = _scaled_value(total)
        candidate["covers"] = covers_by_id[ident]
        candidate["reasons"] = _reasons(
            matched_terms_by_id[ident],
            matched_fields[ident],
            _anchor_score(candidate, anchors)[1],
            graph_reasons.get(ident),
            candidate.get("kind"),
        )
        rescored.append(candidate)

    result["candidates"] = rescored
    result["relationships"] = _bounded_relationships(retrieved.get("relationships", []), set(ids))
    baseline_version = None
    if isinstance(retrieved.get("scorer"), dict):
        baseline_version = retrieved["scorer"].get("version")
    result["scorer"] = {
        "version": EVALUATOR_VERSION,
        "model": "BM25F with field-normalized term frequency and positive Robertson-Sparck Jones IDF",
        "k1": _K1,
        "fields": deepcopy(_FIELD_CONFIG),
        "kind_multiplier": dict(_KIND_MULTIPLIER),
        "partial_multiplier": _PARTIAL_MULTIPLIER,
        "composite_identifier_query_weight": _COMPOSITE_QUERY_WEIGHT,
        "diagnostic_query_weight": _DIAGNOSTIC_QUERY_WEIGHT,
        "task_and_diagnostic_query_weight": _BOTH_QUERY_WEIGHT,
        "excluded_clause_query_weight": _EXCLUDED_QUERY_WEIGHT,
        "excluded_clause_policy": "terms in an explicit negation/comparison, stale-document clause, or 'is only a/an/the' label are downweighted unless repeated in diagnostics",
        "score_transform": {"formula": "round(1000 * score / (score + scale))", "scale": _SCORE_SCALE},
        "coverage": {"source_fields": ["code", "other"], "max_terms_per_candidate": _COVER_LIMIT,
                     "minimum_idf": 0.65, "common_term_suppression": True},
        "direct_anchor_boost": {"explicit_path": 1.5, "exact_diagnostic_line": 4.0,
                                 "near_diagnostic_line": 1.25},
        "graph_boost": {"trusted_kinds": sorted(_TRUSTED_RELATIONSHIPS),
                         "neighbor_fraction": 0.18, "maximum": 1.2},
        "document_frequency": "distinct paths across indexed whole-file snippets; candidate-pool fallback",
        "baseline_scorer": baseline_version,
    }
    return result


def _query_weights(task: str, diagnostics: str) -> dict[str, float]:
    task_components, task_composites = _query_terms(task)
    diag_components, diag_composites = _query_terms(diagnostics)
    excluded = _excluded_query_terms(task)
    result: dict[str, float] = {}
    for term in task_components | diag_components:
        result[term] = _BOTH_QUERY_WEIGHT if term in task_components and term in diag_components else (
            _DIAGNOSTIC_QUERY_WEIGHT if term in diag_components else 1.0
        )
    for term in task_composites | diag_composites:
        base = _BOTH_QUERY_WEIGHT if term in task_composites and term in diag_composites else (
            _DIAGNOSTIC_QUERY_WEIGHT if term in diag_composites else 1.0
        )
        result[term] = max(result.get(term, 0.0), base * _COMPOSITE_QUERY_WEIGHT)
    diagnostic_terms = diag_components | diag_composites
    for term in excluded - diagnostic_terms:
        if term in result:
            result[term] *= _EXCLUDED_QUERY_WEIGHT
    return result


def _excluded_query_terms(text: str) -> set[str]:
    excluded: set[str] = set()
    for clause in re.split(r"(?<=[.!?;:])\s+", text):
        if re.search(r"\b(?:is|are|was|were)\s+only\s+(?:a|an|the)\b", clause, re.IGNORECASE):
            components, composites = _query_terms(clause)
            excluded.update(components | composites)
        clause_terms, clause_composites = _query_terms(clause)
        if (
            re.search(r"\b(?:stale|outdated|obsolete|misleading|superseded)\b", clause, re.IGNORECASE)
            and (clause_terms | clause_composites) & _DOCUMENT_WARNING_TERMS
        ):
            excluded.update(clause_terms | clause_composites)
        for match in re.finditer(
            r"\b(?:instead of|rather than|not relying on|not using|not following|not depending on|"
            r"not assuming|do not rely on|do not use|do not follow|do not depend on|do not trust|"
            r"don't rely on|don't use|don't follow|don't depend on|don't trust|"
            r"must not rely on|must not use|must not follow|must not depend on|must not trust)\b"
            r"\s+([^.;!?]*)",
            clause,
            re.IGNORECASE,
        ):
            components, composites = _query_terms(match.group(1))
            excluded.update(components | composites)
    return excluded


def _query_terms(text: str) -> tuple[set[str], set[str]]:
    components: set[str] = set()
    composites: set[str] = set()
    for match in _WORD_RE.finditer(text):
        token = match.group(0)
        if token.isdigit():
            continue
        parts = _split_identifier(token)
        for part in parts:
            normalized = part.casefold()
            if len(normalized) >= 2 and normalized not in _STOPWORDS:
                components.add(normalized)
        if len(token) >= 4 and ("_" in token or any(char.isupper() for char in token[1:])):
            normalized = token.casefold()
            if normalized not in _STOPWORDS and normalized not in components:
                composites.add(normalized)
    composites.difference_update(components)
    return components, composites


def _split_identifier(token: str) -> list[str]:
    parts: list[str] = []
    for underscore_part in re.split(r"_+", token):
        if not underscore_part:
            continue
        parts.extend(_CAMEL_RE.findall(underscore_part) or [underscore_part])
    return [part for part in parts if part]


def _tokens(text: str) -> list[str]:
    result: list[str] = []
    for match in _WORD_RE.finditer(text):
        token = match.group(0)
        if token.isdigit():
            continue
        parts = _split_identifier(token)
        result.extend(part.casefold() for part in parts if len(part) >= 2 and part.casefold() not in _STOPWORDS)
        if len(token) >= 4 and ("_" in token or any(char.isupper() for char in token[1:])):
            normalized = token.casefold()
            if normalized not in _STOPWORDS:
                result.append(normalized)
    return result


def _candidate_fields(candidate: dict[str, Any]) -> dict[str, Counter[str]]:
    path = _normal_path(candidate.get("path", ""))
    text = candidate.get("text", "")
    source = text if isinstance(text, str) else ""
    suffix = PurePosixPath(path).suffix.casefold()
    fields: dict[str, Counter[str]] = {name: Counter() for name in _FIELD_CONFIG}
    fields["path"].update(_tokens(path))
    if suffix in _PYTHON_SUFFIXES:
        code, comments = _python_channels(source)
        fields["code"].update(_tokens(code))
        fields["comment"].update(_tokens(comments))
    elif suffix in _C_LIKE_SUFFIXES:
        code, comments = _c_like_channels(source)
        fields["code"].update(_tokens(code))
        fields["comment"].update(_tokens(comments))
    elif suffix in {".sh", ".bash"}:
        code, comments = _hash_channels(source)
        fields["code"].update(_tokens(code))
        fields["comment"].update(_tokens(comments))
    elif suffix in _DOC_SUFFIXES or PurePosixPath(path).name.casefold() in {"readme", "changelog", "news"}:
        fields["docs"].update(_tokens(source))
    elif suffix in _CODE_SUFFIXES:
        fields["code"].update(_tokens(source))
    else:
        fields["other"].update(_tokens(source))
    return fields


def _python_channels(text: str) -> tuple[str, str]:
    lines = text.splitlines(keepends=True)
    if not lines and text:
        lines = [text]
    docstring_lines: set[int] = set()
    try:
        tree = ast.parse(text)
        for node in ast.walk(tree):
            body = getattr(node, "body", None)
            if not isinstance(body, list) or not body:
                continue
            first = body[0]
            if isinstance(first, ast.Expr) and isinstance(getattr(first, "value", None), ast.Constant) and isinstance(first.value.value, str):
                start = getattr(first, "lineno", None)
                end = getattr(first, "end_lineno", start)
                if isinstance(start, int) and isinstance(end, int):
                    docstring_lines.update(range(start, end + 1))
    except (SyntaxError, ValueError, TypeError, MemoryError, RecursionError):
        pass

    comment_by_line: dict[int, list[tuple[int, int, str]]] = defaultdict(list)
    try:
        for item in tokenize.generate_tokens(io.StringIO(text).readline):
            if item.type == tokenize.COMMENT:
                comment_by_line[item.start[0]].append((item.start[1], item.end[1], item.string[1:]))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        pass

    code_lines: list[str] = []
    comment_lines: list[str] = []
    for line_no, line in enumerate(lines, 1):
        if line_no in docstring_lines:
            comment_lines.append(line)
            code_lines.append("\n" if line.endswith("\n") else "")
            continue
        pieces = list(line)
        for start, end, comment in comment_by_line.get(line_no, []):
            comment_lines.append(comment)
            for index in range(max(0, start), min(len(pieces), end)):
                if pieces[index] not in "\r\n":
                    pieces[index] = " "
        code_lines.append("".join(pieces))
    return "".join(code_lines), " ".join(comment_lines)


def _c_like_channels(text: str) -> tuple[str, str]:
    code: list[str] = []
    comments: list[str] = []
    index = 0
    quote: str | None = None
    escaped = False
    while index < len(text):
        char = text[index]
        next_char = text[index + 1] if index + 1 < len(text) else ""
        if quote is not None:
            code.append(char)
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
            index += 1
            continue
        if char in {"'", '"', "`"}:
            quote = char
            code.append(char)
            index += 1
            continue
        if char == "/" and next_char == "/":
            end = text.find("\n", index)
            if end < 0:
                end = len(text)
            comments.append(text[index + 2:end])
            code.append("\n" if end < len(text) else "")
            index = end + (1 if end < len(text) else 0)
            continue
        if char == "/" and next_char == "*":
            end = text.find("*/", index + 2)
            if end < 0:
                end = len(text)
                comments.append(text[index + 2:end])
                index = end
            else:
                comments.append(text[index + 2:end])
                index = end + 2
            code.append(" ")
            continue
        code.append(char)
        index += 1
    return "".join(code), " ".join(comments)


def _hash_channels(text: str) -> tuple[str, str]:
    code: list[str] = []
    comments: list[str] = []
    for line in text.splitlines(keepends=True):
        quote: str | None = None
        escaped = False
        comment_at: int | None = None
        for index, char in enumerate(line):
            if quote is not None:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == quote:
                    quote = None
                continue
            if char in {"'", '"'}:
                quote = char
            elif char == "#":
                comment_at = index
                break
        if comment_at is None:
            code.append(line)
        else:
            code.append(line[:comment_at] + ("\n" if line.endswith("\n") else ""))
            comments.append(line[comment_at + 1:].rstrip("\r\n"))
    return "".join(code), " ".join(comments)


def _normal_path(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    normalized = value.replace("\\", "/")
    while normalized.startswith("./"):
        normalized = normalized[2:]
    return normalized


def _corpus_document_terms(index: dict[str, Any], query_terms: set[str]) -> tuple[dict[str, set[str]], int]:
    snippets = index.get("snippets")
    if not isinstance(snippets, list):
        return {}, 0
    whole_files: dict[str, dict[str, Any]] = {}
    by_path: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for snippet in snippets:
        if not isinstance(snippet, dict):
            continue
        path = _normal_path(snippet.get("path", ""))
        if not path:
            continue
        by_path[path].append(snippet)
        if snippet.get("kind") == "file":
            whole_files.setdefault(path, snippet)
    documents: dict[str, set[str]] = {}
    for path, path_snippets in by_path.items():
        whole = whole_files.get(path)
        source_items = [whole] if whole is not None else path_snippets
        present = _matching_terms(path, query_terms)
        for snippet in source_items:
            source = snippet.get("text", "")
            if isinstance(source, str):
                present.update(_matching_terms(source, query_terms))
        documents[path] = present
    return documents, len(documents)


def _pool_document_terms(candidates: list[dict[str, Any]], query_terms: set[str]) -> dict[str, set[str]]:
    documents: dict[str, set[str]] = defaultdict(set)
    for candidate in candidates:
        path = _normal_path(candidate.get("path", ""))
        if not path:
            continue
        documents[path].update(_matching_terms(path, query_terms))
        source = candidate.get("text", "")
        if isinstance(source, str):
            documents[path].update(_matching_terms(source, query_terms))
    return dict(documents)


def _matching_terms(text: str, query_terms: set[str]) -> set[str]:
    present: set[str] = set()
    if not query_terms:
        return present
    for match in _WORD_RE.finditer(text):
        token = match.group(0)
        if token.isdigit():
            continue
        parts = _split_identifier(token)
        for part in parts:
            term = part.casefold()
            if len(term) >= 2 and term in query_terms:
                present.add(term)
        if len(token) >= 4 and ("_" in token or any(char.isupper() for char in token[1:])):
            term = token.casefold()
            if term in query_terms:
                present.add(term)
    return present


def _average_lengths(fields_list: Any) -> dict[str, float]:
    totals = Counter()
    counts = Counter()
    for fields in fields_list:
        for name in _FIELD_CONFIG:
            length = sum(fields[name].values())
            if length:
                totals[name] += length
                counts[name] += 1
    return {name: (totals[name] / counts[name] if counts[name] else 1.0) for name in _FIELD_CONFIG}


def _bm25f_score(
    fields: dict[str, Counter[str]],
    averages: dict[str, float],
    query_weights: dict[str, float],
    document_frequency: Counter[str],
    corpus_size: int,
) -> tuple[float, dict[str, float], set[str]]:
    length_by_field = {name: sum(counts.values()) for name, counts in fields.items()}
    contributions: dict[str, float] = {}
    matched_fields: set[str] = set()
    for term, query_weight in query_weights.items():
        frequency = 0.0
        term_fields: list[str] = []
        for field, config in _FIELD_CONFIG.items():
            count = fields[field].get(term, 0)
            if not count:
                continue
            term_fields.append(field)
            average = max(1.0, averages[field])
            length = length_by_field[field]
            normalization = 1.0 - config["b"] + config["b"] * length / average
            frequency += config["weight"] * count / max(0.05, normalization)
        if frequency <= 0:
            continue
        df = min(corpus_size, max(0, document_frequency.get(term, 0)))
        idf = math.log1p((corpus_size - df + 0.5) / (df + 0.5))
        contribution = query_weight * idf * ((_K1 + 1.0) * frequency) / (_K1 + frequency)
        contributions[term] = contribution
        matched_fields.update(term_fields)
    score = sum(contributions.values())
    return score, contributions, matched_fields


def _covers(
    fields: dict[str, Counter[str]],
    query_weights: dict[str, float],
    document_frequency: Counter[str],
    corpus_size: int,
) -> list[str]:
    visible = set(fields["code"]) | set(fields["other"])
    terms: list[tuple[float, str]] = []
    for term in visible & set(query_weights):
        if len(term) < 3 or term in _COMMON_CODE_TERMS or term in _STOPWORDS:
            continue
        df = min(corpus_size, max(0, document_frequency.get(term, 0)))
        idf = math.log1p((corpus_size - df + 0.5) / (df + 0.5))
        if idf < 0.65:
            continue
        terms.append((idf * query_weights[term], term))
    return [term for _, term in sorted(terms, key=lambda row: (-row[0], row[1]))[:_COVER_LIMIT]]


def _scaled_value(score: float) -> int:
    if score <= 0.0:
        return 0
    return max(0, min(1000, round(1000.0 * score / (score + _SCORE_SCALE))))


def _explicit_anchors(task: str, diagnostics: str) -> list[dict[str, Any]]:
    anchors: list[dict[str, Any]] = []
    for match in _TRACEBACK_LINE_RE.finditer(diagnostics):
        anchors.append({"path": _normal_path(match.group("path")), "line": int(match.group("line")), "diagnostic": True})
    for source, is_diagnostic in ((task, False), (diagnostics, True)):
        for match in _EXPLICIT_PATH_RE.finditer(source):
            raw_path = match.group("path")
            path = _normal_path(raw_path)
            line = match.group("line")
            anchors.append({"path": path, "line": int(line) if line else None, "diagnostic": is_diagnostic})
    unique: dict[tuple[str, int | None, bool], dict[str, Any]] = {}
    for anchor in anchors:
        key = (anchor["path"].casefold(), anchor["line"], anchor["diagnostic"])
        unique[key] = anchor
    return list(unique.values())


def _anchor_score(candidate: dict[str, Any], anchors: list[dict[str, Any]]) -> tuple[float, str | None]:
    path = _normal_path(candidate.get("path", "")).casefold()
    start = candidate.get("start_line")
    end = candidate.get("end_line")
    if isinstance(start, bool) or not isinstance(start, int):
        start = 0
    if isinstance(end, bool) or not isinstance(end, int):
        end = start
    best_score = 0.0
    best_reason = None
    for anchor in anchors:
        if path != anchor["path"].casefold():
            continue
        line = anchor["line"]
        if line is None:
            score = 1.5
            reason = f"task names source path {anchor['path']}"
        elif start <= line <= end:
            score = 4.0 if anchor["diagnostic"] else 2.0
            reason = f"diagnostic points to {anchor['path']}:{line}" if anchor["diagnostic"] else f"task points to {anchor['path']}:{line}"
        elif start <= line + 3 and end >= line - 3:
            score = 1.25
            reason = f"candidate is near {anchor['path']}:{line}"
        else:
            continue
        if score > best_score:
            best_score, best_reason = score, reason
    return best_score, best_reason


def _graph_boosts(
    relationships: Any,
    raw_scores: dict[str, float],
    candidate_ids: set[str],
) -> tuple[dict[str, float], dict[str, str]]:
    if not isinstance(relationships, list):
        return {}, {}
    best: dict[str, tuple[float, str]] = {}
    for edge in relationships[:_RELATIONSHIP_LIMIT]:
        if not isinstance(edge, dict):
            continue
        kind = edge.get("kind")
        if not isinstance(kind, str) or kind not in _TRUSTED_RELATIONSHIPS:
            continue
        a, b = edge.get("a"), edge.get("b")
        if not isinstance(a, str) or not isinstance(b, str) or a not in candidate_ids or b not in candidate_ids or a == b:
            continue
        for ident, neighbor in ((a, b), (b, a)):
            neighbor_score = raw_scores.get(neighbor, 0.0)
            boost = min(1.2, neighbor_score * 0.18)
            if boost <= 0:
                continue
            if boost > best.get(ident, (0.0, ""))[0]:
                best[ident] = (boost, f"linked by {kind} to a task-matching candidate")
    return ({ident: row[0] for ident, row in best.items()},
            {ident: row[1] for ident, row in best.items()})


def _bounded_relationships(relationships: Any, candidate_ids: set[str]) -> list[dict[str, Any]]:
    if not isinstance(relationships, list):
        return []
    result: list[dict[str, Any]] = []
    allowed = {"a", "b", "bonus", "kind", "confidence"}
    for edge in relationships:
        if not isinstance(edge, dict):
            continue
        a, b = edge.get("a"), edge.get("b")
        if not isinstance(a, str) or not isinstance(b, str) or a not in candidate_ids or b not in candidate_ids:
            continue
        if len(a) > 128 or len(b) > 128:
            continue
        safe = {key: deepcopy(value) for key, value in edge.items() if key in allowed}
        if "kind" in safe and (not isinstance(safe["kind"], str) or len(safe["kind"]) > 64):
            continue
        if "confidence" in safe and (not isinstance(safe["confidence"], str) or len(safe["confidence"]) > 64):
            safe.pop("confidence", None)
        bonus = safe.get("bonus")
        if bonus is not None and (isinstance(bonus, bool) or not isinstance(bonus, int)):
            safe.pop("bonus", None)
        elif isinstance(bonus, int):
            safe["bonus"] = max(0, min(1000, bonus))
        result.append(safe)
        if len(result) >= _RELATIONSHIP_LIMIT:
            break
    return result


def _reasons(
    matched_terms: list[str],
    matched_fields: set[str],
    anchor_reason: str | None,
    graph_reason: str | None,
    kind: Any,
) -> list[str]:
    reasons: list[str] = []
    if matched_terms:
        reasons.append("BM25F matches query terms: " + ", ".join(matched_terms[:5]))
    if matched_fields:
        order = [field for field in ("code", "other", "comment", "docs", "path") if field in matched_fields]
        reasons.append("matching evidence fields: " + ", ".join(order))
    if anchor_reason:
        reasons.append(anchor_reason)
    if graph_reason:
        reasons.append(graph_reason)
    if kind == "signature" and matched_terms:
        reasons.append("declaration-only match receives a lower kind multiplier")
    return [reason[:_REASON_CHARS] for reason in reasons[:_REASON_LIMIT]]

