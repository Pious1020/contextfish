"""Source-aware reranking for an already retrieved Contextfish candidate pool.

This module only reads serialized index/candidate data. It never imports or
executes source from the indexed repository.
"""

from __future__ import annotations

import copy
import ast
import re
import textwrap
from collections import defaultdict
from typing import Any


EVALUATOR_VERSION = "contextfish.evaluator.structure.v1"
_PARAMETERS = {
    "exact_identifier_bonus": 72,
    "exact_identifier_bonus_cap": 216,
    "exact_expression_bonus": 260,
    "exact_expression_bonus_cap": 520,
    "exact_literal_bonus": 190,
    "exact_literal_bonus_cap": 380,
    "body_evidence_bonus": 95,
    "complete_body_bonus": 45,
    "partial_value_factor_percent": 78,
    "partial_exact_match_factor_percent": 90,
    "signature_value_factor_with_evidenced_body_sibling_percent": 8,
    "signature_sibling_requires_task_evidence_in_body": True,
    "signature_suppression_disabled_for_contract_requests": True,
    "body_length_bonus": 0,
    "cover_policy": "normalize exact identifiers, expressions, and literals to plain query concepts; deduplicate with baseline covers",
    "literal_cover_policy": "normalize literal content into the same concepts as task text",
    "python_docstrings": "parse-only AST spans from dedented source; malformed partial snippets conservatively suppress standalone string statements",
    "comments_can_anchor_identifiers_or_literals": False,
    "pool_policy": "deep-copy; preserve candidate order, IDs, source fields, costs, pins, conflicts, and relationships",
}

_IDENTIFIER_RE = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")
_WORD_RE = re.compile(r"[A-Za-z_][A-Za-z_0-9]*|\d+")
_CAMEL_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z]|\b)|[A-Z]?[a-z]+|[A-Z]+|\d+")
_BACKTICK_RE = re.compile(r"\x60([^\x60]+)\x60")
_QUOTED_RE = re.compile(r"""(?P<q>['"])(?P<value>(?:\\.|(?!\1).)*?)(?P=q)""")
_CALL_OR_MEMBER_RE = re.compile(
    r"\b[A-Za-z_][A-Za-z_0-9]*(?:\s*(?:::|\.|->)\s*[A-Za-z_][A-Za-z_0-9]*)+"
    r"(?:\s*\([^\n)]*\))?|\b[A-Za-z_][A-Za-z_0-9]*\s*\([^\n)]*\)"
)
_STOPWORDS = {
    "a", "about", "above", "after", "again", "all", "also", "am", "an", "and", "any",
    "are", "as", "at", "be", "because", "been", "before", "being", "below", "between",
    "both", "but", "by", "can", "could", "did", "do", "does", "doing", "down", "during",
    "each", "few", "for", "from", "further", "get", "got", "had", "has", "have", "having",
    "he", "her", "here", "hers", "him", "his", "how", "i", "if", "in", "into", "is", "it",
    "its", "itself", "just", "me", "more", "most", "my", "no", "nor", "not", "of", "off",
    "on", "once", "only", "or", "other", "our", "out", "over", "own", "please", "same",
    "she", "should", "so", "some", "such", "than", "that", "the", "their", "them", "then",
    "there", "these", "they", "this", "those", "through", "to", "too", "under", "until", "up",
    "very", "was", "we", "were", "what", "when", "where", "which", "while", "who", "whom",
    "why", "will", "with", "would", "you", "your", "bug", "issue", "fix", "code", "test",
    "tests", "failure", "error", "source", "sources", "snippet", "snippets", "function",
    "functions", "method", "methods", "called", "calls", "implementation", "implementations",
    "return", "returns", "trace", "identify", "needed", "need", "explain", "describe", "show",
    "using", "use", "used", "file", "files", "line", "lines", "task", "repo",
}
_COMMON_IDENTIFIERS = {
    "args", "kwargs", "self", "cls", "main", "run", "get", "set", "load", "save", "update",
    "create", "delete", "test", "setup", "teardown", "name", "value", "data", "result",
    "item", "items", "path", "file", "read", "write", "init", "process", "handle", "return",
}
_CODE_SUFFIXES = {
    "py", "pyi", "c", "h", "cc", "cpp", "cxx", "hh", "hpp", "hxx", "js", "jsx",
    "ts", "tsx", "mjs", "cjs", "sh", "bash", "sql", "graphql", "proto", "json",
    "jsonc", "toml", "ini", "cfg", "yaml", "yml", "xml",
}
_CONTRACT_RE = re.compile(
    r"\b(?:interface|declaration|declare|prototype|signature|header|api\s+contract|type\s+contract)\b",
    re.IGNORECASE,
)


def evaluate(
    index: dict[str, Any],
    task: str,
    diagnostics: str,
    retrieved: dict[str, Any],
) -> dict[str, Any]:
    """Return a structure-aware reranking of retrieved without changing its pool.

    Candidate text, identity, spans, provenance, costs, mandatory status,
    conflicts, ordering, and the relationship list are copied unchanged.
    Only value, covers, and reasons are adjusted.
    """
    if not isinstance(index, dict) or not isinstance(retrieved, dict):
        raise ValueError("index and retrieved must be dictionaries")
    if not isinstance(task, str) or not isinstance(diagnostics, str):
        raise ValueError("task and diagnostics must be strings")
    source_candidates = retrieved.get("candidates")
    if not isinstance(source_candidates, list):
        raise ValueError("retrieved must contain a candidates list")

    result = copy.deepcopy(retrieved)
    candidates = result["candidates"]
    query = task + "\n" + diagnostics
    identifiers = _query_identifiers(query)
    expressions, literals = _query_literals(query)
    query_terms = _concept_terms(query)
    wants_contract = bool(_CONTRACT_RE.search(query))

    # Build counterpart groups only from the fixed retrieved pool. This lets a
    # complete implementation protect a relevant body from its cheaper
    # signature sibling without expanding or reordering that pool.
    bodies_by_key: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for candidate in candidates:
        if not isinstance(candidate, dict) or _is_signature(candidate):
            continue
        if _is_complete_body(candidate):
            for key in _counterpart_keys(candidate):
                bodies_by_key[key].append(candidate)

    candidate_signals: dict[str, dict[str, Any]] = {}
    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        ident = candidate.get("id")
        if isinstance(ident, str):
            candidate_signals[ident] = _signals(candidate, identifiers, expressions, literals, query_terms)

    for candidate in candidates:
        if not isinstance(candidate, dict) or candidate.get("mandatory") is True:
            continue
        ident = candidate.get("id")
        signals = candidate_signals.get(ident, {}) if isinstance(ident, str) else {}
        baseline = _bounded_integer(candidate.get("value", 0))
        value = baseline
        raw_reasons = candidate.get("reasons", [])
        reasons = list(raw_reasons) if isinstance(raw_reasons, list) else []
        raw_covers = candidate.get("covers", [])
        covers: list[str] = []
        if isinstance(raw_covers, list):
            for item in raw_covers:
                if not isinstance(item, str):
                    continue
                # Normalize only baseline covers that refer to concepts in the
                # current task. Preserve unrelated retrieval labels verbatim.
                matching_query_terms = _cover_concepts(item) & query_terms
                covers.extend(sorted(matching_query_terms) if matching_query_terms else [item])

        exact_ids = signals.get("matched_identifiers", [])
        exact_expressions = signals.get("matched_expressions", [])
        exact_literals = signals.get("matched_literals", [])
        body_ids = signals.get("body_identifiers", [])
        body_expressions = signals.get("body_expressions", [])
        body_literals = signals.get("body_literals", [])
        body_terms = signals.get("body_terms", [])
        comment_matches = signals.get("comment_matches", [])

        if exact_ids:
            bonus = min(_PARAMETERS["exact_identifier_bonus_cap"], len(exact_ids) * _PARAMETERS["exact_identifier_bonus"])
            value += bonus
            reasons.append("source-aware exact identifier matches: " + ", ".join(exact_ids[:3]))
            for name in exact_ids:
                covers.extend(_cover_concepts(name))

        if exact_expressions:
            bonus = min(_PARAMETERS["exact_expression_bonus_cap"], len(exact_expressions) * _PARAMETERS["exact_expression_bonus"])
            value += bonus
            reasons.append("contains task expression in executable source: " + ", ".join(exact_expressions[:2]))
            for expression in exact_expressions:
                covers.extend(_cover_concepts(expression))

        if exact_literals:
            bonus = min(_PARAMETERS["exact_literal_bonus_cap"], len(exact_literals) * _PARAMETERS["exact_literal_bonus"])
            value += bonus
            reasons.append("contains task literal in executable source: " + ", ".join(_display_literal(x) for x in exact_literals[:2]))
            for literal in exact_literals:
                covers.extend(_cover_concepts(literal))

        has_task_evidence_in_body = bool(body_ids or body_expressions or body_literals or body_terms)
        signals["has_task_evidence_in_body"] = has_task_evidence_in_body
        if has_task_evidence_in_body:
            if not candidate.get("partial", False) and _is_complete_body(candidate):
                value += _PARAMETERS["body_evidence_bonus"] + _PARAMETERS["complete_body_bonus"]
                reasons.append("task evidence occurs in a complete implementation body")
            else:
                value += _PARAMETERS["body_evidence_bonus"]
                reasons.append("task evidence occurs in an implementation body span")
            for name in body_ids:
                covers.extend(_cover_concepts(name))
            for expression in body_expressions:
                covers.extend(_cover_concepts(expression))
            for literal in body_literals:
                covers.extend(_cover_concepts(literal))
            covers.extend(body_terms)

        if comment_matches:
            reasons.append("task literal or expression appears in comments only; it is not counted as code evidence")

        if candidate.get("partial", False):
            factor = (
                _PARAMETERS["partial_exact_match_factor_percent"]
                if exact_ids or exact_expressions or exact_literals
                else _PARAMETERS["partial_value_factor_percent"]
            )
            value = value * factor // 100
            reasons.append("source span is partial, so completeness credit is reduced")

        if _is_signature(candidate) and not wants_contract:
            related_bodies = [
                body
                for key in _counterpart_keys(candidate)
                for body in bodies_by_key.get(key, [])
                if body.get("id") != ident
            ]
            relevant_body = any(
                candidate_signals.get(body.get("id"), {}).get("has_task_evidence_in_body", False)
                for body in related_bodies
            )
            if relevant_body:
                factor = _PARAMETERS["signature_value_factor_with_evidenced_body_sibling_percent"]
                value = value * factor // 100
                sibling_covers = {
                    cover
                    for body in related_bodies
                    for cover in body.get("covers", [])
                    if isinstance(cover, str)
                }
                covers = [cover for cover in covers if cover not in sibling_covers]
                reasons.append("signature is downweighted because a related body contains task evidence")

        candidate["value"] = max(0, min(1000, int(value)))
        candidate["covers"] = sorted(set(covers))
        candidate["reasons"] = list(dict.fromkeys(str(reason) for reason in reasons if isinstance(reason, str)))

    metadata = {"version": EVALUATOR_VERSION, "parameters": copy.deepcopy(_PARAMETERS)}
    result["structure_evaluator"] = copy.deepcopy(metadata)
    scorer = result.get("scorer")
    if not isinstance(scorer, dict):
        scorer = {}
        result["scorer"] = scorer
    baseline_version = scorer.get("version")
    if isinstance(baseline_version, str) and baseline_version != EVALUATOR_VERSION:
        scorer["retrieval_version"] = baseline_version
    scorer["version"] = EVALUATOR_VERSION
    scorer["parameters"] = copy.deepcopy(_PARAMETERS)
    scorer["structure_evaluator"] = copy.deepcopy(metadata)
    return result


def _signals(
    candidate: dict[str, Any],
    identifiers: set[str],
    expressions: list[str],
    literals: list[str],
    query_terms: set[str],
) -> dict[str, Any]:
    text = candidate.get("text", "")
    if not isinstance(text, str):
        text = ""
    path = str(candidate.get("path", ""))
    partial = bool(candidate.get("partial", False))
    code, non_comment, comment, source_literals = _source_channels(text, path, partial=partial)
    code_source = _is_code_source(path, candidate)
    code_identifiers = {token.casefold() for token in _IDENTIFIER_RE.findall(code)}
    defined = candidate.get("defined_symbols", [])
    if isinstance(defined, list):
        code_identifiers.update(item.casefold() for item in defined if isinstance(item, str))
    matched_identifiers = sorted(name for name in identifiers if code_source and name.casefold() in code_identifiers)

    matched_expressions = sorted(
        {expression for expression in expressions if code_source and _expression_matches(code, source_literals, expression, path)}
    )
    comment_compact = _compact(comment).casefold()
    comment_matches = sorted(
        {expression for expression in expressions if expression and _compact(expression).casefold() in comment_compact}
        - set(matched_expressions)
    )
    normalized_source_literals = {_literal_value(value).casefold() for value in source_literals}
    matched_literals = sorted(
        {literal for literal in literals if code_source and _literal_value(literal).casefold() in normalized_source_literals}
    )
    comment_literal_values = {_literal_value(value).casefold() for value in _string_literals(comment)}
    comment_matches.extend(
        literal
        for literal in literals
        if _literal_value(literal).casefold() in comment_literal_values
        and _literal_value(literal).casefold() not in normalized_source_literals
    )
    comment_matches = sorted(set(comment_matches))

    body_text = _body_suffix(candidate, text)
    body_code, body_non_comment, _, body_source_literals = _source_channels(body_text, path, partial=partial)
    body_code_ids = {token.casefold() for token in _IDENTIFIER_RE.findall(body_code)}
    signature_text = candidate.get("signature", "")
    signature = signature_text if isinstance(signature_text, str) else ""
    signature_code, signature_non_comment, _, _ = _source_channels(signature, path, partial=True)
    signature_code_ids = {token.casefold() for token in _IDENTIFIER_RE.findall(signature_code)}
    body_identifiers = sorted(
        name for name in identifiers
        if name.casefold() in body_code_ids and name.casefold() not in signature_code_ids
    )
    body_expressions = sorted(
        {expression for expression in expressions if _expression_matches(body_code, body_source_literals, expression, path)}
    )
    body_literal_values = {_literal_value(value).casefold() for value in body_source_literals}
    body_literals = sorted(
        {literal for literal in literals if _literal_value(literal).casefold() in body_literal_values}
    )
    body_terms = sorted(
        term for term in query_terms
        if term in _concept_terms(body_non_comment)
        and term not in _concept_terms(signature_non_comment)
        and term not in _STOPWORDS
    )
    return {
        "matched_identifiers": matched_identifiers,
        "matched_expressions": matched_expressions,
        "matched_literals": matched_literals,
        "body_identifiers": body_identifiers,
        "body_expressions": body_expressions,
        "body_literals": body_literals,
        "body_terms": body_terms,
        "has_task_evidence_in_body": bool(body_identifiers or body_expressions or body_literals or body_terms),
        "comment_matches": comment_matches,
    }


def _query_identifiers(query: str) -> set[str]:
    result: set[str] = set()
    explicit_fragments = [match.group(1) for match in _BACKTICK_RE.finditer(query)]
    explicit_fragments.extend(_quoted_fragments(query))
    for fragment in explicit_fragments:
        result.update(token for token in _IDENTIFIER_RE.findall(fragment) if len(token) > 1)

    for match in _CALL_OR_MEMBER_RE.finditer(query):
        result.update(token for token in _IDENTIFIER_RE.findall(match.group(0)) if len(token) > 1)

    for token in _IDENTIFIER_RE.findall(query):
        if len(token) < 3:
            continue
        parts = _CAMEL_RE.findall(token) or [token]
        code_shaped = "_" in token or any(char.isupper() for char in token[1:])
        if code_shaped:
            result.add(token)
            result.update(part for part in parts if len(part) > 2)

    return {
        token for token in result
        if token.casefold() not in _STOPWORDS and token.casefold() not in _COMMON_IDENTIFIERS
    }


def _query_literals(query: str) -> tuple[list[str], list[str]]:
    expressions: set[str] = set()
    literal_values: set[str] = set()
    fragments = [match.group(1).strip() for match in _BACKTICK_RE.finditer(query) if match.group(1).strip()]
    for fragment in fragments:
        if re.search(r"[(){}\[\].:=<>+*/%]|::|->", fragment):
            expressions.add(fragment)
        for value in _string_literals(fragment):
            literal_values.add(_literal_value(value))
        if not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", fragment):
            # Inline tokens such as a wire payload or a multiword case label
            # are often task literals even when they contain no quotes.
            if not re.search(r"[(){}\[\].:=<>+*/%]|::|->", fragment):
                literal_values.add(fragment)

    for value in _quoted_fragments(query):
        unquoted = _literal_value(value).strip()
        if not unquoted:
            literal_values.add("")
        elif not re.search(r"\s", unquoted) or re.search(r"[(){}\[\].:=<>+*/%]|::|->", unquoted):
            if re.search(r"[(){}\[\].:=<>+*/%]|::|->", unquoted):
                expressions.add(unquoted)
            else:
                literal_values.add(unquoted)

    for match in _CALL_OR_MEMBER_RE.finditer(query):
        expression = match.group(0).strip()
        if "(" in expression or any(op in expression for op in ("::", "->", ".")):
            expressions.add(expression)

    return sorted(expressions), sorted(literal_values)


def _quoted_fragments(text: str) -> list[str]:
    return [match.group(0) for match in _QUOTED_RE.finditer(text)]


def _source_channels(
    text: str,
    path: str,
    *,
    partial: bool = False,
) -> tuple[str, str, str, list[str]]:
    """Split source into executable code, non-comment source, and comments."""
    code = list(text)
    non_comment = list(text)
    comment = ["\n" if char == "\n" else " " for char in text]
    literals: list[str] = []
    suffix = path.rsplit(".", 1)[-1].casefold() if "." in path else ""
    name = path.rsplit("/", 1)[-1]
    hash_comments = suffix in {"py", "pyi", "sh", "bash", "yaml", "yml", "toml", "ini", "cfg"} or name in {"Makefile", "Dockerfile"}
    sql_comments = suffix in {"sql", "graphql"}
    python_source = suffix in {"py", "pyi"}
    docstring_ranges = _python_docstring_ranges(text) if python_source and not partial else []
    # A partial Python snippet can fail parsing because its enclosing function
    # was cut away. Conservatively suppress standalone string statements as
    # ambiguous documentation instead of counting them as literal evidence.
    ambiguous_partial_ranges = (
        _standalone_python_string_ranges(text)
        if python_source and partial
        else []
    )
    suppressed_ranges = sorted(docstring_ranges + ambiguous_partial_ranges)
    range_index = 0
    i = 0
    while i < len(text):
        while range_index < len(suppressed_ranges) and suppressed_ranges[range_index][1] <= i:
            range_index += 1
        if range_index < len(suppressed_ranges):
            start, end = suppressed_ranges[range_index]
            if start <= i < end:
                for j in range(start, end):
                    code[j] = "\n" if text[j] == "\n" else " "
                    non_comment[j] = "\n" if text[j] == "\n" else " "
                    comment[j] = text[j]
                i = end
                continue
        if text.startswith("//", i):
            i = _mask_line(text, code, non_comment, comment, i)
            continue
        if text.startswith("/*", i):
            i = _mask_block(text, code, non_comment, comment, i)
            continue
        if sql_comments and text.startswith("--", i):
            i = _mask_line(text, code, non_comment, comment, i)
            continue
        if hash_comments and text[i] == "#":
            i = _mask_line(text, code, non_comment, comment, i)
            continue
        if text[i] in {"'", '"', chr(96)}:
            quote = text[i]
            width = 3 if text.startswith(quote * 3, i) and quote != chr(96) else 1
            end = _string_end(text, i, quote, width)
            line_start = text.rfind("\n", 0, i) + 1
            # AST-recognized docstrings were masked above. Keep the old
            # standalone-triple-string fallback for invalid complete snippets;
            # partial Python source uses the broader conservative spans above.
            is_standalone_python_docstring = (
                width == 3
                and python_source
                and not partial
                and not text[line_start:i].strip()
            )
            for j in range(i, end):
                if is_standalone_python_docstring:
                    code[j] = "\n" if text[j] == "\n" else " "
                    non_comment[j] = "\n" if text[j] == "\n" else " "
                    comment[j] = text[j]
                else:
                    if text[j] != "\n":
                        code[j] = " "
                        comment[j] = " "
            if not is_standalone_python_docstring:
                literals.append(text[i:end])
            i = end
            continue
        i += 1
    return "".join(code), "".join(non_comment), "".join(comment), literals


def _python_docstring_ranges(text: str) -> list[tuple[int, int]]:
    """Return original-text offsets for AST-recognized Python docstrings.

    Parsing serialized candidate text is read-only: no target code is imported
    or executed. Mapping line/byte columns back through dedent allows a method
    chunk with repository indentation to be parsed without losing source spans.
    """
    dedented = textwrap.dedent(text)
    try:
        tree = ast.parse(dedented)
    except (SyntaxError, ValueError, TypeError):
        return []

    original_lines = text.splitlines(keepends=True)
    dedented_lines = dedented.splitlines(keepends=True)
    if len(original_lines) != len(dedented_lines):
        return []
    line_starts: list[int] = []
    total = 0
    for line in original_lines:
        line_starts.append(total)
        total += len(line)

    def original_column(line_number: int, byte_column: int) -> int | None:
        if line_number < 1 or line_number > len(original_lines):
            return None
        original_line = original_lines[line_number - 1]
        dedented_line = dedented_lines[line_number - 1]
        original_content = original_line.rstrip("\r\n")
        dedented_content = dedented_line.rstrip("\r\n")
        relative_column = len(dedented_content.encode("utf-8")[:byte_column].decode("utf-8", "ignore"))
        removed_prefix = original_content.find(dedented_content)
        if removed_prefix < 0:
            return None
        return line_starts[line_number - 1] + removed_prefix + relative_column

    ranges: set[tuple[int, int]] = set()
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if not node.body:
            continue
        first = node.body[0]
        if not (
            isinstance(first, ast.Expr)
            and isinstance(first.value, ast.Constant)
            and isinstance(first.value.value, str)
        ):
            continue
        start_line = getattr(first, "lineno", None)
        start_col = getattr(first, "col_offset", None)
        end_line = getattr(first, "end_lineno", None)
        end_col = getattr(first, "end_col_offset", None)
        if not all(isinstance(value, int) for value in (start_line, start_col, end_line, end_col)):
            continue
        start = original_column(start_line, start_col)
        end = original_column(end_line, end_col)
        if start is not None and end is not None and start < end <= len(text):
            ranges.add((start, end))
    return sorted(ranges)


def _standalone_python_string_ranges(text: str) -> list[tuple[int, int]]:
    """Find standalone string statements for a conservative partial fallback."""
    ranges: list[tuple[int, int]] = []
    offset = 0
    for line in text.splitlines(keepends=True):
        content = line.rstrip("\r\n")
        match = re.match(r"[ \t]*(?:[rRuUbBfF]{0,3})(?P<quote>'''|\"\"\"|'|\")", content)
        if match:
            quote = match.group("quote")[0]
            width = len(match.group("quote"))
            quote_start = offset + match.start("quote")
            end = _string_end(text, quote_start, quote, width)
            line_end = text.find("\n", end)
            if line_end < 0:
                line_end = len(text)
            if not text[end:line_end].strip(" \t\r"):
                start = offset + len(content) - len(content.lstrip(" \t"))
                if start < end:
                    ranges.append((start, end))
        offset += len(line)
    return ranges


def _mask_line(text: str, code: list[str], non_comment: list[str], comment: list[str], start: int) -> int:
    end = text.find("\n", start)
    if end < 0:
        end = len(text)
    for j in range(start, end):
        code[j] = " "
        non_comment[j] = " "
        comment[j] = text[j]
    return end


def _mask_block(text: str, code: list[str], non_comment: list[str], comment: list[str], start: int) -> int:
    close = text.find("*/", start + 2)
    end = len(text) if close < 0 else close + 2
    for j in range(start, end):
        code[j] = "\n" if text[j] == "\n" else " "
        non_comment[j] = "\n" if text[j] == "\n" else " "
        comment[j] = text[j]
    return end


def _string_end(text: str, start: int, quote: str, width: int) -> int:
    i = start + width
    while i < len(text):
        if text[i] == "\\":
            i += 2
            continue
        if text.startswith(quote * width, i):
            return i + width
        i += 1
    return len(text)


def _string_literals(text: str) -> list[str]:
    result: list[str] = []
    i = 0
    while i < len(text):
        if text[i] in {"'", '"', chr(96)}:
            quote = text[i]
            width = 3 if text.startswith(quote * 3, i) and quote != chr(96) else 1
            end = _string_end(text, i, quote, width)
            result.append(text[i:end])
            i = end
        else:
            i += 1
    return result


def _expression_matches(code: str, source_literals: list[str], expression: str, path: str) -> bool:
    compact_expression = _compact(expression)
    if not compact_expression:
        return False
    if not any(char in expression for char in ("'", '"', chr(96))):
        return compact_expression.casefold() in _compact(code).casefold()

    # A query expression containing a literal is counted only when its
    # non-string syntax is executable and its literal value exists as a source
    # string. This avoids crediting a quoted code example in a docstring.
    expression_code, _, _, expression_literals = _source_channels(expression, path, partial=True)
    compact_code = _compact(expression_code)
    if compact_code and compact_code.casefold() not in _compact(code).casefold():
        return False
    source_values = {_literal_value(value).casefold() for value in source_literals}
    return all(_literal_value(value).casefold() in source_values for value in expression_literals)


def _body_suffix(candidate: dict[str, Any], text: str) -> str:
    if _is_signature(candidate):
        return ""
    signature = candidate.get("signature")
    if isinstance(signature, str) and signature:
        offset = text.find(signature)
        if offset >= 0:
            return text[offset + len(signature):]
    if candidate.get("window_of") or candidate.get("definition_window"):
        return text
    return ""


def _counterpart_keys(candidate: dict[str, Any]) -> set[tuple[str, str]]:
    path = candidate.get("path")
    if not isinstance(path, str):
        return set()
    names: set[str] = set()
    qualified_name = candidate.get("qualified_name")
    if isinstance(qualified_name, str) and qualified_name:
        names.add(qualified_name.casefold())
    else:
        value = candidate.get("defined_symbols")
        if isinstance(value, str) and value:
            names.add(value.casefold())
        elif isinstance(value, list):
            names.update(item.casefold() for item in value if isinstance(item, str) and item)
    signature = candidate.get("signature")
    if not names and isinstance(signature, str):
        prefix = _IDENTIFIER_RE.findall(signature.split("(", 1)[0])
        if prefix:
            names.add(prefix[-1].casefold())
    return {(path, name) for name in names}


def _is_signature(candidate: dict[str, Any]) -> bool:
    return str(candidate.get("kind", "")).casefold() in {"signature", "prototype", "declaration"}


def _is_code_source(path: str, candidate: dict[str, Any]) -> bool:
    suffix = path.rsplit(".", 1)[-1].casefold() if "." in path else ""
    name = path.rsplit("/", 1)[-1]
    return suffix in _CODE_SUFFIXES or name in {"Makefile", "Dockerfile", "CMakeLists.txt"}


def _is_complete_body(candidate: dict[str, Any]) -> bool:
    kind = str(candidate.get("kind", "")).casefold()
    definition_kind = str(candidate.get("definition_kind", "")).casefold()
    has_body_shape = kind in {"function", "method"} and not _is_signature(candidate)
    has_body_shape = has_body_shape or (
        definition_kind in {"function", "method"} and kind not in {"signature", "prototype", "declaration"}
    )
    if not has_body_shape or candidate.get("partial", False):
        return False
    text = candidate.get("text")
    signature = candidate.get("signature")
    if not isinstance(text, str) or not isinstance(signature, str) or not signature:
        return False
    offset = text.find(signature)
    return offset >= 0 and bool(text[offset + len(signature):].strip())


def _concept_terms(text: str) -> set[str]:
    result: set[str] = set()
    for token in _WORD_RE.findall(text):
        for part in _CAMEL_RE.findall(token) or [token]:
            normalized = part.casefold()
            if len(normalized) >= 3 and normalized not in _STOPWORDS:
                result.add(normalized)
    return result


def _cover_concepts(text: str) -> set[str]:
    """Normalize evidence and task-matching baseline covers to shared terms."""
    return _concept_terms(text)


def _compact(text: str) -> str:
    return re.sub(r"\s+", "", text)


def _literal_value(value: str) -> str:
    text = value.strip()
    if len(text) >= 2 and text[0] in {"'", '"', chr(96)} and text[-1] == text[0]:
        text = text[1:-1]
    return text.replace("\\'", "'").replace('\\"', '"').replace("\\\\", "\\")


def _display_literal(value: str) -> str:
    return repr(_literal_value(value))


def _cover_text(value: str) -> str:
    compact = re.sub(r"\s+", " ", value.strip())
    return compact[:96]


def _bounded_integer(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        return 0
    return max(0, min(1000, value))
