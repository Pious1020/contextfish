"""Source-derived focus reranking for a fixed, costed candidate pool.

The evaluator layers a small number of strict source anchors over the
structure evaluator. It reads serialized index/candidate data only; it never
imports or executes code from the indexed repository.
"""

from __future__ import annotations

import ast
from collections import Counter, defaultdict
from copy import deepcopy
import re
import textwrap
from typing import Any

from .evaluator_bm25 import _excluded_query_terms
from .evaluator_structure import (
    _body_suffix,
    _cover_concepts,
    _is_complete_body,
    _is_signature,
    _source_channels,
    evaluate as _evaluate_structure,
)


EVALUATOR_VERSION = "contextfish.evaluator.focus.v1"

_PARAMETERS = {
    "rare_definition_owner_max_frequency": 4,
    "rare_definition_min_name_length": 5,
    "definition_frequency_unit": "distinct (path, qualified_name, start_line) owners; signature/body spans grouped once",
    "name_anchor": "exact case-sensitive definition-name token in task or diagnostics after explicit BM25 negation/stale-term exclusions",
    "assignment_anchor": "standalone parseable ast.Assign in task text; match by AST structure to executable complete-body Python assignments; task paragraph is excluded when explicit negation/stale cues appear; diagnostics do not create or restore assignment anchors",
    "implementation_body": "complete non-partial function/method in a source-code path; .pyi declarations are excluded",
    "focus_value_floor": 900,
    "focus_coverage": "replace broad covers with the deduplicated task-anchor concepts; maximum four",
    "unfocused_coverage": "removed when affordable focus exists",
    "auxiliary_utility": "source-aware structure evidence only, value capped at cost // 20 (maximum 0.05 value per token); otherwise zero",
    "counterpart_signature": "drop covers and cap numeric value strictly below the focused body's value density",
    "context_budget": "optional available material-context capacity after header and mandatory reservations; unaffordable focus bodies are not promoted",
    "relationship_policy": "with focus active, retain at most 4096 existing trusted retrieval edges touching a focus body or source-direct-support candidate; preserve fields/order; add no edges; fallback keeps all input edges",
    "fallback": "preserve structure scores and relationships if no eligible body is in the pool or all eligible bodies are unaffordable",
    "pool_policy": "deep-copy; preserve candidate IDs/order/source/text/spans/hashes/costs/pins/conflicts and all unrelated retrieval metadata",
    "source_safety": "parse serialized source only; no target-repository imports or execution",
}

_IDENTIFIER_RE = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")
_PYTHON_SIGNATURE_RE = re.compile(r"^\s*(?:async\s+)?def\s+([A-Za-z_][A-Za-z_0-9]*)\s*\(")
_ASSIGNMENT_CONTEXT_EXCLUSION_RE = re.compile(
    r"\b(?:do\s+not\s+(?:rely\s+on|use|follow|depend\s+on|trust|preserve|keep|apply|copy)|"
    r"don't\s+(?:rely\s+on|use|follow|depend\s+on|trust|preserve|keep|apply|copy)|"
    r"must\s+not\s+(?:rely\s+on|use|follow|depend\s+on|trust|preserve|keep|apply|copy)|"
    r"should\s+not\s+(?:rely\s+on|use|follow|depend\s+on|trust|preserve|keep|apply|copy)|"
    r"never\s+(?:rely\s+on|use|follow|trust|preserve|keep|apply|copy)|"
    r"avoid\s+(?:using|preserving|keeping|applying|copying)|"
    r"instead\s+of|rather\s+than|not\s+using|not\s+preserving|not\s+keeping|not\s+following)\b",
    re.IGNORECASE,
)
_STALE_ASSIGNMENT_CONTEXT_RE = re.compile(
    r"\b(?:stale|outdated|obsolete|misleading|superseded|deprecated|legacy|old|historical)\b",
    re.IGNORECASE,
)
_COMMON_NAMES = frozenset({
    "args", "kwargs", "self", "cls", "main", "run", "get", "set", "load", "save",
    "update", "create", "delete", "test", "setup", "teardown", "name", "names", "value",
    "values", "data", "result", "item", "items", "path", "file", "read", "write", "request",
    "method", "response", "send", "handle", "process", "init", "open", "close", "build", "parse",
})
_SOURCE_REASON_MARKERS = (
    "source-aware exact identifier matches",
    "contains exact identifier(s)",
    "contains task expression in executable source",
    "contains task literal in executable source",
    "task evidence occurs in an implementation body span",
    "task evidence occurs in a complete implementation body",
)
_TRUSTED_RELATIONSHIP_KINDS = frozenset({"imports", "test_reference", "references"})
_TRUSTED_RELATIONSHIP_CONFIDENCE = frozenset({
    "static", "resolved_import_binding", "local_include", "syntax_inferred_unique_local_name",
})
_MAX_RELATIONSHIPS = 4096
_MAX_FOCUS_COVERS = 4


def evaluate(
    index: dict[str, Any],
    task: str,
    diagnostics: str,
    retrieved: dict[str, Any],
) -> dict[str, Any]:
    """Return a source-focused deep copy of a structure-scored retrieval.

    The optional ``retrieved["context_budget"]`` is the available material
    capacity after the rendered header and mandatory pin reservations. It is
    used only for affordability gating and is preserved in the result.
    """
    if not isinstance(index, dict):
        raise ValueError("index must be a dictionary")
    if not isinstance(task, str) or not isinstance(diagnostics, str):
        raise ValueError("task and diagnostics must be strings")
    if not isinstance(retrieved, dict) or not isinstance(retrieved.get("candidates"), list):
        raise ValueError("retrieved must contain a candidates list")

    context_budget = retrieved.get("context_budget")
    if context_budget is not None and (
        isinstance(context_budget, bool) or not isinstance(context_budget, int) or context_budget < 0
    ):
        raise ValueError("retrieved context_budget must be a non-negative integer when supplied")

    result = _evaluate_structure(index, task, diagnostics, retrieved)
    candidates = result["candidates"]
    by_id = {item["id"]: item for item in candidates if isinstance(item, dict) and isinstance(item.get("id"), str)}
    owner_names = _definition_owners(index)
    rare_names = _rare_task_definition_names(index, task, diagnostics, owner_names)
    assignments = _task_assignment_anchors(task)

    by_owner: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for candidate in candidates:
        if isinstance(candidate, dict):
            key = _owner_key(candidate)
            if key:
                by_owner[key].append(candidate)

    anchor_concepts_by_id: dict[str, set[str]] = defaultdict(set)
    anchor_reasons_by_id: dict[str, set[str]] = defaultdict(set)
    matching_owner_keys = {
        key for key, name in owner_names.items()
        if name in rare_names
    }
    for owner_key in matching_owner_keys:
        for candidate in by_owner.get(owner_key, []):
            if candidate.get("mandatory") is True or not _is_implementation_body(candidate):
                continue
            ident = candidate.get("id")
            if not isinstance(ident, str):
                continue
            name = owner_names[owner_key]
            anchor_concepts_by_id[ident].update(_cover_concepts(name))
            anchor_reasons_by_id[ident].add(f"rare exact task definition name: {name}")

    for candidate in candidates:
        if not isinstance(candidate, dict) or candidate.get("mandatory") is True:
            continue
        ident = candidate.get("id")
        if not isinstance(ident, str):
            continue
        matched_assignments = _matching_body_assignments(candidate, assignments)
        if matched_assignments:
            for assignment in matched_assignments:
                anchor_concepts_by_id[ident].update(_cover_concepts(assignment))
                anchor_reasons_by_id[ident].add(f"exact executable task assignment: {assignment}")

    potential_ids = set(anchor_concepts_by_id)
    affordable_ids = {
        ident for ident in potential_ids
        if context_budget is None
        or (_candidate_cost(by_id[ident]) > 0 and _candidate_cost(by_id[ident]) <= context_budget)
    }
    unaffordable_ids = potential_ids - affordable_ids
    if not potential_ids:
        fallback_reason = "no rare-name or exact-assignment complete body is present in the fixed pool"
    elif not affordable_ids:
        fallback_reason = "all matching complete bodies exceed retrieved context_budget"
    else:
        fallback_reason = None

    source_direct_support_ids: set[str] = set()
    if fallback_reason is None:
        for ident in affordable_ids:
            candidate = by_id[ident]
            candidate["value"] = max(_bounded_value(candidate.get("value")), _PARAMETERS["focus_value_floor"])
            candidate["covers"] = sorted(anchor_concepts_by_id[ident])[:_MAX_FOCUS_COVERS]
            reasons = candidate.get("reasons", [])
            if not isinstance(reasons, list):
                reasons = []
            reasons.extend(sorted(anchor_reasons_by_id[ident]))
            reasons.append("promoted by source-derived focus evaluator; complete body fits available context")
            candidate["reasons"] = _unique_reasons(reasons)

        for candidate in candidates:
            if not isinstance(candidate, dict) or candidate.get("mandatory") is True:
                continue
            ident = candidate.get("id")
            if not isinstance(ident, str) or ident in affordable_ids:
                continue
            reasons = candidate.get("reasons", [])
            reason_strings = [item for item in reasons if isinstance(item, str)] if isinstance(reasons, list) else []
            has_source_evidence = any(
                marker in reason.casefold()
                for reason in reason_strings
                for marker in _SOURCE_REASON_MARKERS
            )
            candidate["covers"] = []
            if has_source_evidence:
                candidate["value"] = min(_bounded_value(candidate.get("value")), _candidate_cost(candidate) // 20)
                source_direct_support_ids.add(ident)
                reason_strings.append("retained source-aware auxiliary utility at a maximum 0.05 value-per-token density")
            else:
                candidate["value"] = 0
            candidate["reasons"] = _unique_reasons(reason_strings)

        body_by_owner: dict[tuple[str, str, int], dict[str, Any]] = {}
        for ident in affordable_ids:
            candidate = by_id[ident]
            key = _owner_key(candidate)
            if key:
                old = body_by_owner.get(key)
                if old is None or _bounded_value(candidate.get("value")) > _bounded_value(old.get("value")):
                    body_by_owner[key] = candidate
        for owner_key, body in body_by_owner.items():
            body_cost = max(1, _candidate_cost(body))
            body_value = _bounded_value(body.get("value"))
            for candidate in by_owner.get(owner_key, []):
                if not _is_signature(candidate) or candidate.get("mandatory") is True:
                    continue
                candidate["covers"] = []
                signature_cost = max(1, _candidate_cost(candidate))
                density_ceiling = max(0, (body_value * signature_cost - 1) // body_cost)
                candidate["value"] = min(_bounded_value(candidate.get("value")), density_ceiling)
                reasons = candidate.get("reasons", [])
                if not isinstance(reasons, list):
                    reasons = []
                reasons.append("counterpart signature utility is capped below the focused body density")
                candidate["reasons"] = _unique_reasons(reasons)

        support_ids = affordable_ids | source_direct_support_ids
        result["relationships"] = _focused_relationships(result.get("relationships", []), set(by_id), support_ids)

    metadata = {
        "version": EVALUATOR_VERSION,
        "parameters": deepcopy(_PARAMETERS),
        "focus_active": fallback_reason is None,
        "task_rare_definition_names": dict(sorted(rare_names.items())),
        "task_assignment_anchor_count": len(assignments),
        "task_assignment_anchors": assignments,
        "matching_complete_body_count": len(potential_ids),
        "affordable_focus_body_count": len(affordable_ids),
        "unaffordable_focus_body_count": len(unaffordable_ids),
        "affordable_focus_body_ids": sorted(affordable_ids),
        "unaffordable_focus_body_ids": sorted(unaffordable_ids),
        "context_budget": context_budget,
        "fallback_reason": fallback_reason,
        "relationship_policy": {
            "input_count": len(retrieved.get("relationships", [])) if isinstance(retrieved.get("relationships", []), list) else 0,
            "retained_count": len(result.get("relationships", [])) if isinstance(result.get("relationships", []), list) else 0,
            "filter_active": fallback_reason is None,
            "maximum_edges": _MAX_RELATIONSHIPS,
            "trusted_kinds": sorted(_TRUSTED_RELATIONSHIP_KINDS),
            "trusted_confidence": sorted(_TRUSTED_RELATIONSHIP_CONFIDENCE),
        },
    }
    result["focus_evaluator"] = deepcopy(metadata)
    scorer = result.get("scorer")
    scorer = deepcopy(scorer) if isinstance(scorer, dict) else {}
    previous_version = scorer.get("version")
    scorer["version"] = EVALUATOR_VERSION
    scorer["base_scorer_version"] = previous_version
    scorer["structure_version"] = scorer.get("structure_evaluator", {}).get("version") if isinstance(scorer.get("structure_evaluator"), dict) else None
    scorer["focus_evaluator"] = deepcopy(metadata)
    result["scorer"] = scorer
    return result


def _definition_owners(index: dict[str, Any]) -> dict[tuple[str, str, int], str]:
    owners: dict[tuple[str, str, int], str] = {}
    snippets = index.get("snippets", [])
    if not isinstance(snippets, list):
        return owners
    for item in snippets:
        if not isinstance(item, dict) or not (_is_complete_body(item) or _is_signature(item)):
            continue
        key = _owner_key(item)
        name = _owner_name(item)
        if key and name:
            owners[key] = name
    return owners


def _rare_task_definition_names(
    index: dict[str, Any],
    task: str,
    diagnostics: str,
    owners: dict[tuple[str, str, int], str] | None = None,
) -> dict[str, int]:
    owners = owners if owners is not None else _definition_owners(index)
    definition_counts = Counter(owners.values())
    task_tokens = set(_IDENTIFIER_RE.findall(task))
    diagnostic_tokens = set(_IDENTIFIER_RE.findall(diagnostics))
    excluded = {term.casefold() for term in _excluded_query_terms(task)}
    diagnostic_folded = {term.casefold() for term in diagnostic_tokens}
    eligible = {
        token for token in task_tokens
        if token.casefold() not in excluded or token.casefold() in diagnostic_folded
    }
    eligible |= diagnostic_tokens
    return {
        name: definition_counts[name]
        for name in sorted(eligible & definition_counts.keys())
        if len(name) >= _PARAMETERS["rare_definition_min_name_length"]
        and name.casefold() not in _COMMON_NAMES
        and definition_counts[name] <= _PARAMETERS["rare_definition_owner_max_frequency"]
    }


def _owner_name(candidate: dict[str, Any]) -> str | None:
    qualified = candidate.get("qualified_name")
    if isinstance(qualified, str) and qualified.strip():
        tokens = _IDENTIFIER_RE.findall(qualified)
        if tokens:
            return tokens[-1]
    signature = candidate.get("signature")
    if isinstance(signature, str):
        match = _PYTHON_SIGNATURE_RE.search(signature)
        if match:
            return match.group(1)
        tokens = _IDENTIFIER_RE.findall(signature.split("(", 1)[0])
        if tokens:
            return tokens[-1]
    symbols = candidate.get("defined_symbols")
    values = [symbols] if isinstance(symbols, str) else symbols if isinstance(symbols, list) else []
    for value in values:
        if isinstance(value, str) and value.strip():
            tokens = _IDENTIFIER_RE.findall(value)
            if tokens:
                return tokens[-1]
    return None


def _owner_key(candidate: dict[str, Any]) -> tuple[str, str, int] | None:
    path = candidate.get("path")
    start_line = candidate.get("start_line")
    name = _owner_name(candidate)
    if not isinstance(path, str) or not name or isinstance(start_line, bool) or not isinstance(start_line, int):
        return None
    qualified = candidate.get("qualified_name")
    identity = qualified if isinstance(qualified, str) and qualified else name
    return path, identity, start_line


def _is_implementation_body(candidate: dict[str, Any]) -> bool:
    if not _is_complete_body(candidate):
        return False
    path = str(candidate.get("path", "")).casefold()
    if path.endswith(".pyi"):
        return False
    text = candidate.get("text")
    if not isinstance(text, str):
        return False
    body = _body_suffix(candidate, text)
    if not body.strip():
        return False
    code, non_comment, _, _ = _source_channels(body, path, partial=False)
    if not code.strip() or not non_comment.strip():
        return False
    if path.endswith(".py"):
        name = _owner_name(candidate)
        try:
            tree = ast.parse(textwrap.dedent(text))
        except (SyntaxError, ValueError, TypeError):
            # Keep parse failures conservative: reject only a body that is
            # textually made of declaration placeholders and block headers.
            statements = [line.strip() for line in code.splitlines() if line.strip()]
            placeholders = {"pass", "...", "raise NotImplementedError", "raise NotImplementedError()"}
            meaningful = [line for line in statements if line not in placeholders and not line.endswith(":")]
            return bool(meaningful)
        definition = next(
            (
                node for node in ast.walk(tree)
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name
            ),
            None,
        )
        if definition is None:
            return False
        statements = list(definition.body)
        if statements and _is_docstring_statement(statements[0]):
            statements = statements[1:]
        return any(_statement_has_implementation(statement) for statement in statements)
    return True


def _is_docstring_statement(statement: ast.stmt) -> bool:
    return (
        isinstance(statement, ast.Expr)
        and isinstance(statement.value, ast.Constant)
        and isinstance(statement.value.value, str)
    )


def _statement_has_implementation(statement: ast.stmt) -> bool:
    """Reject empty/pass/ellipsis/NotImplemented-only stub bodies."""
    if isinstance(statement, ast.Pass):
        return False
    if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant) and statement.value.value is Ellipsis:
        return False
    if isinstance(statement, ast.Raise):
        exc = statement.exc
        if isinstance(exc, ast.Call):
            exc = exc.func
        if isinstance(exc, ast.Name) and exc.id == "NotImplementedError":
            return False
    nested_body_nodes = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith)
    if isinstance(statement, nested_body_nodes):
        children = list(statement.body) + list(getattr(statement, "orelse", []))
        return any(_statement_has_implementation(child) for child in children)
    if isinstance(statement, (ast.Try, getattr(ast, "TryStar", ast.Try))):
        children = list(statement.body) + list(statement.orelse) + list(statement.finalbody)
        for handler in statement.handlers:
            children.extend(handler.body)
        return any(_statement_has_implementation(child) for child in children)
    if isinstance(statement, ast.Match):
        return any(_statement_has_implementation(child) for case in statement.cases for child in case.body)
    return True


def _task_assignment_anchors(task: str) -> list[str]:
    anchors: set[str] = set()
    lines = task.splitlines()
    for line_number, line in enumerate(lines):
        candidate = line.strip().strip("`").strip()
        if not candidate:
            continue
        try:
            parsed = ast.parse(candidate)
        except (SyntaxError, ValueError, TypeError):
            continue
        if (
            len(parsed.body) == 1
            and isinstance(parsed.body[0], ast.Assign)
            and not _assignment_context_is_excluded(lines, line_number)
        ):
            anchors.add(candidate)
    return sorted(anchors)


def _assignment_context_is_excluded(lines: list[str], line_number: int) -> bool:
    """Reject task assignments attached to an explicitly negated/stale clause."""
    paragraph_start = line_number
    while paragraph_start > 0 and lines[paragraph_start - 1].strip():
        paragraph_start -= 1
    context = "\n".join(lines[paragraph_start:line_number])
    return bool(
        _ASSIGNMENT_CONTEXT_EXCLUSION_RE.search(context)
        or _STALE_ASSIGNMENT_CONTEXT_RE.search(context)
    )


def _matching_body_assignments(candidate: dict[str, Any], assignments: list[str]) -> list[str]:
    if not _is_implementation_body(candidate):
        return []
    path = str(candidate.get("path", ""))
    if not path.casefold().endswith(".py"):
        return []
    text = candidate.get("text", "")
    if not isinstance(text, str):
        return []
    try:
        tree = ast.parse(textwrap.dedent(text))
    except (SyntaxError, ValueError, TypeError):
        return []
    owner_name = _owner_name(candidate)
    if not owner_name:
        return []
    executable_assignments = {
        ast.dump(node, include_attributes=False)
        for definition in ast.walk(tree)
        if isinstance(definition, (ast.FunctionDef, ast.AsyncFunctionDef)) and definition.name == owner_name
        for node in ast.walk(definition)
        if isinstance(node, ast.Assign)
    }
    matched: list[str] = []
    for line in assignments:
        try:
            parsed = ast.parse(line)
        except (SyntaxError, ValueError, TypeError):
            continue
        if len(parsed.body) == 1 and isinstance(parsed.body[0], ast.Assign):
            if ast.dump(parsed.body[0], include_attributes=False) in executable_assignments:
                matched.append(line)
    return matched


def _candidate_cost(candidate: dict[str, Any]) -> int:
    cost = candidate.get("cost")
    if isinstance(cost, int) and not isinstance(cost, bool) and cost > 0:
        return cost
    return 0


def _bounded_value(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        return 0
    return max(0, min(1000, value))


def _unique_reasons(values: list[Any]) -> list[str]:
    return list(dict.fromkeys(value for value in values if isinstance(value, str)))


def _focused_relationships(
    relationships: Any,
    candidate_ids: set[str],
    support_ids: set[str],
) -> list[dict[str, Any]]:
    if not isinstance(relationships, list):
        return []
    result: list[dict[str, Any]] = []
    for edge in relationships[:_MAX_RELATIONSHIPS]:
        if not isinstance(edge, dict):
            continue
        a, b = edge.get("a"), edge.get("b")
        if not isinstance(a, str) or not isinstance(b, str) or a == b:
            continue
        if a not in candidate_ids or b not in candidate_ids:
            continue
        kind = edge.get("kind")
        confidence = edge.get("confidence")
        if not isinstance(kind, str) or kind.casefold() not in _TRUSTED_RELATIONSHIP_KINDS:
            continue
        if not isinstance(confidence, str) or confidence.casefold() not in _TRUSTED_RELATIONSHIP_CONFIDENCE:
            continue
        bonus = edge.get("bonus")
        if isinstance(bonus, bool) or not isinstance(bonus, int) or not 0 <= bonus <= 500:
            continue
        if a in support_ids or b in support_ids:
            result.append(edge)
    return result
