"""Fixed-pool span sizing and conditional-coverage evaluator prototype.

This module consumes Contextfish's serialized index and one already retrieved,
costed candidate pool. It never imports or executes repository code. Candidate
identity, order, source, cost, pins, conflicts, and unrelated retrieval metadata
are copied unchanged. Only candidate ``value``, ``covers``, ``reasons`` and the
bounded source-derived ``relationships`` list may change.

Use through the experimental wrapper in this directory; this is deliberately
not registered as a public Contextfish evaluator.
"""

from __future__ import annotations

from copy import deepcopy
import re
from typing import Any

from contextfish.evaluator_focus import (
    _definition_owners,
    _matching_body_assignments,
    _owner_key as _focus_owner_key,
    _rare_task_definition_names,
    _task_assignment_anchors,
)
from contextfish.evaluator_structure import (
    _concept_terms,
    _query_identifiers,
    _query_literals,
    _signals,
    evaluate as _structure_evaluate,
)


EVALUATOR_VERSION = "contextfish.evaluator.spans.v3-prototype.1"
_MAX_RELATIONSHIPS = 4096
_MAX_EDGE_DEGREE = 4
_TRUSTED_KINDS = {"imports", "test_reference", "references"}
_TRUSTED_CONFIDENCE = {
    "static",
    "resolved_import_binding",
    "local_include",
    "syntax_inferred_unique_local_name",
}
_BODY_KINDS = {"function", "method"}
_SIGNATURE_KINDS = {"signature", "prototype", "declaration"}
_BODY_EVIDENCE_MARKERS = (
    "task evidence occurs in an implementation body span",
    "task evidence occurs in a complete implementation body",
)
_DIRECT_SOURCE_MARKERS = (
    "contains task expression in executable source",
    "contains task literal in executable source",
    "source-aware exact identifier matches",
    "contains exact identifier(s)",
)
_CONTRACT_RE = re.compile(
    r"\b(?:api\s+)?(?:contract|declaration|declared|declarations|prototype|prototypes|"
    r"signature|signatures|header|headers|interface|interfaces|type\s+definition)\b",
    re.IGNORECASE,
)
_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")


def evaluate(
    index: dict[str, Any],
    task: str,
    diagnostics: str,
    retrieved: dict[str, Any],
) -> dict[str, Any]:
    """Return a copied retrieval object with budget-aware span utility.

    The structure scorer supplies language-aware executable-source signals.
    This layer then sizes utility across sibling bodies, partial windows, and
    signatures. Complete, directly evidenced bodies receive high utility when
    they fit the post-pin context budget. If they do not fit, a smaller
    evidenced partial window can carry the anchor. A signature that repeats a
    body anchor loses duplicate coverage and is capped below that body's
    value-per-token density. Trusted graph links are retained and a small
    number of missing, source-verified links are added only around directly
    task-relevant endpoints.
    """

    if not isinstance(index, dict):
        raise ValueError("index must be a dictionary")
    if not isinstance(task, str) or not isinstance(diagnostics, str):
        raise ValueError("task and diagnostics must be strings")
    if not isinstance(retrieved, dict) or not isinstance(retrieved.get("candidates"), list):
        raise ValueError("retrieved must contain a candidates list")
    budget = retrieved.get("context_budget")
    if budget is not None and (isinstance(budget, bool) or not isinstance(budget, int) or budget < 0):
        raise ValueError("context_budget must be a non-negative integer when supplied")

    # Reuse the repository's language-aware source-channel and query-evidence
    # checks, but copy back only the fields this prototype is allowed to edit.
    structured = _structure_evaluate(index, task, diagnostics, deepcopy(retrieved))
    result = deepcopy(retrieved)
    original_by_id = {candidate["id"]: candidate for candidate in retrieved["candidates"]}
    structured_by_id = {candidate["id"]: candidate for candidate in structured["candidates"]}
    if set(original_by_id) != set(structured_by_id):
        raise ValueError("structure scorer changed candidate membership")
    candidates = result["candidates"]
    by_id: dict[str, dict[str, Any]] = {}
    for candidate in candidates:
        ident = candidate.get("id")
        if not isinstance(ident, str) or ident in by_id:
            raise ValueError("candidate IDs must be unique strings")
        by_id[ident] = candidate
        if candidate.get("mandatory") is True:
            continue
        source = structured_by_id[ident]
        candidate["value"] = _bounded_int(source.get("value"))
        candidate["covers"] = _strings(source.get("covers", []))[:64]
        candidate["reasons"] = _strings(source.get("reasons", []))

    # Unparsed windows retain lexical utility, but their boundary and channel
    # signals are less reliable. Keep them available as a fallback while
    # preventing a broad or malformed window from winning on raw overlap.
    for candidate in candidates:
        if candidate.get("mandatory") is True:
            continue
        if candidate.get("fallback") is True or str(candidate.get("kind", "")).casefold() == "fallback":
            candidate["value"] = min(_bounded_int(candidate.get("value")), 650)
            candidate["covers"] = _strings(candidate.get("covers", []))[:2]
            candidate["reasons"] = _append_reason(
                candidate.get("reasons"),
                "bounded fallback span receives reduced confidence until syntax identifies its owner",
            )
        elif _implementation_body(candidate) and not _has_body_evidence(candidate):
            reasons = _strings(candidate.get("reasons", []))
            comment_only = any(
                "comments or docstrings" in reason.casefold()
                or "comments only" in reason.casefold()
                for reason in reasons
            )
            if comment_only:
                candidate["value"] = min(_bounded_int(candidate.get("value")), _cost(candidate) // 20)
                candidate["covers"] = []
                candidate["reasons"] = _append_reason(
                    reasons,
                    "comment-only implementation match is conditional on executable source evidence",
                )

    query = task + "\n" + diagnostics
    contract_request = bool(_CONTRACT_RE.search(query))
    body_evidence = {
        ident for ident, candidate in by_id.items()
        if candidate.get("mandatory") is not True and _has_body_evidence(candidate)
    }
    direct_body_evidence = _direct_body_evidence(index, task, diagnostics, candidates)
    body_groups = _body_groups(candidates)
    focused_ids: set[str] = set()
    # Pick the most complete affordable body for each source owner. When only
    # partial windows fit, prefer the narrowest directly evidenced window.
    for key, members in body_groups.items():
        evidenced = [item for item in members if item["id"] in direct_body_evidence]
        if not evidenced:
            continue
        complete_affordable = [
            item for item in evidenced
            if _complete_body(item) and _affordable(item, budget)
        ]
        partial_affordable = [
            item for item in evidenced
            if _implementation_body(item) and _affordable(item, budget)
        ]
        if complete_affordable:
            anchor = min(complete_affordable, key=lambda item: (_cost(item), item["id"]))
        elif partial_affordable:
            anchor = min(partial_affordable, key=lambda item: (_cost(item), -len(item.get("covers", [])), item["id"]))
        else:
            # An unaffordable source span cannot earn budget-specific focus.
            continue
        focused_ids.add(anchor["id"])
        floor = 900 if _complete_body(anchor) else 760
        anchor["value"] = max(_bounded_int(anchor.get("value")), floor)
        anchor["reasons"] = _append_reason(
            anchor.get("reasons"),
            "span utility focused on the smallest affordable task-evidenced implementation body",
        )

        # Suppress narrower siblings when an affordable complete body carries
        # the same source anchor. Otherwise keep useful partial windows as the
        # budget fallback and only suppress duplicate coverage in this owner.
        siblings = [item for item in members if item["id"] != anchor["id"]]
        for sibling in siblings:
            if not _implementation_body(sibling) or sibling.get("mandatory") is True:
                continue
            duplicate_covers = set(anchor.get("covers", []))
            sibling_covers = _strings(sibling.get("covers", []))
            sibling["covers"] = [cover for cover in sibling_covers if cover not in duplicate_covers]
            if _complete_body(anchor) or sibling.get("partial") is not True:
                sibling["value"] = min(_bounded_int(sibling.get("value")), _cost(sibling) // 20)
                sibling["reasons"] = _append_reason(
                    sibling.get("reasons"),
                    "same-owner span utility is conditional on the selected focused body",
                )

    # A signature is useful for an explicit API-contract question. For a
    # behavioral task, a directly evidenced body owns the anchor; its compact
    # signature cannot win merely by having fewer tokens.
    focused_bodies = [by_id[ident] for ident in focused_ids]
    for candidate in candidates:
        if candidate.get("mandatory") is True or not _is_signature_side_evidence(candidate):
            continue
        if contract_request:
            continue
        siblings = [
            body for body in _matching_body_siblings(candidate, body_groups)
            if body["id"] in focused_ids
        ]
        # Declaration-only decoys often live in a different file or carry a
        # different symbol from the runtime implementation. A shared, direct
        # task anchor is enough to make that signature's coverage conditional.
        if not siblings:
            sig_covers = set(_strings(candidate.get("covers", [])))
            sig_anchors = _direct_anchor_reasons(candidate)
            siblings = [
                body for body in focused_bodies
                if (
                    sig_covers & set(_strings(body.get("covers", [])))
                    or sig_anchors & _direct_anchor_reasons(body)
                )
            ]
        if not siblings:
            continue
        body = min(siblings, key=lambda item: (_cost(item), item["id"]))
        body_covers = set(_strings(body.get("covers", [])))
        candidate["covers"] = [
            cover for cover in _strings(candidate.get("covers", []))
            if cover not in body_covers
        ]
        body_utility = _bounded_int(body.get("value")) + 100 * len(body_covers)
        remaining_cover_utility = 100 * len(candidate["covers"])
        if not candidate["covers"]:
            ceiling = 0
        else:
            ceiling = max(
                0,
                ((body_utility * _cost(candidate) * 20 // (100 * max(1, _cost(body))))
                 - remaining_cover_utility),
            )
        candidate["value"] = min(_bounded_int(candidate.get("value")), ceiling)
        candidate["reasons"] = _append_reason(
            candidate.get("reasons"),
            "counterpart signature loses duplicate coverage and is capped below body utility density",
        )

    # The indexer resolves links from syntax/import metadata. We add only
    # source-verified links touching an evidenced endpoint and another
    # implementation/test/import span in the fixed pool. These edges create
    # bundle utility; they do not claim the link proves runtime causality.
    relationships = result.get("relationships", [])
    if not isinstance(relationships, list):
        relationships = []
    used = {_relationship_key(edge) for edge in relationships if isinstance(edge, dict)}
    degree: dict[str, int] = {}
    for edge in relationships:
        if isinstance(edge, dict):
            for endpoint in (edge.get("a"), edge.get("b")):
                if isinstance(endpoint, str):
                    degree[endpoint] = degree.get(endpoint, 0) + 1

    query_names = {token.casefold() for token in _TOKEN_RE.findall(query)}
    raw_edges = index.get("relationships", [])
    if not isinstance(raw_edges, list):
        raw_edges = []
    source_edges = [edge for edge in raw_edges if isinstance(edge, dict)]
    source_edges.extend(_inferred_local_reference_edges(candidates))
    if source_edges:
        source_edges = sorted(
            source_edges,
            key=lambda edge: (
                _edge_confidence(edge), str(edge.get("kind", "")),
                str(edge.get("a", "")), str(edge.get("b", "")),
            ),
            reverse=True,
        )
        for edge in source_edges:
            if len(relationships) >= _MAX_RELATIONSHIPS:
                break
            kind = edge.get("kind")
            confidence = edge.get("confidence")
            left, right = edge.get("a"), edge.get("b")
            if kind not in _TRUSTED_KINDS or confidence not in _TRUSTED_CONFIDENCE:
                continue
            if not isinstance(left, str) or not isinstance(right, str) or left == right:
                continue
            if left not in by_id or right not in by_id:
                continue
            pair_key = _key(left, right, kind)
            if pair_key in used:
                continue
            a, b = by_id[left], by_id[right]
            if a.get("mandatory") is True or b.get("mandatory") is True:
                continue
            if not _valid_relationship_shape(kind, a, b):
                continue
            if degree.get(left, 0) >= _MAX_EDGE_DEGREE or degree.get(right, 0) >= _MAX_EDGE_DEGREE:
                continue
            if not (_edge_touches_direct_evidence(left, right, body_evidence, a, b, query_names)):
                continue
            bonus = _edge_bonus(kind, confidence)
            if bonus <= 0:
                continue
            relationships.append({
                "a": left,
                "b": right,
                "kind": kind,
                "bonus": bonus,
                "confidence": confidence,
                "reason": "trusted indexed source relationship around direct task or diagnostic evidence",
            })
            used.add(pair_key)
            degree[left] = degree.get(left, 0) + 1
            degree[right] = degree.get(right, 0) + 1

    result["relationships"] = relationships
    return result


def _direct_body_evidence(
    index: dict[str, Any],
    task: str,
    diagnostics: str,
    candidates: list[dict[str, Any]],
) -> set[str]:
    """Return implementation spans with exact source anchors, not loose terms."""
    query = task + "\n" + diagnostics
    identifiers = _query_identifiers(query)
    expressions, literals = _query_literals(query)
    terms = _concept_terms(query)
    direct: set[str] = set()
    for candidate in candidates:
        if candidate.get("mandatory") is True or not _implementation_body(candidate):
            continue
        signals = _signals(candidate, identifiers, expressions, literals, terms)
        if signals["body_identifiers"] or signals["body_expressions"] or signals["body_literals"]:
            direct.add(candidate["id"])

    # Strict task-name and assignment anchors are also used by the existing
    # focus scorer. Reuse its source-only predicates without running a second
    # full scoring pass.
    owners = _definition_owners(index)
    rare_names = _rare_task_definition_names(index, task, diagnostics, owners)
    rare_owner_keys = {key for key, name in owners.items() if name in rare_names}
    assignments = _task_assignment_anchors(task)
    for candidate in candidates:
        if candidate.get("mandatory") is True or not _implementation_body(candidate):
            continue
        owner_key = _focus_owner_key(candidate)
        if owner_key in rare_owner_keys or _matching_body_assignments(candidate, assignments):
            direct.add(candidate["id"])
    return direct


def _body_groups(candidates: list[dict[str, Any]]) -> dict[tuple[str, str], list[dict[str, Any]]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for candidate in candidates:
        if candidate.get("mandatory") is True or not _implementation_body(candidate):
            continue
        key = _owner_key(candidate)
        if key is not None:
            groups.setdefault(key, []).append(candidate)
    return groups


def _owner_key(candidate: dict[str, Any]) -> tuple[str, str] | None:
    path = candidate.get("path")
    if not isinstance(path, str):
        return None
    window_owner = candidate.get("window_of")
    qualified = candidate.get("qualified_name")
    if isinstance(window_owner, str) and window_owner:
        owner = window_owner
    elif isinstance(qualified, str) and qualified:
        owner = qualified
    else:
        names = candidate.get("defined_symbols", [])
        if isinstance(names, str):
            owner = names
        elif isinstance(names, list) and names:
            owner = str(names[0])
        else:
            return None
    return path, owner.casefold()


def _matching_body_siblings(
    signature: dict[str, Any],
    groups: dict[tuple[str, str], list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    key = _owner_key(signature)
    return groups.get(key, []) if key is not None else []


def _implementation_body(candidate: dict[str, Any]) -> bool:
    kind = str(candidate.get("kind", "")).casefold()
    definition_kind = str(candidate.get("definition_kind", "")).casefold()
    return (
        (kind in _BODY_KINDS or definition_kind in _BODY_KINDS)
        and kind not in _SIGNATURE_KINDS
        and candidate.get("fallback") is not True
        and candidate.get("kind") != "file"
        and not str(candidate.get("path", "")).casefold().endswith(".pyi")
        and isinstance(candidate.get("text"), str)
    )


def _complete_body(candidate: dict[str, Any]) -> bool:
    if not _implementation_body(candidate) or candidate.get("partial") is True:
        return False
    signature = candidate.get("signature")
    text = candidate.get("text", "")
    if isinstance(signature, str) and signature:
        offset = text.find(signature)
        return offset >= 0 and bool(text[offset + len(signature):].strip())
    # C/C++ body spans carry a body-shaped syntax node and a function kind;
    # the extractor's partial flag already reports truncation.
    return True


def _has_body_evidence(candidate: dict[str, Any]) -> bool:
    reasons = _strings(candidate.get("reasons", []))
    return any(marker in reason.casefold() for reason in reasons for marker in _BODY_EVIDENCE_MARKERS)


def _is_signature(candidate: dict[str, Any]) -> bool:
    return (
        str(candidate.get("kind", "")).casefold() in _SIGNATURE_KINDS
        or str(candidate.get("path", "")).casefold().endswith(".pyi")
    )


def _is_signature_side_evidence(candidate: dict[str, Any]) -> bool:
    if _is_signature(candidate):
        return True
    if not _implementation_body(candidate) or _has_body_evidence(candidate):
        return False
    reasons = _strings(candidate.get("reasons", []))
    return any(marker in reason.casefold() for marker in _DIRECT_SOURCE_MARKERS for reason in reasons)


def _direct_anchor_reasons(candidate: dict[str, Any]) -> set[str]:
    return {
        reason.casefold()
        for reason in _strings(candidate.get("reasons", []))
        if any(marker in reason.casefold() for marker in _DIRECT_SOURCE_MARKERS)
    }


def _affordable(candidate: dict[str, Any], budget: int | None) -> bool:
    return budget is None or (0 < _cost(candidate) <= budget)


def _cost(candidate: dict[str, Any]) -> int:
    value = candidate.get("cost", 1)
    return max(1, value) if isinstance(value, int) and not isinstance(value, bool) else 1


def _bounded_int(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        return 0
    return max(0, min(1000, value))


def _strings(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return list(dict.fromkeys(item for item in value if isinstance(item, str)))


def _append_reason(value: Any, reason: str) -> list[str]:
    reasons = _strings(value)
    if reason not in reasons:
        reasons.append(reason)
    return reasons


def _relationship_key(edge: dict[str, Any]) -> tuple[str, str, str] | None:
    a, b, kind = edge.get("a"), edge.get("b"), edge.get("kind")
    if not isinstance(a, str) or not isinstance(b, str) or not isinstance(kind, str):
        return None
    return _key(a, b, kind)


def _key(a: str, b: str, kind: str) -> tuple[str, str, str]:
    first, second = sorted((a, b))
    return first, second, kind


def _edge_confidence(edge: dict[str, Any]) -> int:
    return {
        "resolved_import_binding": 4,
        "static": 3,
        "local_include": 3,
        "syntax_inferred_unique_local_name": 2,
    }.get(str(edge.get("confidence", "")), 0)


def _inferred_local_reference_edges(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Resolve unique same-file name references from serialized syntax facts."""
    definitions: dict[tuple[str, str], list[str]] = {}
    for candidate in candidates:
        if candidate.get("mandatory") is True or not _implementation_body(candidate):
            continue
        if candidate.get("partial") is True:
            continue
        names = candidate.get("defined_symbols", [])
        if isinstance(names, str):
            names = [names]
        if not isinstance(names, list):
            continue
        for name in names:
            if isinstance(name, str) and name:
                key = (str(candidate.get("path", "")), name.casefold())
                definitions.setdefault(key, []).append(candidate["id"])

    by_id = {candidate["id"]: candidate for candidate in candidates if isinstance(candidate.get("id"), str)}
    inferred: list[dict[str, Any]] = []
    for caller in candidates:
        if caller.get("mandatory") is True or not _implementation_body(caller):
            continue
        references = caller.get("references", [])
        shadowed = caller.get("shadowed_symbols", [])
        if isinstance(shadowed, str):
            shadowed = [shadowed]
        shadowed_names = {name.casefold() for name in shadowed if isinstance(name, str)} if isinstance(shadowed, list) else set()
        if not isinstance(references, list):
            continue
        path = str(caller.get("path", ""))
        for reference in references:
            if not isinstance(reference, str) or reference.casefold() in shadowed_names:
                continue
            targets = definitions.get((path, reference.casefold()), [])
            if len(targets) != 1 or targets[0] == caller.get("id"):
                continue
            target = by_id.get(targets[0])
            if target is None or target.get("partial") is True:
                continue
            inferred.append({
                "a": caller["id"],
                "b": target["id"],
                "kind": "references",
                "confidence": "syntax_inferred_unique_local_name",
            })
    return inferred


def _valid_relationship_shape(kind: str, a: dict[str, Any], b: dict[str, Any]) -> bool:
    if a.get("partial") is True or b.get("partial") is True:
        return False
    a_kind, b_kind = str(a.get("kind", "")).casefold(), str(b.get("kind", "")).casefold()
    if kind == "test_reference":
        roles = {str(a.get("role", "")).casefold(), str(b.get("role", "")).casefold()}
        return "test" in roles and "source" in roles
    if kind == "references":
        return a_kind in {"function", "method", "class", "assignment", "declaration", "type"} and b_kind in {
            "function", "method", "class", "assignment", "declaration", "type"
        }
    if kind == "imports":
        return (a_kind in {"import", "include"} and b_kind not in {"signature", "prototype", "declaration", "file"}) or (
            b_kind in {"import", "include"} and a_kind not in {"signature", "prototype", "declaration", "file"}
        )
    return False


def _edge_touches_direct_evidence(
    left: str,
    right: str,
    evidence_ids: set[str],
    a: dict[str, Any],
    b: dict[str, Any],
    query_names: set[str],
) -> bool:
    if left in evidence_ids or right in evidence_ids:
        return True
    # A test may be needed as a second source artifact when its exact name was
    # requested and the other endpoint is an evidenced implementation.
    for candidate in (a, b):
        definitions = candidate.get("defined_symbols", [])
        if isinstance(definitions, str):
            definitions = [definitions]
        if isinstance(definitions, list) and any(
            isinstance(name, str) and name.casefold() in query_names for name in definitions
        ):
            if _has_body_evidence(candidate):
                return True
    return False


def _edge_bonus(kind: str, confidence: str) -> int:
    base = {"test_reference": 90, "references": 65, "imports": 45}.get(kind, 0)
    if confidence == "syntax_inferred_unique_local_name":
        base = base * 2 // 3
    return base
