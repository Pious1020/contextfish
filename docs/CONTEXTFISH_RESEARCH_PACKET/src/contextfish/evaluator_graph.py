"""Graph-aware, source-grounded scoring for bounded context bundles.

The evaluator keeps retrieval's individual relevance scores and adds a small
number of source-level bundle signals. It does not infer runtime behavior or
causal usefulness from static graph links.
"""

from __future__ import annotations

from copy import deepcopy
import re
from typing import Any


EVALUATOR_VERSION = "contextfish.evaluator.graph.v1"

_TRUSTED_CONFIDENCE = {
    "static",
    "resolved_import_binding",
    "local_include",
    "syntax_inferred_unique_local_name",
}
_RELATIONSHIP_BONUS = {
    "test_reference": {
        "resolved_import_binding": 86,
        "syntax_inferred_unique_local_name": 52,
    },
    "references": {
        "resolved_import_binding": 60,
        "syntax_inferred_unique_local_name": 36,
    },
    "imports": {"static": 32, "local_include": 28},
}
_CONFIDENCE_ORDER = {
    "resolved_import_binding": 4,
    "static": 3,
    "local_include": 3,
    "syntax_inferred_unique_local_name": 2,
}
_CODE_KINDS = {"function", "class", "assignment", "declaration", "type"}
_IMPORT_KINDS = {"import", "include"}
_MAX_RELATIONSHIPS = 4096
_MAX_RELATIONSHIP_DEGREE = 4
_MAX_ENDPOINT_BONUS = 192
_MAX_TEST_REFERENCE_COVERS = 4
_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z_0-9]*|\d+")
_CAMEL_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z]|\b)|[A-Z]?[a-z]+|[A-Z]+|\d+")
_QUERY_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "before", "but",
    "by", "can", "could", "do", "does", "for", "from", "has", "have",
    "how", "if", "in", "into", "is", "it", "its", "of", "on", "or",
    "that", "the", "their", "then", "there", "this", "to", "was", "were",
    "what", "when", "where", "which", "with", "would",
}


def evaluate(
    index: dict[str, Any],
    task: str,
    diagnostics: str,
    retrieved: dict[str, Any],
) -> dict[str, Any]:
    """Return a deep-copied retrieval result with bundle-level graph signals.

    Only value, covers, reasons, relationships and scorer provenance are
    changed. Candidate identity, source fields, costs, mandatory flags,
    conflicts, hashes, and the candidate pool are preserved.
    """

    if not isinstance(index, dict):
        raise ValueError("index must be a dictionary")
    if not isinstance(task, str) or not isinstance(diagnostics, str):
        raise ValueError("task and diagnostics must be strings")
    if not isinstance(retrieved, dict) or not isinstance(retrieved.get("candidates"), list):
        raise ValueError("retrieved must contain a candidates list")

    result = deepcopy(retrieved)
    candidates = result["candidates"]
    by_id: dict[str, dict[str, Any]] = {}
    for candidate in candidates:
        if not isinstance(candidate, dict):
            raise ValueError("retrieved candidates must be dictionaries")
        ident = candidate.get("id")
        if not isinstance(ident, str) or not ident:
            raise ValueError("candidate IDs must be non-empty strings")
        if ident in by_id:
            raise ValueError(f"duplicate candidate ID: {ident}")
        value = candidate.get("value", 0)
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"candidate {ident!r} value must be an integer")
        candidate["value"] = max(0, min(1000, value))
        covers = candidate.get("covers", [])
        if not isinstance(covers, list) or any(not isinstance(term, str) for term in covers):
            raise ValueError(f"candidate {ident!r} covers must be a list of strings")
        candidate["covers"] = sorted(set(covers))
        reasons = candidate.get("reasons", [])
        if not isinstance(reasons, list):
            reasons = [reasons] if isinstance(reasons, str) else []
        candidate["reasons"] = _unique_strings(reasons)
        by_id[ident] = candidate

    query_terms = _query_terms(task + "\n" + diagnostics)
    raw_edges = index.get("relationships")
    if not isinstance(raw_edges, list) or not raw_edges:
        # Older callers may supply the source-derived, pool-filtered graph only
        # through retrieval. It remains subject to the same confidence checks.
        raw_edges = retrieved.get("relationships", [])
    if not isinstance(raw_edges, list):
        raw_edges = []

    selected_edges = _select_relationships(raw_edges, by_id, query_terms)
    _add_edge_reasons(selected_edges, by_id)
    _add_test_reference_covers(selected_edges, by_id, query_terms)

    result["relationships"] = selected_edges
    scorer = result.get("scorer")
    if not isinstance(scorer, dict):
        scorer = {}
    else:
        scorer = deepcopy(scorer)
    scorer.setdefault("retrieval_version", scorer.get("version"))
    scorer["version"] = EVALUATOR_VERSION
    scorer["graph_evaluator"] = {
        "version": EVALUATOR_VERSION,
        "model": "retrieval value + unique query coverage + sparse pairwise support",
        "relationship_confidence": "static source links and unique-name syntax inferences only",
        "causal_claim": False,
        "max_relationships": _MAX_RELATIONSHIPS,
        "max_relationship_degree": _MAX_RELATIONSHIP_DEGREE,
        "max_endpoint_relationship_bonus": _MAX_ENDPOINT_BONUS,
        "test_reference_cover_limit": _MAX_TEST_REFERENCE_COVERS,
    }
    result["scorer"] = scorer
    return result


def _query_terms(text: str) -> set[str]:
    """Extract simple query concepts matching retrieval's visible covers."""

    terms: set[str] = set()
    for token in _TOKEN_RE.findall(text):
        pieces = re.split(r"_+", token)
        for piece in pieces:
            if not piece:
                continue
            subtokens = _CAMEL_RE.findall(piece) or [piece]
            for item in subtokens:
                normalized = item.casefold()
                if len(normalized) >= 2 and normalized not in _QUERY_STOPWORDS:
                    terms.add(normalized)
            folded = piece.casefold()
            if len(folded) >= 3 and (piece != token or any(c.isupper() for c in piece[1:])):
                terms.add(folded)
        folded_token = token.casefold()
        if len(folded_token) >= 3 and ("_" in token or any(c.isupper() for c in token[1:])):
            terms.add(folded_token)
    return terms


def _select_relationships(
    raw_edges: list[Any],
    by_id: dict[str, dict[str, Any]],
    query_terms: set[str],
) -> list[dict[str, Any]]:
    best_by_pair: dict[tuple[str, str], dict[str, Any]] = {}
    conflicts = _conflict_pairs(by_id)

    for raw in raw_edges:
        if not isinstance(raw, dict):
            continue
        a, b = raw.get("a"), raw.get("b")
        if not isinstance(a, str) or not isinstance(b, str) or a == b:
            continue
        if a not in by_id or b not in by_id:
            continue
        pair = tuple(sorted((a, b)))
        if pair in conflicts:
            continue
        kind = str(raw.get("kind", "")).casefold()
        confidence = raw.get("confidence")
        if not isinstance(confidence, str):
            continue
        confidence = confidence.casefold()
        if confidence not in _TRUSTED_CONFIDENCE:
            continue
        bonus = _RELATIONSHIP_BONUS.get(kind, {}).get(confidence)
        if not bonus or not _valid_edge_shape(kind, by_id[a], by_id[b]):
            continue
        if not (_task_relevant(by_id[a], query_terms) or _task_relevant(by_id[b], query_terms)):
            continue

        edge = {"a": a, "b": b, "bonus": bonus, "kind": kind, "confidence": confidence}
        previous = best_by_pair.get(pair)
        if previous is None or _edge_rank(edge, by_id) > _edge_rank(previous, by_id):
            best_by_pair[pair] = edge

    ranked = sorted(
        best_by_pair.values(),
        key=lambda edge: (
            -edge["bonus"],
            -_confidence_rank(edge["confidence"]),
            -_coverage_signal(edge, by_id),
            tuple(sorted((edge["a"], edge["b"]))),
            edge["kind"],
        ),
    )

    degree = {ident: 0 for ident in by_id}
    endpoint_bonus = {ident: 0 for ident in by_id}
    accepted = []
    for edge in ranked:
        if len(accepted) >= _MAX_RELATIONSHIPS:
            break
        a, b, bonus = edge["a"], edge["b"], edge["bonus"]
        if degree[a] >= _MAX_RELATIONSHIP_DEGREE or degree[b] >= _MAX_RELATIONSHIP_DEGREE:
            continue
        if endpoint_bonus[a] + bonus > _MAX_ENDPOINT_BONUS:
            continue
        if endpoint_bonus[b] + bonus > _MAX_ENDPOINT_BONUS:
            continue
        accepted.append(edge)
        degree[a] += 1
        degree[b] += 1
        endpoint_bonus[a] += bonus
        endpoint_bonus[b] += bonus
    return accepted


def _valid_edge_shape(kind: str, a: dict[str, Any], b: dict[str, Any]) -> bool:
    if a.get("partial") or b.get("partial"):
        return False
    a_kind, b_kind = str(a.get("kind", "")).casefold(), str(b.get("kind", "")).casefold()
    if kind == "test_reference":
        roles = {str(a.get("role", "")).casefold(), str(b.get("role", "")).casefold()}
        return (
            "test" in roles
            and "source" in roles
            and a_kind in _CODE_KINDS | _IMPORT_KINDS
            and b_kind in _CODE_KINDS | _IMPORT_KINDS
        )
    if kind == "references":
        return a_kind in _CODE_KINDS and b_kind in _CODE_KINDS
    if kind == "imports":
        return (
            (a_kind in _IMPORT_KINDS and b_kind in _CODE_KINDS)
            or (b_kind in _IMPORT_KINDS and a_kind in _CODE_KINDS)
        )
    return False


def _task_relevant(candidate: dict[str, Any], query_terms: set[str]) -> bool:
    if set(candidate.get("covers", [])) & query_terms:
        return True
    if candidate.get("value", 0) >= 160:
        return True
    reasons = candidate.get("reasons", [])
    return any(
        isinstance(reason, str)
        and any(
            marker in reason.casefold()
            for marker in (
                "points to ",
                "names file ",
                "contains exact identifier",
                "contains exact symbol",
            )
        )
        for reason in reasons
    )


def _conflict_pairs(by_id: dict[str, dict[str, Any]]) -> set[tuple[str, str]]:
    result: set[tuple[str, str]] = set()
    for ident, candidate in by_id.items():
        conflicts = candidate.get("conflicts", [])
        if not isinstance(conflicts, list):
            continue
        for other in conflicts:
            if isinstance(other, str) and other in by_id and other != ident:
                result.add(tuple(sorted((ident, other))))
    return result


def _edge_rank(
    edge: dict[str, Any],
    by_id: dict[str, dict[str, Any]],
) -> tuple[int, int, int, str, str]:
    return (
        edge["bonus"],
        _confidence_rank(edge["confidence"]),
        _coverage_signal(edge, by_id),
        edge["kind"],
        "\0".join(sorted((edge["a"], edge["b"]))),
    )


def _coverage_signal(edge: dict[str, Any], by_id: dict[str, dict[str, Any]]) -> int:
    return min(4, len(by_id[edge["a"]].get("covers", []))) + min(
        4, len(by_id[edge["b"]].get("covers", []))
    )


def _confidence_rank(confidence: str) -> int:
    return _CONFIDENCE_ORDER.get(confidence, 0)


def _add_edge_reasons(
    edges: list[dict[str, Any]],
    by_id: dict[str, dict[str, Any]],
) -> None:
    for edge in edges:
        for source_id, other_id in ((edge["a"], edge["b"]), (edge["b"], edge["a"])):
            source = by_id[source_id]
            other = by_id[other_id]
            location = str(other.get("path", "source"))
            start_line = other.get("start_line")
            if isinstance(start_line, int):
                location += f":{start_line}"
            reason = (
                f"source-level {edge['kind']} link to {location} ({edge['confidence']}); "
                "this is an inferred support signal, not proof of runtime behavior or usefulness"
            )
            source["reasons"] = _unique_strings([*source.get("reasons", []), reason])


def _add_test_reference_covers(
    edges: list[dict[str, Any]],
    by_id: dict[str, dict[str, Any]],
    query_terms: set[str],
) -> None:
    counts = {
        ident: sum(term.startswith("test_reference:") for term in candidate["covers"])
        for ident, candidate in by_id.items()
    }
    for edge in edges:
        if edge["kind"] != "test_reference":
            continue
        test_id = edge["a"] if by_id[edge["a"]].get("role") == "test" else edge["b"]
        implementation_id = edge["b"] if test_id == edge["a"] else edge["a"]
        test = by_id[test_id]
        implementation = by_id[implementation_id]
        terms = sorted(set(implementation.get("covers", [])) & query_terms)
        additions = []
        for term in terms:
            cover = f"test_reference:{term}"
            if cover not in test["covers"] and counts[test_id] < _MAX_TEST_REFERENCE_COVERS:
                additions.append(cover)
                counts[test_id] += 1
            if counts[test_id] >= _MAX_TEST_REFERENCE_COVERS:
                break
        if additions:
            test["covers"] = sorted(set(test["covers"]) | set(additions))
            reason = (
                "static test reference connects to task-related implementation concept(s): "
                + ", ".join(term.split(":", 1)[1] for term in additions)
                + "; this does not establish that the test checks that behavior"
            )
            test["reasons"] = _unique_strings([*test["reasons"], reason])


def _unique_strings(values: list[Any]) -> list[str]:
    result = []
    seen = set()
    for value in values:
        if not isinstance(value, str) or not value or value in seen:
            continue
        result.append(value)
        seen.add(value)
    return result
