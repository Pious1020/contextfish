"""Global BM25F candidate-pool retrieval.

The baseline retriever remains the default.  This opt-in policy scores every
non-file source span, preserves explicit pins and baseline diagnostic anchors,
then applies a deterministic file-balanced pool cap.  It only reads indexed
source text and metadata; it never imports or executes repository code.
"""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
import hashlib
import json
import re
from typing import Any, Mapping, Sequence

from . import evaluator_bm25
from .rendering import render_snippet
from .retrieval import (
    _add_overlap_conflicts,
    _candidate_copy,
    _normalize_pins,
    _relationship_bonus,
    _trusted_relationship,
    retrieve,
)
from .tokenizer import TokenCounter


RETRIEVERS = ("baseline", "bm25-global")
RETRIEVAL_VERSION = "contextfish.retrieval.global-bm25f.v1"
DEFAULT_POOL_CAP = 128
RELATIONSHIP_CAP = 4096

_DIRECT_ANCHOR_PREFIXES = (
    "task names file ", "diagnostic names file ",
    "task points to ", "diagnostic points to ",
    "task points near ", "diagnostic points near ",
)

RETRIEVAL_POLICY = {
    "version": RETRIEVAL_VERSION,
    "candidate_source": "all indexed non-file spans plus baseline pins and direct anchors",
    "pool_cap": DEFAULT_POOL_CAP,
    "pool_order": "preserved pins, direct anchors, rare named-definition owners, then file-balanced BM25F passes",
    "named_definition_anchors": "exact query-mentioned names with at most four distinct definition owners, following BM25F negation/stale-source exclusions; one complete body per owner when available",
    "relationships": "trusted static source edges only; one highest-base-score neighbor per candidate during scoring; rebuilt for the retained pool",
    "relationship_cap": RELATIONSHIP_CAP,
    "cost": "max(1, TokenCounter.count(render_snippet(candidate)) + 2); supplied baseline costs are retained",
}


def retrieve_global(
    index: dict[str, Any],
    task: str,
    diagnostics: str = "",
    pins: list[str] | None = None,
    counter: TokenCounter | None = None,
    *,
    baseline: dict[str, Any] | None = None,
    limit: int = DEFAULT_POOL_CAP,
) -> dict[str, Any]:
    """Build a source-safe, global BM25F pool using the standard retrieval shape.

    ``baseline`` may be the result of :func:`contextfish.retrieval.retrieve`;
    baseline candidates with explicit pin or direct-anchor provenance are
    retained ahead of globally scored candidates.  Supplied costs are kept,
    while newly admitted candidates receive exact rendered costs.
    """

    if not isinstance(index, dict) or not isinstance(index.get("snippets"), list):
        raise ValueError("index must contain a snippets list")
    if not isinstance(task, str) or not isinstance(diagnostics, str):
        raise ValueError("task and diagnostics must be strings")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        raise ValueError("limit must be a non-negative integer")
    if pins is not None and not isinstance(pins, list):
        raise ValueError("pins must be a list of repository-relative file paths")
    if baseline is not None and not isinstance(baseline, dict):
        raise ValueError("baseline must be a retrieval result dictionary")

    pool_cap = min(limit, DEFAULT_POOL_CAP)
    token_counter = counter or TokenCounter()
    base = baseline if baseline is not None else retrieve(
        index, task, diagnostics, pins or [], limit=pool_cap,
    )
    if not isinstance(base.get("candidates"), list) or any(
        not isinstance(item, dict) for item in base["candidates"]
    ):
        raise ValueError("baseline must contain a candidates list of objects")

    snippets = [
        item for item in index["snippets"]
        if isinstance(item, dict) and isinstance(item.get("id"), str) and item["id"]
    ]
    by_id = {item["id"]: item for item in snippets}
    baseline_by_id: dict[str, dict[str, Any]] = {}
    for candidate in base["candidates"]:
        ident = candidate.get("id")
        if not isinstance(ident, str) or not ident or ident not in by_id:
            raise ValueError("baseline candidate IDs must refer to indexed source snippets")
        if ident in baseline_by_id:
            raise ValueError("baseline candidates must have unique IDs")
        baseline_by_id[ident] = candidate

    pin_paths = _normalize_pins(index, pins or [])
    file_by_path = {
        _normalized_path(snippet.get("path", "")): snippet
        for snippet in snippets if snippet.get("kind") == "file"
    }
    missing_pins = [path for path in pin_paths if path not in file_by_path]
    if missing_pins:
        missing = ", ".join(missing_pins)
        raise ValueError(
            f"pinned file(s) are not indexed: {missing}; pass them to build_index(include_paths=...) "
            "and check that each path is a supported, safe text file"
        )

    # Baseline mandatory candidates preserve explicit pins even when the
    # caller supplies a precomputed baseline and omits ``pins`` here.
    pin_ids = {
        candidate["id"] for candidate in base["candidates"]
        if candidate.get("mandatory") is True
    }
    pin_ids.update(file_by_path[path]["id"] for path in pin_paths)
    anchor_ids = [
        candidate["id"] for candidate in base["candidates"]
        if candidate["id"] not in pin_ids and _is_direct_anchor(candidate)
    ]
    anchor_id_set = set(anchor_ids)

    named_owners = _named_definition_anchors(index, task, diagnostics)
    named_owner_ids = set(named_owners)

    full_candidates: list[dict[str, Any]] = []
    for snippet in snippets:
        ident = snippet["id"]
        if snippet.get("kind") == "file" and ident not in pin_ids:
            continue
        baseline_candidate = baseline_by_id.get(ident)
        if ident in pin_ids and baseline_candidate is None:
            path = _normalized_path(snippet.get("path", ""))
            candidate = _candidate_copy(
                snippet, value=0, covers=[], mandatory=True,
                reasons=[f"explicitly pinned whole file {path}"],
            )
        elif baseline_candidate is not None:
            # Keep any exact rendered cost and source provenance already
            # computed by the caller, even when global ranking admits an
            # ordinary candidate from the baseline pool.
            candidate = deepcopy(baseline_candidate)
        else:
            candidate = _candidate_copy(
                snippet, value=0, covers=[], mandatory=False, reasons=[],
            )
        full_candidates.append(candidate)

    full_ids = {item["id"] for item in full_candidates}
    if not pin_ids <= full_ids or not anchor_id_set <= full_ids:
        raise AssertionError("global candidate construction dropped a baseline pin or direct anchor")

    full_retrieval = {
        "candidates": full_candidates,
        "relationships": [],
        "omitted_count": 0,
        "warnings": [],
        "scorer": base.get("scorer", {}),
    }
    # BM25F's graph score uses only each candidate's best neighbor. Select the
    # highest base-score trusted edge per candidate before the 4,096-edge cap,
    # so graph ordering cannot erase that neighbor in a large source graph.
    unlinked = evaluator_bm25.evaluate(index, task, diagnostics, full_retrieval)
    scoring_relationships = _score_preserving_relationships(index, unlinked["candidates"])
    scored = evaluator_bm25.evaluate(index, task, diagnostics, {
        **full_retrieval,
        "candidates": unlinked["candidates"],
        "relationships": scoring_relationships,
    })
    scored_by_id = {candidate["id"]: candidate for candidate in scored["candidates"]}

    # Preserve pins and source-derived baseline anchors, followed by exact
    # names with few distinct definition owners. Signature/body views sharing
    # an owner count once; this policy never sees relevance labels.
    preserved_pins = sorted(pin_ids)
    preserved_anchors = [ident for ident in anchor_ids if ident in scored_by_id]
    preserved_named = sorted(
        (ident for ident in named_owner_ids
         if ident in scored_by_id and ident not in pin_ids and ident not in anchor_id_set),
        key=lambda ident: (
            -int(scored_by_id[ident].get("value", 0)),
            str(scored_by_id[ident].get("path", "")), ident,
        ),
    )
    preserved = list(dict.fromkeys([*preserved_pins, *preserved_anchors, *preserved_named]))
    target_count = max(pool_cap, len(preserved))
    remaining = max(0, target_count - len(preserved))

    by_path: dict[str, list[str]] = {}
    preserved_set = set(preserved)
    for ident, candidate in scored_by_id.items():
        if ident in preserved_set:
            continue
        by_path.setdefault(str(candidate.get("path", "")), []).append(ident)
    for path_ids in by_path.values():
        path_ids.sort(key=lambda ident: (-int(scored_by_id[ident].get("value", 0)), ident))
    tail: list[str] = []
    depth = 0
    while len(tail) < remaining:
        round_ids = [path_ids[depth] for path_ids in by_path.values() if depth < len(path_ids)]
        if not round_ids:
            break
        round_ids.sort(key=lambda ident: (
            -int(scored_by_id[ident].get("value", 0)),
            str(scored_by_id[ident].get("path", "")), ident,
        ))
        tail.extend(round_ids)
        depth += 1

    selected_ids = [*preserved, *tail[:remaining]]
    final_candidates = [scored_by_id[ident] for ident in selected_ids]
    for candidate in final_candidates:
        cost = candidate.get("cost")
        if isinstance(cost, int) and not isinstance(cost, bool) and cost >= 1:
            continue
        candidate["cost"] = max(1, token_counter.count(render_snippet(candidate)) + 2)

    # Overlap conflicts depend on pool membership and must be rebuilt. Trusted
    # source relationships are likewise restricted to surviving endpoints.
    _add_overlap_conflicts(final_candidates)
    relationships = _static_relationships(index, final_candidates)
    warnings = [
        str(item) for item in base.get("warnings", []) if isinstance(item, str)
    ]
    index_warnings = index.get("warnings", [])
    if isinstance(index_warnings, list):
        warnings.extend(str(item) for item in index_warnings if isinstance(item, str))
    if len(preserved) > pool_cap:
        warnings.append(
            f"{len(preserved)} preserved pins/anchors exceed global pool cap {pool_cap}"
        )
    if scoring_relationships and len(scoring_relationships) >= RELATIONSHIP_CAP:
        warnings.append(
            f"scoring relationships reached the {RELATIONSHIP_CAP}-edge trusted limit; additional edges may be omitted"
        )
    if len(relationships) >= RELATIONSHIP_CAP:
        warnings.append(
            f"pool relationships reached the {RELATIONSHIP_CAP}-edge trusted limit; additional edges may be omitted"
        )

    result = {
        "candidates": final_candidates,
        "relationships": relationships,
        "omitted_count": max(0, len(scored_by_id) - len(final_candidates)),
        "warnings": _unique_strings(warnings),
        "scorer": scored.get("scorer", {}),
        "retrieval_policy": {
            **RETRIEVAL_POLICY,
            "pool_cap": pool_cap,
            "scored_candidate_count": len(scored_by_id),
            "actual_pool_size": len(final_candidates),
            "preserved_pin_count": len(preserved_pins),
            "preserved_direct_anchor_count": len(preserved_anchors),
            "preserved_named_definition_count": len(preserved_named),
            "scoring_relationship_count": len(scoring_relationships),
            "pool_relationship_count": len(relationships),
            "overlap_conflict_pair_count": sum(
                len(candidate.get("conflicts", [])) for candidate in final_candidates
            ) // 2,
            "candidate_source_sha256": _source_fingerprint(final_candidates),
        },
    }
    return result


def _named_definition_anchors(
    index: Mapping[str, Any], task: str, diagnostics: str,
) -> dict[str, dict[str, Any]]:
    """Find rare, explicitly mentioned definition owners without labels."""

    query_text = task + "\n" + diagnostics
    excluded_terms = evaluator_bm25._excluded_query_terms(task)
    diagnostic_components, diagnostic_composites = evaluator_bm25._query_terms(diagnostics)
    # Match BM25F's clause policy exactly: explicit task negation/stale-source
    # language suppresses that name, while a diagnostic mention restores it.
    excluded_terms.difference_update(diagnostic_components | diagnostic_composites)
    query_terms: dict[str, bool] = {}
    for match in evaluator_bm25._WORD_RE.finditer(query_text):
        raw = match.group(0)
        if raw.isdigit():
            continue
        term = raw.casefold()
        if len(term) < 4 or term in evaluator_bm25._STOPWORDS or term in evaluator_bm25._COMMON_CODE_TERMS:
            continue
        if term in excluded_terms:
            continue
        quoted = (
            match.start() > 0 and query_text[match.start() - 1] in {"`", "'", '"'}
        ) or (
            match.end() < len(query_text) and query_text[match.end()] in {"`", "'", '"'}
        )
        previous = query_text[match.start() - 1] if match.start() > 0 else ""
        following = query_text[match.end()] if match.end() < len(query_text) else ""
        next_following = query_text[match.end() + 1] if match.end() + 1 < len(query_text) else ""
        qualified = (
            previous in {".", ":", ">"}
            or (following == "." and bool(next_following) and (next_following.isalpha() or next_following == "_"))
            or (following in {":", "-"} and next_following in {":", ">"})
        )
        identifier_shape = (
            not raw.isupper()
            and ("_" in raw or any(char.isupper() for char in raw[1:]) or any(char.isdigit() for char in raw))
        )
        if identifier_shape or qualified or quoted:
            query_terms[term] = True
        elif raw.islower() and len(term) >= 7:
            query_terms.setdefault(term, False)

    owners: dict[tuple[str, str, int], dict[str, Any]] = {}
    for snippet in index.get("snippets", []):
        if not isinstance(snippet, dict) or snippet.get("kind") == "file":
            continue
        defined = snippet.get("defined_symbols")
        if not isinstance(defined, list) or not any(isinstance(name, str) and name for name in defined):
            continue
        path = str(snippet.get("path", ""))
        qualified_name = str(snippet.get("qualified_name") or "")
        start = _line_number(snippet.get("start_line", 1))
        fallback_name = ",".join(sorted(name for name in defined if isinstance(name, str)))
        owner_key = (path, qualified_name or fallback_name, start)
        owner = owners.setdefault(owner_key, {"terms": set(), "components": set(), "candidates": []})
        names = [name for name in defined if isinstance(name, str)]
        if qualified_name:
            names.append(qualified_name)
        for name in names:
            for component in re.split(r"(?:::|->|\.)", name):
                if not component:
                    continue
                owner["terms"].add(component.casefold())
                # Split CamelCase qualifiers, but keep snake_case names whole
                # so ordinary prose cannot match a generic suffix.
                if "_" not in component and any(char.isupper() for char in component[1:]):
                    owner["components"].update(
                        part.casefold() for part in evaluator_bm25._CAMEL_RE.findall(component)
                    )
        owner["candidates"].append(snippet)

    owner_frequency: Counter[str] = Counter()
    owner_matches: dict[tuple[str, str, int], set[str]] = {}
    for owner_key, owner in owners.items():
        eligible = {
            term for term, allow_components in query_terms.items()
            if term in owner["terms"] or (allow_components and term in owner["components"])
        }
        owner_matches[owner_key] = eligible
        owner_frequency.update(eligible)

    anchors: dict[str, dict[str, Any]] = {}
    for owner_key, owner in owners.items():
        matches = sorted(
            term for term in owner_matches[owner_key]
            if 0 < owner_frequency[term] <= 4
        )
        if not matches:
            continue
        spans = owner["candidates"]
        bodies = [
            item for item in spans
            if item.get("kind") not in {"signature", "include", "import", "file"}
            and item.get("partial") is not True
        ]
        choices = bodies or [item for item in spans if item.get("kind") == "signature"] or spans
        choices = sorted(choices, key=lambda item: (
            0 if item.get("kind") in {"function", "class", "definition"} else 1,
            1 if item.get("partial") else 0,
            _line_number(item.get("end_line", 1)) - _line_number(item.get("start_line", 1)),
            str(item.get("id", "")),
        ))
        chosen = choices[0]
        ident = str(chosen.get("id", ""))
        if not ident:
            continue
        record = {
            "id": ident,
            "path": owner_key[0],
            "qualified_name": owner_key[1],
            "start_line": owner_key[2],
            "matched_query_terms": matches,
            "signature_fallback": chosen.get("kind") == "signature",
        }
        prior = anchors.get(ident)
        if prior is None or (len(matches), matches) > (len(prior["matched_query_terms"]), prior["matched_query_terms"]):
            anchors[ident] = record
    return anchors


def _score_preserving_relationships(
    index: Mapping[str, Any], candidates: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    values = {str(item["id"]): int(item.get("value", 0)) for item in candidates}
    incident: dict[str, list[dict[str, Any]]] = {ident: [] for ident in values}
    for edge in _collect_static_relationships(index, candidates):
        incident[edge["a"]].append(edge)
        incident[edge["b"]].append(edge)
    chosen: dict[tuple[str, str, str], dict[str, Any]] = {}
    for ident, edges in incident.items():
        if not edges:
            continue
        best = min(edges, key=lambda edge: (
            -values[edge["b"] if edge["a"] == ident else edge["a"]],
            edge["b"] if edge["a"] == ident else edge["a"],
            edge["kind"], edge["a"], edge["b"],
        ))
        chosen[(best["a"], best["b"], best["kind"])] = best
    return [chosen[key] for key in sorted(chosen)[:RELATIONSHIP_CAP]]


def _collect_static_relationships(
    index: Mapping[str, Any], candidates: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    by_id = {str(item["id"]): item for item in candidates}
    edges: dict[tuple[str, str, str], dict[str, Any]] = {}
    for raw in index.get("relationships", []):
        if not isinstance(raw, dict) or not _trusted_relationship(raw):
            continue
        a, b = raw.get("a"), raw.get("b")
        if not isinstance(a, str) or not isinstance(b, str) or a == b:
            continue
        if a not in by_id or b not in by_id or by_id[a].get("partial") or by_id[b].get("partial"):
            continue
        kind = str(raw.get("kind", ""))
        left, right = sorted((a, b))
        key = (left, right, kind)
        edges.setdefault(key, {
            "a": left,
            "b": right,
            "bonus": _relationship_bonus(kind),
            "kind": kind,
            "confidence": raw.get("confidence"),
        })
    return [edges[key] for key in sorted(edges)]


def _static_relationships(
    index: Mapping[str, Any], candidates: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    return _collect_static_relationships(index, candidates)[:RELATIONSHIP_CAP]


def _source_fingerprint(candidates: Sequence[Mapping[str, Any]]) -> str:
    fields = (
        "id", "path", "start_line", "end_line", "text", "sha256", "kind",
        "symbols", "fallback", "partial", "window", "window_count", "role",
    )
    rows = [
        {key: candidate.get(key) for key in fields if key in candidate}
        for candidate in sorted(candidates, key=lambda item: str(item.get("id", "")))
    ]
    raw = json.dumps(rows, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _is_direct_anchor(candidate: Mapping[str, Any]) -> bool:
    reasons = candidate.get("reasons", [])
    return isinstance(reasons, list) and any(
        isinstance(reason, str) and reason.startswith(_DIRECT_ANCHOR_PREFIXES)
        for reason in reasons
    )


def _normalized_path(path: Any) -> str:
    if not isinstance(path, str):
        return ""
    return path.replace("\\", "/").removeprefix("./")


def _line_number(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 1


def _unique_strings(values: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(value for value in values if isinstance(value, str)))
