"""Development-only probe of a global BM25 candidate-pool treatment.

The script compares the current lexical candidate pool, BM25F rescoring of
that fixed pool, and a global BM25F pool built from every non-file index span.
It never uses evidence or target-symbol labels to retrieve or score candidates.
Evidence and public-task body symbols are consulted only after the three pools
have been produced, for diagnostic reporting.

Typical local invocation (the source trees are pinned snapshots prepared by
the evaluator development harness)::

    uv run --extra dev --extra chess python bench/bm25_global_probe.py

Use ``--dev-fixtures`` and ``--real-base-root`` to point at different local
development fixtures and exact source snapshots.  This is a research probe,
not a production evaluator or a replacement for ``pack``.
"""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from contextfish import evaluator_bm25  # noqa: E402
from contextfish.core import select  # noqa: E402
from contextfish.evaluation import pool_fingerprint  # noqa: E402
from contextfish.indexer import build_index  # noqa: E402
from contextfish.rendering import HEADER, render, render_snippet  # noqa: E402
from contextfish.retrieval import (  # noqa: E402
    _add_overlap_conflicts,
    _candidate_copy,
    _relationship_bonus,
    _trusted_relationship,
    retrieve,
)
from contextfish.tokenizer import TokenCounter  # noqa: E402
from bench.selection_quality import evidence_metrics  # noqa: E402


DEFAULT_DEV_FIXTURES = Path("/tmp/contextfish-evaluator-dev/fixtures.json")
DEFAULT_REAL_BASE_ROOT = Path("/tmp/contextfish-bm25-frozen-base")
DEFAULT_BUDGET = 2000
POOL_CAP = 128
RELATIONSHIP_CAP = 4096
_ANCHOR_PREFIXES = (
    "task names file ", "diagnostic names file ",
    "task points to ", "diagnostic points to ",
    "task points near ", "diagnostic points near ",
)
_SYMBOL_BOUNDARY = r"[A-Za-z_0-9]"


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _json_sha256(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    return _sha256(raw)


def _exact_cost(candidate: Mapping[str, Any], counter: TokenCounter) -> int:
    # Match packing.pack's conservative per-snippet reserve exactly.
    return max(1, counter.count(render_snippet(candidate)) + 2)


def _is_direct_anchor(candidate: Mapping[str, Any]) -> bool:
    reasons = candidate.get("reasons", [])
    return isinstance(reasons, list) and any(
        isinstance(reason, str) and reason.startswith(_ANCHOR_PREFIXES)
        for reason in reasons
    )


def _static_relationships(
    index: Mapping[str, Any], candidates: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Rebuild bounded, trusted static edges for exactly this source pool."""

    return _collect_static_relationships(index, candidates)[:RELATIONSHIP_CAP]


def _collect_static_relationships(
    index: Mapping[str, Any], candidates: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Collect all trusted edges before applying a deterministic protocol cap."""

    by_id = {str(item["id"]): item for item in candidates}
    selected_ids = set(by_id)
    edges: dict[tuple[str, str, str], dict[str, Any]] = {}
    for raw in index.get("relationships", []):
        if not isinstance(raw, dict) or not _trusted_relationship(raw):
            continue
        a, b = raw.get("a"), raw.get("b")
        if not isinstance(a, str) or not isinstance(b, str) or a == b:
            continue
        if a not in selected_ids or b not in selected_ids:
            continue
        if by_id[a].get("partial") or by_id[b].get("partial"):
            continue
        kind = str(raw.get("kind", ""))
        # Relationship endpoints are undirected for selection.  Canonicalizing
        # also collapses reversed duplicates from source indexers.
        left, right = sorted((a, b))
        key = (left, right, kind)
        edge = {
            "a": left,
            "b": right,
            "bonus": _relationship_bonus(kind),
            "kind": kind,
            "confidence": raw.get("confidence"),
        }
        if key not in edges:
            edges[key] = edge
    return [edges[key] for key in sorted(edges)]


def _score_preserving_relationships(
    index: Mapping[str, Any], candidates: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Keep each candidate's best static neighbor before BM25's 4,096-edge cap.

    The BM25F graph bonus uses only the highest-scoring neighbor for each
    candidate. One base-score-best edge per candidate therefore preserves that
    calculation without letting lexicographic truncation erase useful links.
    Only query-to-source BM25F scores are used; evidence labels are unavailable
    during this operation.
    """

    value_by_id = {
        str(candidate["id"]): int(candidate.get("value", 0))
        for candidate in candidates
    }
    incident: dict[str, list[dict[str, Any]]] = {ident: [] for ident in value_by_id}
    for edge in _collect_static_relationships(index, candidates):
        incident[edge["a"]].append(edge)
        incident[edge["b"]].append(edge)
    chosen: dict[tuple[str, str, str], dict[str, Any]] = {}
    for ident, edges in incident.items():
        if not edges:
            continue
        best = min(edges, key=lambda edge: (
            -value_by_id[edge["b"] if edge["a"] == ident else edge["a"]],
            edge["b"] if edge["a"] == ident else edge["a"],
            edge["kind"], edge["a"], edge["b"],
        ))
        chosen[(best["a"], best["b"], best["kind"])] = best
    return [chosen[key] for key in sorted(chosen)[:RELATIONSHIP_CAP]]


def _named_definition_anchors(
    index: Mapping[str, Any], task: str, diagnostics: str,
) -> dict[str, dict[str, Any]]:
    """Find rare query-mentioned definition owners, without reading labels.

    Definition-owner frequency is counted once per path/qualified-name/source
    line. Signature and body views of one definition therefore count once,
    while raw reference occurrences do not contribute to rarity.
    """

    # Keep raw identifiers whole. A long lowercase token such as "ichunked"
    # may be an explicit definition name in ordinary prose; short prose words
    # and lowercase pieces of hyphenated phrases are not expanded into names.
    query_terms: dict[str, bool] = {}
    query_text = task + "\n" + diagnostics
    excluded_terms = evaluator_bm25._excluded_query_terms(task)
    diagnostic_components, diagnostic_composites = evaluator_bm25._query_terms(diagnostics)
    excluded_terms.difference_update(diagnostic_components | diagnostic_composites)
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
            match.start() > 0 and query_text[match.start() - 1] in {'`', "'", '"'}
        ) or (
            match.end() < len(query_text) and query_text[match.end()] in {'`', "'", '"'}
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
            # Long lowercase query tokens match exact owner names only.
            query_terms.setdefault(term, False)
    owners: dict[tuple[str, str, int], dict[str, Any]] = {}
    for snippet in index.get("snippets", []):
        if not isinstance(snippet, dict) or snippet.get("kind") == "file":
            continue
        defined = snippet.get("defined_symbols")
        if not isinstance(defined, list) or not any(isinstance(name, str) and name for name in defined):
            continue
        path = str(snippet.get("path", ""))
        qualified = str(snippet.get("qualified_name") or "")
        start = int(snippet.get("start_line", 1))
        owner_key = (path, qualified or ",".join(sorted(name for name in defined if isinstance(name, str))), start)
        owner = owners.setdefault(owner_key, {"terms": set(), "components": set(), "candidates": []})
        names = [name for name in defined if isinstance(name, str)]
        if qualified:
            names.append(qualified)
        for name in names:
            for component in re.split(r"(?:::|->|\.)", name):
                if not component:
                    continue
                owner["terms"].add(component.casefold())
                # CamelCase components are useful for explicit qualified
                # owners such as SessionRedirectMixin.resolve_redirects;
                # keep snake_case names whole to avoid matching generic prose
                # words to arbitrary suffixes such as address_in_network.
                if "_" not in component and any(char.isupper() for char in component[1:]):
                    owner["components"].update(
                        part.casefold() for part in evaluator_bm25._CAMEL_RE.findall(component)
                    )
        owner["candidates"].append(snippet)

    owner_frequency: Counter[str] = Counter()
    owner_matches: dict[tuple[str, str, int], set[str]] = {}
    for owner_key, owner in owners.items():
        eligible = set()
        for term, allow_components in query_terms.items():
            if term in owner["terms"] or (allow_components and term in owner["components"]):
                eligible.add(term)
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
        body_spans = [
            item for item in spans
            if item.get("kind") not in {"signature", "include", "import", "file"}
            and item.get("partial") is not True
        ]
        choices = body_spans or [item for item in spans if item.get("kind") == "signature"] or spans
        choices = sorted(choices, key=lambda item: (
            0 if item.get("kind") in {"function", "class", "definition"} else 1,
            1 if item.get("partial") else 0,
            int(item.get("end_line", 1)) - int(item.get("start_line", 1)),
            str(item.get("id", "")),
        ))
        chosen = choices[0]
        ident = str(chosen["id"])
        record = {
            "id": ident,
            "path": owner_key[0],
            "qualified_name": owner_key[1],
            "start_line": owner_key[2],
            "matched_query_terms": matches,
            "definition_owner_frequency": {term: owner_frequency[term] for term in matches},
            "span_kind": chosen.get("kind"),
            "signature_fallback": chosen.get("kind") == "signature",
        }
        prior = anchors.get(ident)
        if prior is None or (len(matches), matches) > (len(prior["matched_query_terms"]), prior["matched_query_terms"]):
            anchors[ident] = record
    return anchors


def _costed_baseline(
    index: dict[str, Any], task: str, diagnostics: str, pins: Sequence[str], counter: TokenCounter,
) -> tuple[dict[str, Any], float]:
    started = time.perf_counter()
    retrieved = retrieve(index, task, diagnostics, list(pins), limit=POOL_CAP)
    for candidate in retrieved["candidates"]:
        candidate["cost"] = _exact_cost(candidate, counter)
    return retrieved, time.perf_counter() - started


def _global_bm25(
    index: dict[str, Any],
    task: str,
    diagnostics: str,
    baseline: dict[str, Any],
    counter: TokenCounter,
    *,
    cap: int = POOL_CAP,
) -> dict[str, Any]:
    """Score all non-file spans, then retain a deterministic file-balanced cap."""

    started = time.perf_counter()
    baseline_by_id = {item["id"]: item for item in baseline["candidates"]}
    pin_ids = {
        ident for ident, candidate in baseline_by_id.items()
        if candidate.get("mandatory") is True
    }
    anchor_ids = [
        item["id"] for item in baseline["candidates"]
        if item["id"] not in pin_ids and _is_direct_anchor(item)
    ]
    anchor_id_set = set(anchor_ids)
    named_owners = _named_definition_anchors(index, task, diagnostics)
    named_owner_ids = set(named_owners)

    candidates: list[dict[str, Any]] = []
    for snippet in index.get("snippets", []):
        if not isinstance(snippet, dict) or not isinstance(snippet.get("id"), str):
            continue
        ident = snippet["id"]
        if snippet.get("kind") == "file" and ident not in pin_ids:
            continue
        if ident in pin_ids or ident in anchor_id_set:
            candidate = deepcopy(baseline_by_id[ident])
        else:
            candidate = _candidate_copy(
                snippet, value=0, covers=[], mandatory=False, reasons=[],
            )
        candidates.append(candidate)

    full_pool_ids = {item["id"] for item in candidates}
    if not pin_ids <= full_pool_ids or not anchor_id_set <= full_pool_ids:
        raise AssertionError("global candidate generation dropped a baseline pin or direct anchor")

    full_retrieval = {
        "candidates": candidates,
        "relationships": [],
        "omitted_count": 0,
        "warnings": [],
        "scorer": baseline.get("scorer", {}),
    }
    # Score once without links, then give each candidate its highest-scoring
    # static neighbor. This preserves BM25F's max-neighbor boost under its
    # 4,096-edge input bound even for repositories with a larger source graph.
    unlinked = evaluator_bm25.evaluate(index, task, diagnostics, full_retrieval)
    scoring_relationships = _score_preserving_relationships(index, unlinked["candidates"])
    scored = evaluator_bm25.evaluate(index, task, diagnostics, {
        **full_retrieval,
        "candidates": unlinked["candidates"],
        "relationships": scoring_relationships,
    })
    scored_by_id = {item["id"]: item for item in scored["candidates"]}

    # Preserve all pins and the anchors already admitted by baseline retrieval.
    # If pins alone exceed the cap, follow retrieve() and retain every pin.
    preserved_pins = sorted(pin_ids)
    preserved_anchors = [ident for ident in anchor_ids if ident in scored_by_id]
    preserved_named = sorted(
        (ident for ident in named_owner_ids if ident in scored_by_id and ident not in pin_ids and ident not in anchor_id_set),
        key=lambda ident: (
            -int(scored_by_id[ident].get("value", 0)),
            str(scored_by_id[ident].get("path", "")), ident,
        ),
    )
    preserved = list(dict.fromkeys([*preserved_pins, *preserved_anchors, *preserved_named]))
    target_count = max(cap, len(preserved))
    remaining = max(0, target_count - len(preserved))

    # Fill later slots in per-file ranked passes, with deterministic global
    # tie-breaking by value, path, and ID.
    by_path: dict[str, list[str]] = {}
    preserved_set = set(preserved)
    for ident, candidate in scored_by_id.items():
        if ident in preserved_set:
            continue
        by_path.setdefault(str(candidate.get("path", "")), []).append(ident)
    for path_ids in by_path.values():
        path_ids.sort(key=lambda ident: (-scored_by_id[ident].get("value", 0), ident))
    tail: list[str] = []
    depth = 0
    while len(tail) < remaining:
        round_ids = [
            path_ids[depth] for path_ids in by_path.values() if depth < len(path_ids)
        ]
        if not round_ids:
            break
        round_ids.sort(key=lambda ident: (
            -scored_by_id[ident].get("value", 0),
            str(scored_by_id[ident].get("path", "")), ident,
        ))
        tail.extend(round_ids)
        depth += 1

    selected_ids = [*preserved, *tail[:remaining]]
    final_candidates = [scored_by_id[ident] for ident in selected_ids]
    # Cost only the bounded output pool. Exact rendered cost never influences
    # BM25 scoring or the file-balanced top-128 rule.
    for candidate in final_candidates:
        candidate["cost"] = _exact_cost(candidate, counter)
    _add_overlap_conflicts(final_candidates)
    relationships = _static_relationships(index, final_candidates)
    selected_pool = {
        **scored,
        "candidates": final_candidates,
        "relationships": relationships,
        "omitted_count": max(0, len(scored_by_id) - len(final_candidates)),
        "warnings": list(scored.get("warnings", [])),
    }
    if len(preserved) > cap:
        selected_pool["warnings"].append(
            f"{len(preserved)} preserved pins/anchors exceed global pool cap {cap}"
        )
    selected_pool["global_retrieval"] = {
        "version": "contextfish.retrieval.global-bm25f-probe.v1",
        "pool_cap": cap,
        "actual_pool_size": len(final_candidates),
        "all_non_file_span_count": len(scored_by_id) - len(pin_ids),
        "preserved_pin_ids": preserved_pins,
        "preserved_direct_anchor_ids": preserved_anchors,
        "preserved_named_definition_ids": preserved_named,
        "named_definition_anchor_details": [named_owners[ident] for ident in preserved_named],
        "file_balancing": "descending BM25F value per path, one candidate per path per pass, then value/path/id",
        "full_scoring_set_sha256": _source_fingerprint(scored["candidates"]),
        "candidate_pool_sha256": pool_fingerprint(final_candidates),
        "relationships": len(relationships),
        "scoring_relationships": len(scoring_relationships),
        "scoring_relationship_policy": "one highest-base-BM25F-score trusted static neighbor per candidate before the 4096-edge scorer cap; final pool relationships are rebuilt from all surviving trusted static edges",
        "overlap_conflict_pairs": sum(len(item.get("conflicts", [])) for item in final_candidates) // 2,
        "scoring_and_pool_seconds": time.perf_counter() - started,
    }
    selected_pool["global_retrieval"]["all_scored_candidates"] = scored["candidates"]
    return selected_pool


def _ranked(candidates: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return sorted(candidates, key=lambda item: (-int(item.get("value", 0)), str(item.get("id", ""))))


def _pool_evidence(
    candidates: Sequence[Mapping[str, Any]], evidence: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    if not evidence:
        return {"requirement_count": 0, "matched_requirements": 0, "unweighted_recall": 0.0,
                "weighted_recall": 0.0, "matched_ids": [], "missed_ids": []}
    return evidence_metrics(candidates, evidence)


def _evidence_at_k(
    candidates: Sequence[Mapping[str, Any]], evidence: Sequence[Mapping[str, Any]], ks: Sequence[int],
) -> dict[str, Any]:
    ranked = _ranked(candidates)
    return {
        str(k): _pool_evidence(ranked[:k], evidence)["unweighted_recall"]
        for k in ks
    }


def _pack_greedy(
    candidates: Sequence[Mapping[str, Any]],
    relationships: Sequence[Mapping[str, Any]],
    budget: int,
    counter: TokenCounter,
) -> dict[str, Any]:
    """Run the same greedy selector and exact-render correction as packing.pack."""

    material = [deepcopy(item) for item in candidates]
    required = [item for item in material if item.get("mandatory")]
    if counter.count(render(required)) > budget:
        raise ValueError("mandatory snippets exceed the diagnostic pack budget")
    reserve = counter.count(HEADER)
    request_budget = max(0, budget - reserve)
    mandatory_cost = sum(int(item.get("cost", 0)) for item in required)
    if mandatory_cost > request_budget:
        for item in required:
            item["cost"] = max(1, counter.count(render_snippet(item)))
        mandatory_cost = sum(int(item.get("cost", 0)) for item in required)
        request_budget = max(request_budget, mandatory_cost)
    request = {
        "schema": "contextfish.select.v1",
        "selector": "greedy",
        "budget": request_budget,
        "candidates": material,
        "relationships": list(relationships),
        "limits": {"beam_width": 16, "max_nodes": 10000, "deadline_ms": 1000},
    }
    response = select(request)
    by_id = {item["id"]: item for item in material}
    chosen = [by_id[ident] for ident in response["selected"]]
    exact_tokens = counter.count(render(chosen))
    removed: list[str] = []
    while exact_tokens > budget:
        optional = [item for item in chosen if not item.get("mandatory")]
        if not optional:
            raise ValueError("exact rendered mandatory context exceeds diagnostic budget")
        victim = min(
            optional,
            key=lambda item: (
                (int(item.get("value", 0)) + 100 * len(item.get("covers", [])))
                / max(1, int(item.get("cost", 1))),
                str(item["id"]),
            ),
        )
        chosen.remove(victim)
        removed.append(victim["id"])
        exact_tokens = counter.count(render(chosen))
    return {
        "selected_ids": sorted(item["id"] for item in chosen),
        "selected_sources": [
            {
                "id": item["id"], "path": item.get("path"), "kind": item.get("kind"),
                "start_line": item.get("start_line"), "end_line": item.get("end_line"),
                "cost": item.get("cost"), "value": item.get("value"),
                "covers": list(item.get("covers", [])),
            }
            for item in sorted(chosen, key=lambda row: (
                str(row.get("path", "")), int(row.get("start_line", 1)), str(row.get("id", "")),
            ))
        ],
        "selected_count": len(chosen),
        "selected_candidate_cost": sum(int(item.get("cost", 0)) for item in chosen),
        "exact_rendered_tokens": exact_tokens,
        "budget": budget,
        "removed_for_exact_budget": removed,
        "selector_seconds": response.get("stats", {}).get("elapsed_seconds"),
    }


def _source_fingerprint(candidates: Sequence[Mapping[str, Any]]) -> str:
    rows = []
    for candidate in sorted(candidates, key=lambda item: str(item.get("id", ""))):
        rows.append({key: candidate.get(key) for key in (
            "id", "path", "start_line", "end_line", "text", "sha256", "kind",
            "symbols", "fallback", "partial", "window", "window_count", "role",
        ) if key in candidate})
    raw = json.dumps(rows, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    return _sha256(raw)


def _body_candidate(index: Mapping[str, Any], path: str, symbol: str) -> dict[str, Any]:
    pattern = re.compile(rf"(?<!{_SYMBOL_BOUNDARY})(?:async\s+)?def\s+{re.escape(symbol)}\s*\(")
    matches = []
    for candidate in index.get("snippets", []):
        if not isinstance(candidate, dict) or candidate.get("path") != path:
            continue
        if candidate.get("kind") in {"file", "signature", "include", "import"}:
            continue
        if candidate.get("partial") is True:
            continue
        if not pattern.search(str(candidate.get("text", ""))):
            continue
        # Prefer complete function/body spans over broad fallback windows.
        matches.append(candidate)
    if not matches:
        raise ValueError(f"could not identify a complete source body for {path}:{symbol}")
    matches.sort(key=lambda item: (
        0 if "function" in str(item.get("kind", "")).casefold() else 1,
        (int(item.get("end_line", 0)) - int(item.get("start_line", 0))),
        item["id"],
    ))
    return matches[0]


def _rank_for_id(candidates: Sequence[Mapping[str, Any]], ident: str) -> int | None:
    for rank, item in enumerate(_ranked(candidates), start=1):
        if item.get("id") == ident:
            return rank
    return None


def _real_candidate_report(
    case: Mapping[str, Any],
    index: dict[str, Any],
    baseline: dict[str, Any],
    fixed_bm25: dict[str, Any],
    global_pool: dict[str, Any],
    global_all_scored: Sequence[Mapping[str, Any]],
    counter: TokenCounter,
) -> dict[str, Any]:
    target = case["target"]
    body = _body_candidate(index, target["path"], target["symbol"])
    ident = body["id"]
    baseline_by_id = {item["id"]: item for item in baseline["candidates"]}
    fixed_by_id = {item["id"]: item for item in fixed_bm25["candidates"]}
    global_by_id = {item["id"]: item for item in global_pool["candidates"]}
    global_all_by_id = {item["id"]: item for item in global_all_scored}
    cost = _exact_cost(body, counter)

    arms = {}
    for label, pool, by_id in (
        ("baseline", baseline["candidates"], baseline_by_id),
        ("fixed_pool_bm25", fixed_bm25["candidates"], fixed_by_id),
        ("global_pool_bm25", global_pool["candidates"], global_by_id),
    ):
        candidate = by_id.get(ident)
        pack = _pack_greedy(pool, baseline["relationships"] if label != "global_pool_bm25"
                             else global_pool["relationships"], DEFAULT_BUDGET, counter)
        conflicts = candidate.get("conflicts", []) if candidate else []
        arms[label] = {
            "body_in_pool": candidate is not None,
            "rank_by_value_in_pool": _rank_for_id(pool, ident),
            "value": candidate.get("value") if candidate else None,
            "cost_exact_render_plus_reserve": candidate.get("cost", cost) if candidate else cost,
            "body_in_greedy_2000_pack": ident in set(pack["selected_ids"]),
            "pack": pack,
            "pool_sha256": pool_fingerprint(pool),
            "source_sha256": _source_fingerprint(pool),
            "conflicts": conflicts if candidate else None,
            "selected_conflicting_ids": sorted(set(conflicts) & set(pack["selected_ids"])) if candidate else [],
        }
    all_score_candidate = global_all_by_id.get(ident)
    arms["global_all_span_diagnostic"] = {
        "id": ident,
        "body_in_all_span_scoring_set": all_score_candidate is not None,
        "rank_by_value_all_spans": _rank_for_id(global_all_scored, ident),
        "value": all_score_candidate.get("value") if all_score_candidate else None,
        "cost_exact_render_plus_reserve": cost,
        "candidate_sha256": body.get("sha256"),
        "path": target["path"],
        "start_line": body.get("start_line"),
        "end_line": body.get("end_line"),
        "kind": body.get("kind"),
        "partial": body.get("partial"),
    }
    return {
        "id": case["id"],
        "target_body": arms["global_all_span_diagnostic"],
        "arms": arms,
    }


def _run_one(
    case: Mapping[str, Any],
    repo: Path,
    counter: TokenCounter,
    *,
    include_dev_evidence: bool,
) -> dict[str, Any]:
    index_started = time.perf_counter()
    index = build_index(repo, include_paths=list(case.get("pins", [])))
    index_seconds = time.perf_counter() - index_started
    baseline, baseline_seconds = _costed_baseline(
        index, str(case["task"]), str(case.get("diagnostics", "")),
        list(case.get("pins", [])), counter,
    )
    bm25_started = time.perf_counter()
    fixed_bm25 = evaluator_bm25.evaluate(
        index, str(case["task"]), str(case.get("diagnostics", "")), deepcopy(baseline),
    )
    fixed_bm25_seconds = time.perf_counter() - bm25_started
    global_pool = _global_bm25(
        index, str(case["task"]), str(case.get("diagnostics", "")), baseline, counter,
    )
    full_scored = global_pool["global_retrieval"]["all_scored_candidates"]

    record: dict[str, Any] = {
        "id": case["id"],
        "index": {
            "indexed_files": index.get("stats", {}).get("indexed_files"),
            "snippet_count": len(index.get("snippets", [])),
            "index_seconds": index_seconds,
        },
        "baseline": {
            "candidate_count": len(baseline["candidates"]),
            "omitted_count": baseline.get("omitted_count"),
            "pool_sha256": pool_fingerprint(baseline["candidates"]),
            "source_sha256": _source_fingerprint(baseline["candidates"]),
            "relationships": len(baseline.get("relationships", [])),
            "retrieval_and_cost_seconds": baseline_seconds,
        },
        "fixed_pool_bm25": {
            "candidate_count": len(fixed_bm25["candidates"]),
            "pool_sha256": pool_fingerprint(fixed_bm25["candidates"]),
            "source_sha256": _source_fingerprint(fixed_bm25["candidates"]),
            "relationships": len(fixed_bm25.get("relationships", [])),
            "evaluation_seconds": fixed_bm25_seconds,
        },
        "global_pool_bm25": {
            key: value for key, value in global_pool["global_retrieval"].items()
            if key != "all_scored_candidates"
        } | {
            "candidate_count": len(global_pool["candidates"]),
            "omitted_count": global_pool.get("omitted_count"),
            "source_sha256": _source_fingerprint(global_pool["candidates"]),
        },
        "runtime_comparison": {
            "baseline_retrieve_plus_exact_cost_seconds": baseline_seconds,
            "fixed_pool_bm25_evaluator_seconds": fixed_bm25_seconds,
            "global_bm25_retrieve_score_cap_seconds": global_pool["global_retrieval"]["scoring_and_pool_seconds"],
            "global_over_baseline_ratio": (
                global_pool["global_retrieval"]["scoring_and_pool_seconds"] / baseline_seconds
                if baseline_seconds > 0 else None
            ),
            "index_seconds_excluded": index_seconds,
        },
    }
    if isinstance(case.get("target"), dict):
        record["public_target_body_diagnostic_only"] = _real_candidate_report(
            case, index, baseline, fixed_bm25, global_pool, full_scored, counter,
        )
    if include_dev_evidence:
        evidence = case.get("evidence", [])
        all_nonfiles = [item for item in index["snippets"] if item.get("kind") != "file"]
        baseline_ranked = _ranked(baseline["candidates"])
        fixed_ranked = _ranked(fixed_bm25["candidates"])
        global_ranked = _ranked(global_pool["candidates"])
        all_scored_ranked = _ranked(full_scored)
        record["development_evidence_diagnostic_only"] = {
            "full_non_file_index_availability": _pool_evidence(all_nonfiles, evidence),
            "baseline_fixed_pool_availability": _pool_evidence(baseline["candidates"], evidence),
            "fixed_pool_bm25_availability": _pool_evidence(fixed_bm25["candidates"], evidence),
            "global_pool_availability": _pool_evidence(global_pool["candidates"], evidence),
            "ranked_recall_at_k": {
                "baseline": _evidence_at_k(baseline_ranked, evidence, (10, 25, 50, 128)),
                "fixed_pool_bm25": _evidence_at_k(fixed_ranked, evidence, (10, 25, 50, 128)),
                "global_pool_bm25": _evidence_at_k(global_ranked, evidence, (10, 25, 50, 128)),
                "global_all_span_bm25_pre_cap": _evidence_at_k(all_scored_ranked, evidence, (10, 25, 50, 128)),
            },
        }
    return record


def _load_dev_cases(path: Path) -> list[dict[str, Any]]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("split") != "development" or document.get("status") != "development-training":
        raise ValueError("dev fixture file must be the explicitly unsealed development-training split")
    if document.get("generated_not_real_heldout") is True:
        # Keep the synthetic label explicit; this probe does not treat cases as
        # independent natural-language benchmark examples.
        pass
    result = []
    for case in document.get("cases", []):
        if not isinstance(case, dict) or case.get("split") != "development":
            raise ValueError("unexpected non-development fixture in diagnostic file")
        result.append(case)
    if not result:
        raise ValueError("development fixture file contains no cases")
    return result


def _public_real_cases(manifest_root: Path, base_root: Path) -> list[dict[str, Any]]:
    specs = (
        ("more-itertools-1304.json", "more-790", "ichunked", "more_itertools/more.py"),
        ("requests-1963.native.json", "requests-1963-110", "resolve_redirects", "requests/sessions.py"),
        ("requests-2317.native.json", "requests-2317-091", "request", "requests/sessions.py"),
    )
    cases = []
    for manifest_name, directory, symbol, path in specs:
        manifest = json.loads((manifest_root / manifest_name).read_text(encoding="utf-8"))
        task = manifest["tasks"][0]
        base_commit = task.get("base_commit")
        if not isinstance(base_commit, str) or len(base_commit) != 40:
            raise ValueError(f"{manifest_name} has no full pinned base commit")
        cases.append({
            "id": task["id"],
            "task": task["task"],
            "diagnostics": str(task.get("diagnostics", "")),
            "pins": list(task.get("pins", [])),
            "repo_path": str((base_root / directory).resolve()),
            "base_commit": base_commit,
            "target": {"path": path, "symbol": symbol},
            "manifest": manifest_name,
            "source_issue": manifest.get("source_issue"),
        })
    return cases


def _verify_local_index_matches_bare_commit(repo: Path, bare: Path, commit: str) -> dict[str, Any]:
    """Verify staged snapshot tree and worktree against the public base commit."""

    local = subprocess.run(
        ["git", "-C", str(repo), "ls-files", "--stage", "-z"],
        check=True, capture_output=True,
    ).stdout
    expected = subprocess.run(
        ["git", f"--git-dir={bare}", "ls-tree", "-r", "-z", commit],
        check=True, capture_output=True,
    ).stdout

    def parse_index(raw: bytes) -> dict[str, tuple[str, str]]:
        result = {}
        for record in raw.split(b"\0"):
            if not record:
                continue
            header, rel = record.split(b"\t", 1)
            mode, oid, stage = header.decode("ascii").split()
            if stage != "0":
                raise ValueError(f"unmerged index entry in frozen source {repo}")
            result[rel.decode("utf-8")] = (mode, oid)
        return result

    def parse_tree(raw: bytes) -> dict[str, tuple[str, str]]:
        result = {}
        for record in raw.split(b"\0"):
            if not record:
                continue
            header, rel = record.split(b"\t", 1)
            mode, kind, oid = header.decode("ascii").split()
            if kind == "blob":
                result[rel.decode("utf-8")] = (mode, oid)
        return result

    index_tree = parse_index(local)
    commit_tree = parse_tree(expected)
    if index_tree != commit_tree:
        missing = sorted(set(commit_tree) - set(index_tree))[:3]
        extra = sorted(set(index_tree) - set(commit_tree))[:3]
        changed = sorted(path for path in set(index_tree) & set(commit_tree)
                         if index_tree[path] != commit_tree[path])[:3]
        raise ValueError(f"frozen snapshot mismatch for {repo}: missing={missing}, extra={extra}, changed={changed}")
    diff = subprocess.run(
        ["git", "-C", str(repo), "diff", "--quiet", "--"], check=False,
    )
    if diff.returncode != 0:
        raise ValueError(f"working tree differs from frozen staged source at {repo}")
    return {"commit": commit, "tree_entries": len(commit_tree), "verified": True}


def run(args: argparse.Namespace) -> dict[str, Any]:
    counter = TokenCounter()
    dev_cases = _load_dev_cases(args.dev_fixtures)
    dev_records = []
    for case in dev_cases:
        repo = Path(case["repo_path"])
        dev_records.append(_run_one(case, repo, counter, include_dev_evidence=True))

    bare_map = {
        "more-790": args.real_base_root / "more-itertools.git",
        "requests-1963-110": args.real_base_root / "requests.git",
        "requests-2317-091": args.real_base_root / "requests.git",
    }
    real_cases = _public_real_cases(args.manifest_root, args.real_base_root)
    real_records = []
    for case in real_cases:
        repo = Path(case["repo_path"])
        bare = bare_map[repo.name]
        verified = _verify_local_index_matches_bare_commit(repo, bare, case["base_commit"])
        record = _run_one(case, repo, counter, include_dev_evidence=False)
        record["frozen_source_verification"] = verified
        record["source_issue"] = case.get("source_issue")
        record["manifest"] = case.get("manifest")
        real_records.append(record)

    return {
        "schema": "contextfish.bm25-global-probe.v1",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "development_data_notice": "12 synthetic development-training cases; evidence read only for post-ranking diagnosis; not independent gold or real heldout data",
        "real_task_notice": "three public issue descriptions on exact pinned base trees; body symbols are diagnostic targets only and never affect candidate construction or scoring",
        "method": {
            "fixed_pool_treatment": "baseline retrieve() pool, then frozen evaluator_bm25.evaluate()",
            "global_pool_treatment": "all non-file index spans plus baseline pins, direct anchors, and rare query-mentioned definition owners; existing frozen BM25F scoring; deterministic file-balanced cap 128 after preservation; each candidate's highest-base-score trusted static neighbor is retained for the scorer's 4096-edge bound; final trusted static relations and overlap conflicts are rebuilt after capping",
            "cost": "max(1, exact TokenCounter.count(render_snippet(candidate)) + 2)",
            "pool_cap": POOL_CAP,
            "relationship_cap": RELATIONSHIP_CAP,
            "selector": "greedy",
            "diagnostic_pack_budget": DEFAULT_BUDGET,
            "labels_at_inference": False,
        },
        "development": dev_records,
        "public_real_tasks": real_records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-fixtures", type=Path, default=DEFAULT_DEV_FIXTURES)
    parser.add_argument("--real-base-root", type=Path, default=DEFAULT_REAL_BASE_ROOT)
    parser.add_argument("--manifest-root", type=Path, default=ROOT / "bench/manifests")
    parser.add_argument("--output", type=Path, help="write JSON report to this path instead of stdout")
    args = parser.parse_args()
    report = run(args)
    serialized = json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    if args.output:
        if args.output.exists():
            raise FileExistsError(args.output)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized, encoding="utf-8")
        print(f"wrote {args.output}")
    else:
        print(serialized, end="")


if __name__ == "__main__":
    main()
