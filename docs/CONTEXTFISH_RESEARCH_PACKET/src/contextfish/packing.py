"""Retrieve, select, and validate a real source pack."""
import hashlib
import json
import time

from .core import select
from .indexer import build_index
from .retrieval import retrieve
from .rendering import HEADER, render, render_snippet, verify_sources
from .tokenizer import TokenCounter
from .evaluation import EVALUATORS, evaluate, pool_fingerprint


def pack(repo, task, budget, selector="greedy", diagnostics="", pins=None,
         tokenizer_profile=None, limits=None, evaluator="baseline", retriever="baseline"):
    if not isinstance(budget, int) or budget < 1:
        raise ValueError("budget must be a positive integer")
    if selector not in {"rank", "greedy", "beam", "stockfish", "chess-material", "stockfish-blind"}:
        raise ValueError("selector must be rank, greedy, beam, stockfish, chess-material, or stockfish-blind")
    if evaluator not in EVALUATORS:
        raise ValueError(f"unknown evaluator {evaluator!r}")
    if retriever not in {"baseline", "bm25-global"}:
        raise ValueError(f"unknown retriever {retriever!r}")
    counter = TokenCounter(tokenizer_profile)
    started = time.monotonic()
    for retry in range(2):
        index_started = time.monotonic()
        index = build_index(repo, include_paths=pins or [])
        index_seconds = time.monotonic() - index_started
        retrieval_started = time.monotonic()
        retrieved = retrieve(index, task, diagnostics, pins or [])
        candidates = retrieved["candidates"]
        required = [c for c in candidates if c.get("mandatory")]
        minimum = counter.count(render(required))
        if minimum > budget:
            raise ValueError(f"budget {budget} cannot fit mandatory material; minimum required is {minimum} tokens")
        if retriever == "bm25-global":
            from .retrieval_global import retrieve_global
            retrieved = retrieve_global(index, task, diagnostics, pins or [], counter,
                                        baseline=retrieved)
            candidates = retrieved["candidates"]
        retrieval_seconds = time.monotonic() - retrieval_started
        # Local blocks plus a small per-block reserve are conservative; complete
        # rendered text is still independently validated below.
        for c in candidates:
            c["cost"] = max(1, counter.count(render_snippet(c)) + 2)
        retrieved["context_budget"] = max(0, budget - counter.count(HEADER)
                                          - sum(c["cost"] for c in candidates if c.get("mandatory")))
        evaluation_started = time.monotonic()
        retrieved = evaluate(evaluator, index, task, diagnostics, retrieved)
        evaluation_seconds = time.monotonic() - evaluation_started
        candidates = retrieved["candidates"]
        required = [c for c in candidates if c.get("mandatory")]
        reserve = counter.count(HEADER)
        request = {"schema": "contextfish.select.v1", "selector": selector,
                   "budget": max(0, budget - reserve), "candidates": candidates,
                   "relationships": retrieved.get("relationships", []),
                   "limits": limits or {"beam_width": 16, "max_nodes": 10000, "deadline_ms": 1000}}
        # Pins use the exact combined count. Their tiny boundary reserve must
        # never cause a false 'minimum budget' failure.
        mandatory_cost = sum(c["cost"] for c in required)
        if mandatory_cost > request["budget"]:
            for c in required:
                c["cost"] = max(1, counter.count(render_snippet(c)))
            mandatory_cost = sum(c["cost"] for c in required)
            request["budget"] = max(request["budget"], mandatory_cost)
        selection_started = time.monotonic()
        response = select(request)
        selection_seconds = time.monotonic() - selection_started
        by_id = {c["id"]: c for c in candidates}
        chosen = [by_id[i] for i in response["selected"]]
        text = render(chosen)
        tokens = counter.count(text)
        removed = []
        while tokens > budget:
            optional = [c for c in chosen if not c.get("mandatory")]
            if not optional:
                raise ValueError(f"mandatory rendered context needs {tokens} tokens, budget is {budget}")
            victim = min(optional, key=lambda c: ((c.get("value", 0) + 100 * len(c.get("covers", []))) / c["cost"], c["id"]))
            chosen.remove(victim)
            removed.append(victim["id"])
            text = render(chosen)
            tokens = counter.count(text)
        try:
            verify_sources(index["repo"], chosen)
        except ValueError as exc:
            if "stale source" in str(exc) and retry == 0:
                continue
            raise
        if removed:
            # Re-score only the retained set without allowing removed material
            # back into the result. IDs in constraints must remain valid.
            ids = {c["id"] for c in chosen}
            rescored = [{**c, "mandatory": True, "conflicts": [i for i in c.get("conflicts", []) if i in ids]} for c in chosen]
            rescore = select({**request, "selector": "greedy", "budget": sum(c["cost"] for c in chosen), "candidates": rescored,
                              "relationships": [r for r in request["relationships"] if r["a"] in ids and r["b"] in ids]})
            response = {**response, "score": rescore["score"], "cost": rescore["cost"]}
        problem = {**request, "candidates": [{k: c.get(k, [] if k in {"covers", "conflicts"} else False)
                                             for k in ("id", "cost", "value", "covers", "mandatory", "conflicts")}
                                            for c in candidates]}
        problem_sha = hashlib.sha256(json.dumps(problem, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        # Selector-independent fingerprint for controlled comparisons. The
        # evaluator, candidates, constraints and budget must be identical;
        # search limits and the choice of algorithm are treatment variables.
        candidate_problem = {k: v for k, v in problem.items() if k not in {"selector", "limits"}}
        candidate_problem_sha = hashlib.sha256(json.dumps(candidate_problem, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        return {"schema": "contextfish.pack.v1", "text": text, "tokens": tokens,
                "budget": budget, "tokenizer": counter.profile, "selector": selector,
                "retrieval_policy": retrieved.get("retrieval_policy", {"name": "baseline", "version": "contextfish.retrieval.v2"}),
                "scorer": {**retrieved.get("scorer", {"version": "contextfish.transparent.v1"}),
                           "coverage_value": 100, "relationship_endpoint_cap": 500},
                "selection_problem": problem, "selection_problem_sha256": problem_sha,
                "candidate_problem_sha256": candidate_problem_sha,
                "candidate_pool_sha256": pool_fingerprint(candidates),
                "evaluator": retrieved.get("evaluator", {"name": "baseline", "version": retrieved.get("scorer", {}).get("version"), "fixed_pool": True}),
                "score": response["score"], "selected": sorted(chosen, key=lambda c: (c["path"], c["start_line"])),
                "stats": {"index_seconds": index_seconds, "retrieval_seconds": retrieval_seconds,
                          "evaluation_seconds": evaluation_seconds, "selection_seconds": selection_seconds,
                          "total_seconds": time.monotonic() - started, "candidate_count": len(candidates),
                          "omitted_candidates": retrieved.get("omitted_count", 0), "removed_for_budget": removed,
                          "source_retries": retry, "index": index.get("stats", {}), "search": response.get("stats", {})},
                "warnings": list(dict.fromkeys(index.get("warnings", []) + retrieved.get("warnings", [])))}
    raise ValueError("sources changed during packing")
