"""Fixed-pool greedy-pack DEV screen for the semantic evaluator.

Only the explicitly approved fresh-specs and round2-specs development cases
are materialized. This follows the spans experiment's exact tokenizer,
conservative snippet costs, greedy selector, and 0.70/1.00/1.35 budget scales.
It does not access confirmation specs or coding-agent outcomes.
"""

from __future__ import annotations

from copy import deepcopy
import argparse
from collections import defaultdict
import hashlib
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bench.evaluator_fixtures import materialize_split  # noqa: E402
from bench.selection_quality import evidence_metrics  # noqa: E402
from contextfish.core import select  # noqa: E402
from contextfish.evaluation import _validate  # noqa: E402
from contextfish.evaluator_focus import evaluate as evaluate_focus  # noqa: E402
from contextfish.evaluator_structure import evaluate as evaluate_structure  # noqa: E402
from contextfish.indexer import build_index  # noqa: E402
from contextfish.rendering import HEADER, render, render_snippet  # noqa: E402
from contextfish.retrieval import retrieve  # noqa: E402
from contextfish.tokenizer import TokenCounter  # noqa: E402
import evaluator as semantic  # noqa: E402
from evaluator_variants import (  # noqa: E402
    evaluate_msmarco_n05,
    evaluate_staqc_n00,
    evaluate_staqc_n05,
)


DEV_ROOT = ROOT / "docs/evidence/evaluator-loop"
SPEC_DIRS = (DEV_ROOT / "fresh-specs", DEV_ROOT / "round2-specs")
BUDGET_SCALES = (0.70, 1.00, 1.35)
BASE_TREATMENTS = ("baseline", "structure", "focus")
TREATMENTS = (*BASE_TREATMENTS, "semantic")
PROPOSAL_TREATMENTS = (*BASE_TREATMENTS, "staqc_n00", "staqc_n05", "msmarco_n05")
MODEL_DIRS = {
    "staqc_n05": "/tmp/contextfish-semantic-v3/model",
    "msmarco_n05": "/tmp/contextfish-semantic-v3/model-msmarco",
}


def _canonical_sha256(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _negative_hit(selected: Sequence[Mapping[str, Any]], requirements: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    import re

    checked = []
    for requirement in requirements:
        matches = [item for item in selected if item.get("path") == requirement.get("path")]
        text = "\n".join(str(item.get("text", "")) for item in matches)
        symbols = requirement.get("symbols") or []
        literals = requirement.get("literals") or []
        matched = bool(symbols or literals) and all(
            re.search(rf"(?<![A-Za-z_0-9]){re.escape(symbol)}(?![A-Za-z_0-9])", text) is not None
            for symbol in symbols
        ) and all(literal in text for literal in literals)
        checked.append({"id": requirement.get("id"), "matched": matched,
                        "weight": requirement.get("weight", 1)})
    count = sum(bool(item["matched"]) for item in checked)
    return {"matched_count": count, "requirement_count": len(checked),
            "hit_rate": count / len(checked) if checked else 0.0,
            "matched_ids": [item["id"] for item in checked if item["matched"]],
            "requirements": checked}


def _fixed_candidates(candidates: Sequence[Mapping[str, Any]], budget: int, counter: TokenCounter) -> list[dict[str, Any]]:
    fixed = [dict(item) for item in candidates]
    for item in fixed:
        item["cost"] = max(1, counter.count(render_snippet(item)) + 2)
    mandatory = [item for item in fixed if item.get("mandatory")]
    selector_budget = max(0, budget - counter.count(HEADER))
    if sum(item["cost"] for item in mandatory) > selector_budget:
        for item in mandatory:
            item["cost"] = max(1, counter.count(render_snippet(item)))
    return fixed


def _protected(items: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [{key: value for key, value in item.items() if key not in {"value", "covers", "reasons"}}
            for item in items]


def _budgeted_select(pool: Sequence[Mapping[str, Any]], relationships: Sequence[Mapping[str, Any]],
                     budget: int, counter: TokenCounter) -> tuple[list[dict[str, Any]], float]:
    request = {"schema": "contextfish.select.v1", "selector": "greedy",
               "budget": max(0, budget - counter.count(HEADER)),
               "candidates": list(pool), "relationships": list(relationships),
               "limits": {"beam_width": 16, "max_nodes": 10000, "deadline_ms": 1000}}
    mandatory = [dict(item) for item in pool if item.get("mandatory")]
    if counter.count(render(mandatory)) > budget:
        return mandatory, 0.0
    started = time.perf_counter()
    selected = select(request)
    elapsed = time.perf_counter() - started
    by_id = {item["id"]: item for item in pool}
    chosen = [dict(by_id[ident]) for ident in selected["selected"]]
    while counter.count(render(chosen)) > budget:
        optional = [item for item in chosen if not item.get("mandatory")]
        if not optional:
            raise ValueError("mandatory context exceeds the selected budget")
        victim = min(optional, key=lambda item: (
            (int(item.get("value", 0)) + 100 * len(item.get("covers", []))) / max(1, int(item["cost"])),
            item["id"],
        ))
        chosen.remove(victim)
    return chosen, elapsed


def _case(task: Mapping[str, Any], counter: TokenCounter, proposals: bool = False) -> dict[str, Any]:
    repo = Path(task["repo_path"])
    index = build_index(repo)
    retrieved = retrieve(index, task["task"], task.get("diagnostics", ""), task.get("pins", []))
    source_pool = _fixed_candidates(retrieved["candidates"], int(task["budget"]), counter)
    fixed = deepcopy(retrieved)
    fixed["candidates"] = source_pool
    mandatory_cost = sum(int(item["cost"]) for item in source_pool if item.get("mandatory"))
    source_ids = [item["id"] for item in source_pool]
    protected = _protected(source_pool)
    source_costs = {item["id"]: item["cost"] for item in source_pool}
    source_pins = {item["id"]: item.get("mandatory") for item in source_pool}
    source_conflicts = {item["id"]: item.get("conflicts") for item in source_pool}
    treatment_rows: dict[str, Any] = {}
    active_treatments = PROPOSAL_TREATMENTS if proposals else TREATMENTS
    semantic_names = ({"staqc_n00", "staqc_n05", "msmarco_n05"} if proposals else {"semantic"})
    semantic_functions = {"semantic": semantic.evaluate,
                          "staqc_n00": evaluate_staqc_n00,
                          "staqc_n05": evaluate_staqc_n05,
                          "msmarco_n05": evaluate_msmarco_n05}
    semantic_cache: dict[str, tuple[dict[str, Any], float]] = {}
    for treatment in semantic_names:
        function = semantic_functions[treatment]
        old_model_dir = os.environ.get("CONTEXTFISH_SEMANTIC_MODEL_DIR")
        if treatment in MODEL_DIRS:
            os.environ["CONTEXTFISH_SEMANTIC_MODEL_DIR"] = MODEL_DIRS[treatment]
        try:
            start = time.perf_counter()
            judged = function(index, task["task"], task.get("diagnostics", ""), deepcopy(fixed))
            semantic_cache[treatment] = (judged, time.perf_counter() - start)
        finally:
            if treatment in MODEL_DIRS:
                if old_model_dir is None:
                    os.environ.pop("CONTEXTFISH_SEMANTIC_MODEL_DIR", None)
                else:
                    os.environ["CONTEXTFISH_SEMANTIC_MODEL_DIR"] = old_model_dir

    for scale in BUDGET_SCALES:
        budget = max(1, int(round(int(task["budget"]) * scale)))
        budgeted = deepcopy(fixed)
        budgeted["context_budget"] = max(0, budget - counter.count(HEADER) - mandatory_cost)
        for treatment in active_treatments:
            if treatment == "baseline":
                judged, eval_seconds = deepcopy(budgeted), 0.0
            elif treatment in semantic_names:
                cached, eval_seconds = semantic_cache[treatment]
                judged = deepcopy(cached)
                judged["context_budget"] = budgeted.get("context_budget")
            else:
                function = {"structure": evaluate_structure, "focus": evaluate_focus,
                            }[treatment]
                start = time.perf_counter()
                judged = function(index, task["task"], task.get("diagnostics", ""), deepcopy(budgeted))
                eval_seconds = time.perf_counter() - start
            judged = _validate(budgeted, judged)
            pool = judged["candidates"]
            if [item["id"] for item in pool] != source_ids:
                raise AssertionError(f"{treatment} changed candidate IDs/order in {task['id']}")
            if _protected(pool) != protected:
                raise AssertionError(f"{treatment} changed protected pool fields in {task['id']}")
            for item in pool:
                ident = item["id"]
                if (item.get("cost") != source_costs[ident]
                    or item.get("mandatory") != source_pins[ident]
                    or item.get("conflicts") != source_conflicts[ident]):
                    raise AssertionError(f"{treatment} changed cost/pin/conflict in {task['id']}:{ident}")

            chosen, selection_seconds = _budgeted_select(
                pool, judged.get("relationships", []), budget, counter,
            )
            positive = evidence_metrics(chosen, task.get("evidence", []))
            negative = _negative_hit(chosen, task.get("negative_evidence", []))
            key = f"{treatment}@{scale:.2f}"
            pool_projection = [{k: item.get(k) for k in (
                "id", "path", "start_line", "end_line", "text", "sha256", "kind",
                "cost", "mandatory", "conflicts",
            )} for item in pool]
            treatment_rows[key] = {
                "budget": budget,
                "tokens": counter.count(render(chosen)),
                "selected_ids": [item["id"] for item in chosen],
                "candidate_count": len(pool),
                "candidate_pool_sha256": _canonical_sha256(pool_projection),
                "evidence": positive,
                "negative_evidence": negative,
                "evaluation_seconds": eval_seconds,
                "selection_seconds": selection_seconds,
                "scorer_version": judged.get("scorer", {}).get("version", treatment),
                "semantic_latency_seconds": judged.get("scorer", {}).get("latency_seconds")
                    if treatment in {"semantic", "staqc_n05", "msmarco_n05"} else None,
            }
        active_treatments = PROPOSAL_TREATMENTS if proposals else TREATMENTS
        if len({treatment_rows[f"{name}@{scale:.2f}"]["candidate_pool_sha256"] for name in active_treatments}) != 1:
            raise AssertionError(f"candidate-pool fingerprint diverged in {task['id']} at {scale}")

    return {"case_id": task["id"], "suite": task.get("split"), "archetype": task.get("archetype"),
            "requested_budget": task["budget"], "candidate_count": len(source_pool),
            "retrieved_context_budget": fixed.get("context_budget"), "treatments": treatment_rows}


def _aggregate(rows: Sequence[Mapping[str, Any]], suite: str, scale: float, treatment: str) -> dict[str, Any]:
    records = [row["treatments"][f"{treatment}@{scale:.2f}"] for row in rows if row["suite"] == suite]
    positive = [item["evidence"] for item in records]
    negative = [item["negative_evidence"] for item in records]
    total_req = sum(item["requirement_count"] for item in positive)
    hit_req = sum(item["matched_requirements"] for item in positive)
    weighted_hit = sum(sum(req["weight"] for req in item["requirements"] if req["matched"]) for item in positive)
    weighted_total = sum(sum(req["weight"] for req in item["requirements"]) for item in positive)
    negative_hits = sum(item["matched_count"] for item in negative)
    negative_total = sum(item["requirement_count"] for item in negative)
    return {
        "case_count": len(records),
        "positive_recall": hit_req / total_req if total_req else 0.0,
        "positive_weighted_recall": weighted_hit / weighted_total if weighted_total else 0.0,
        "negative_hit_rate": negative_hits / negative_total if negative_total else 0.0,
        "negative_hit_count": negative_hits,
        "negative_requirement_count": negative_total,
        "mean_context_tokens": statistics.mean(item["tokens"] for item in records),
        "median_context_tokens": statistics.median(item["tokens"] for item in records),
        "mean_evaluator_ms": 1000 * statistics.mean(item["evaluation_seconds"] for item in records),
        "median_evaluator_ms": 1000 * statistics.median(item["evaluation_seconds"] for item in records),
        "mean_selector_ms": 1000 * statistics.mean(item["selection_seconds"] for item in records),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--proposals", action="store_true",
                        help="screen the DEV-grid StaQC 0.05 and MS MARCO 0.05 candidates")
    args = parser.parse_args()
    counter = TokenCounter()
    case_rows = []
    specs = []
    for spec_dir in SPEC_DIRS:
        with tempfile.TemporaryDirectory(prefix="contextfish-semantic-pack-dev-") as temp:
            tasks = materialize_split("development", temp, spec_dir=spec_dir)
            specs.append({"spec_dir": str(spec_dir.relative_to(ROOT)),
                          "spec_sha256": hashlib.sha256((spec_dir / "development.cases.json").read_bytes()).hexdigest(),
                          "case_ids": [item["id"] for item in tasks]})
            for task in tasks:
                row = _case(task, counter, proposals=args.proposals)
                row["suite"] = spec_dir.name
                case_rows.append(row)

    aggregates = {}
    for suite in ("fresh-specs", "round2-specs"):
        for scale in BUDGET_SCALES:
            for treatment in (PROPOSAL_TREATMENTS if args.proposals else TREATMENTS):
                aggregates[f"{suite}/{treatment}@{scale:.2f}"] = _aggregate(case_rows, suite, scale, treatment)
    report = {
        "schema": "contextfish.semantic-v3-pack-dev-screen.v1",
        "status": "generated-development-only; not real heldout; not coding-agent evidence",
        "specs": specs,
        "selector": "greedy, exact Contextfish core selector; cost=rendered snippet tokens + 2; post-select render-budget check",
        "budget_scales": list(BUDGET_SCALES),
        "treatments": list(PROPOSAL_TREATMENTS if args.proposals else TREATMENTS),
        "metric": "selected source evidence weighted recall and explicit negative hit-rate; pack token counts; no claimed token savings",
        "aggregate": aggregates,
        "cases": case_rows,
    }
    target_name = "proposal-pack-dev-screen-results.json" if args.proposals else "pack-dev-screen-results.json"
    target = Path(__file__).resolve().parent / target_name
    target.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(target), "aggregate": aggregates}, indent=2))


if __name__ == "__main__":
    main()
