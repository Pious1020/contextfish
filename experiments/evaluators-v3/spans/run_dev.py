#!/usr/bin/env python3
"""Reproduce fixed-pool, generated-development span-evaluator screens.

This runner reads only the two explicitly allowed `development.cases.json`
files. It does not load confirmation rosters or run coding models. Generated
repositories, tokenizer outputs, and reports remain under this experiment
directory.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import importlib
import json
from pathlib import Path
import shutil
import statistics
import sys
import tempfile
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from contextfish.core import select  # noqa: E402
from contextfish.evaluation import _validate  # noqa: E402
from contextfish.evaluator_focus import evaluate as evaluate_focus  # noqa: E402
from contextfish.evaluator_structure import evaluate as evaluate_structure  # noqa: E402
from contextfish.indexer import build_index  # noqa: E402
from contextfish.rendering import HEADER, render, render_snippet  # noqa: E402
from contextfish.retrieval import retrieve  # noqa: E402
from contextfish.tokenizer import TokenCounter  # noqa: E402
from bench.evaluator_fixtures import materialize_case  # noqa: E402
from bench.selection_quality import evidence_metrics  # noqa: E402

sys.path.insert(0, str(HERE))
from evaluator_spans import EVALUATOR_VERSION, evaluate as evaluate_spans  # noqa: E402


SPEC_PATHS = (
    ROOT / "docs/evidence/evaluator-loop/fresh-specs/development.cases.json",
    ROOT / "docs/evidence/evaluator-loop/round2-specs/development.cases.json",
)
TREATMENTS = ("baseline", "structure", "focus", "spans")
BUDGET_SCALES = (0.70, 1.00, 1.35)
REPORT_SCHEMA = "contextfish.spans-dev-screen.v1"


def _load_development(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("split") != "development":
        raise ValueError(f"not an allowed development specification: {path}")
    if data.get("generated_not_real_heldout") is not True:
        raise ValueError(f"development source lacks generated-data label: {path}")
    if not isinstance(data.get("cases"), list) or not data["cases"]:
        raise ValueError(f"development specification has no cases: {path}")
    return data


def _treat(evaluator: str, index: dict[str, Any], task: str, diagnostics: str,
           retrieved: dict[str, Any]) -> tuple[dict[str, Any], float]:
    if evaluator == "baseline":
        return retrieved, 0.0
    function = {
        "structure": evaluate_structure,
        "focus": evaluate_focus,
        "spans": evaluate_spans,
    }[evaluator]
    start = time.perf_counter()
    output = function(index, task, diagnostics, retrieved)
    return output, time.perf_counter() - start


def _negative_hit(selected: list[dict[str, Any]], requirements: list[dict[str, Any]]) -> dict[str, Any]:
    # Same independent predicate semantics as positive evidence: path alone
    # never counts, and every declared symbol/literal must be present.
    checked = []
    for req in requirements:
        matches = [item for item in selected if item.get("path") == req.get("path")]
        text = "\n".join(item.get("text", "") for item in matches)
        symbols = req.get("symbols") or []
        literals = req.get("literals") or []
        matched = bool(symbols or literals) and all(
            _has_symbol(text, symbol) for symbol in symbols
        ) and all(literal in text for literal in literals)
        checked.append({"id": req.get("id"), "matched": matched, "weight": req.get("weight", 1)})
    count = sum(bool(item["matched"]) for item in checked)
    return {
        "matched_count": count,
        "requirement_count": len(checked),
        "hit_rate": count / len(checked) if checked else 0.0,
        "matched_ids": [item["id"] for item in checked if item["matched"]],
        "requirements": checked,
    }


def _has_symbol(text: str, symbol: str) -> bool:
    import re
    return re.search(rf"(?<![A-Za-z_0-9]){re.escape(symbol)}(?![A-Za-z_0-9])", text) is not None


def _relation_metrics(selected: list[dict[str, Any]], pool: list[dict[str, Any]],
                      relationships: list[dict[str, Any]], pairs: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not pairs:
        return None
    selected_ids = {item["id"] for item in selected}
    by_endpoint: dict[tuple[str, str], set[str]] = defaultdict(set)
    for item in pool:
        for name in item.get("defined_symbols", []) if isinstance(item.get("defined_symbols"), list) else []:
            by_endpoint[(str(item.get("path", "")), name)].add(item["id"])
    checked = []
    for pair in pairs:
        left = by_endpoint.get((pair["a"]["path"], pair["a"]["symbol"]), set())
        right = by_endpoint.get((pair["b"]["path"], pair["b"]["symbol"]), set())
        present = any(
            edge.get("kind") == pair.get("kind")
            and ((edge.get("a") in left and edge.get("b") in right)
                 or (edge.get("b") in left and edge.get("a") in right))
            for edge in relationships if isinstance(edge, dict)
        )
        both_selected = bool(left & selected_ids) and bool(right & selected_ids)
        checked.append({
            "id": pair.get("id"),
            "edge_present": present,
            "both_endpoints_selected": both_selected,
            "matched": present and both_selected,
        })
    matched = sum(bool(item["matched"]) for item in checked)
    return {
        "requirement_count": len(checked),
        "matched_count": matched,
        "recall": matched / len(checked),
        "requirements": checked,
    }


def _canonical_sha256(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def run_screen(output_path: Path, fixture_parent: Path | None = None) -> dict[str, Any]:
    cases: list[tuple[str, dict[str, Any]]] = []
    for path in SPEC_PATHS:
        spec = _load_development(path)
        cases.extend((path.parent.name, case) for case in spec["cases"])

    artifact_root = fixture_parent or HERE / "artifacts" / "generated-development"
    artifact_root.mkdir(parents=True, exist_ok=True)
    tokenizer = TokenCounter()
    rows: list[dict[str, Any]] = []
    selector_total_seconds: list[float] = []

    with tempfile.TemporaryDirectory(prefix="span-screen-", dir=artifact_root) as temp_name:
        temp_root = Path(temp_name)
        for suite, case in cases:
            repo = temp_root / case["id"]
            materialized = materialize_case(case, repo)
            index = build_index(repo)
            retrieved = retrieve(index, case["task"], case.get("diagnostics", ""), case.get("pins", []))
            for candidate in retrieved["candidates"]:
                candidate["cost"] = max(1, tokenizer.count(render_snippet(candidate)) + 2)
            mandatory_cost = sum(item["cost"] for item in retrieved["candidates"] if item.get("mandatory"))
            retrieved["context_budget"] = max(
                0, case["budget"] - tokenizer.count(HEADER) - mandatory_cost
            )
            source_pool = [dict(item) for item in retrieved["candidates"]]
            source_ids = [item["id"] for item in source_pool]
            source_costs = {item["id"]: item["cost"] for item in source_pool}
            source_pins = {item["id"]: item.get("mandatory") for item in source_pool}
            source_conflicts = {item["id"]: item.get("conflicts") for item in source_pool}
            treatment_rows: dict[str, dict[str, Any]] = {}
            for scale in BUDGET_SCALES:
                budget = max(1, int(round(case["budget"] * scale)))
                budgeted_retrieval = dict(retrieved)
                budgeted_retrieval["context_budget"] = max(
                    0, budget - tokenizer.count(HEADER) - mandatory_cost
                )
                for treatment in TREATMENTS:
                    judged, eval_seconds = _treat(
                        treatment, index, case["task"], case.get("diagnostics", ""), budgeted_retrieval
                    )
                    judged = _validate(budgeted_retrieval, judged)
                    pool = judged["candidates"]
                    if [item["id"] for item in pool] != source_ids:
                        raise ValueError(f"{treatment} changed candidate IDs/order for {case['id']}")
                    for item in pool:
                        ident = item["id"]
                        if item.get("cost") != source_costs[ident] or item.get("mandatory") != source_pins[ident] or item.get("conflicts") != source_conflicts[ident]:
                            raise ValueError(f"{treatment} changed cost/pin/conflict for {case['id']}:{ident}")
                    request = {
                        "schema": "contextfish.select.v1",
                        "selector": "greedy",
                        "budget": max(0, budget - tokenizer.count(HEADER)),
                        "candidates": pool,
                        "relationships": judged.get("relationships", []),
                        "limits": {"beam_width": 16, "max_nodes": 10000, "deadline_ms": 1000},
                    }
                    mandatory = [item for item in pool if item.get("mandatory")]
                    minimum = tokenizer.count(render(mandatory))
                    if minimum > budget:
                        chosen = mandatory
                        selection_seconds = 0.0
                    else:
                        start = time.perf_counter()
                        selected_response = select(request)
                        selection_seconds = time.perf_counter() - start
                        by_id = {item["id"]: item for item in pool}
                        chosen = [by_id[ident] for ident in selected_response["selected"]]
                        # Mirror pack's exact rendered-budget safety check. The
                        # conservative per-snippet +2 token reserve should mean
                        # this loop normally does no work.
                        while tokenizer.count(render(chosen)) > budget:
                            optional = [item for item in chosen if not item.get("mandatory")]
                            if not optional:
                                raise ValueError(f"mandatory context exceeds case budget: {case['id']}")
                            victim = min(optional, key=lambda item: (
                                (item.get("value", 0) + 100 * len(item.get("covers", []))) / max(1, item["cost"]),
                                item["id"],
                            ))
                            chosen.remove(victim)
                    selector_total_seconds.append(selection_seconds)
                    positive = evidence_metrics(chosen, case["evidence"])
                    negative = _negative_hit(chosen, case.get("negative_evidence", []))
                    relation = _relation_metrics(
                        chosen, pool, judged.get("relationships", []), case.get("relationship_pairs", [])
                    )
                    key = f"{treatment}@{scale:.2f}"
                    treatment_rows[key] = {
                        "budget": budget,
                        "tokens": tokenizer.count(render(chosen)),
                        "selected_ids": [item["id"] for item in chosen],
                        "candidate_count": len(pool),
                        "candidate_pool_sha256": _canonical_sha256([
                            {k: item.get(k) for k in (
                                "id", "path", "start_line", "end_line", "text", "sha256", "kind",
                                "cost", "mandatory", "conflicts",
                            )}
                            for item in pool
                        ]),
                        "evidence": positive,
                        "negative_evidence": negative,
                        "relationships": relation,
                        "evaluation_seconds": eval_seconds,
                        "selection_seconds": selection_seconds,
                        "scorer_version": EVALUATOR_VERSION if treatment == "spans" else treatment,
                    }
            for scale in BUDGET_SCALES:
                pool_hashes = {
                    treatment_rows[f"{name}@{scale:.2f}"]["candidate_pool_sha256"]
                    for name in TREATMENTS
                }
                if len(pool_hashes) != 1:
                    raise ValueError(f"candidate pool fingerprint changed across evaluators: {case['id']}")
            rows.append({
                "suite": suite,
                "case_id": case["id"],
                "archetype": case.get("archetype"),
                "requested_budget": case["budget"],
                "materialized_base_commit": materialized["base_commit"],
                "source_sha256": materialized["source_sha256"],
                "candidate_count": len(source_pool),
                "retrieved_context_budget": retrieved["context_budget"],
                "treatments": treatment_rows,
            })

    aggregates: dict[str, Any] = {}
    for suite in sorted({row["suite"] for row in rows}):
        suite_rows = [row for row in rows if row["suite"] == suite]
        for scale in BUDGET_SCALES:
            for treatment in TREATMENTS:
                records = [row["treatments"][f"{treatment}@{scale:.2f}"] for row in suite_rows]
                total_positive = sum(r["evidence"]["requirement_count"] for r in records)
                positive_hits = sum(r["evidence"]["matched_requirements"] for r in records)
                weighted_hits = sum(
                    sum(req["weight"] for req in r["evidence"]["requirements"] if req["matched"])
                    for r in records
                )
                weighted_total = sum(
                    sum(req["weight"] for req in r["evidence"]["requirements"])
                    for r in records
                )
                negative_total = sum(r["negative_evidence"]["requirement_count"] for r in records)
                negative_hits = sum(r["negative_evidence"]["matched_count"] for r in records)
                relations = [r["relationships"] for r in records if r["relationships"] is not None]
                aggregates[f"{suite}/{treatment}@{scale:.2f}"] = {
                    "case_count": len(suite_rows),
                    "positive_recall": positive_hits / total_positive if total_positive else 0.0,
                    "positive_weighted_recall": weighted_hits / weighted_total if weighted_total else 0.0,
                    "negative_hit_rate": negative_hits / negative_total if negative_total else 0.0,
                    "negative_hit_count": negative_hits,
                    "negative_requirement_count": negative_total,
                    "mean_context_tokens": statistics.mean(r["tokens"] for r in records),
                    "median_context_tokens": statistics.median(r["tokens"] for r in records),
                    "mean_evaluator_ms": 1000 * statistics.mean(r["evaluation_seconds"] for r in records),
                    "median_evaluator_ms": 1000 * statistics.median(r["evaluation_seconds"] for r in records),
                    "mean_selector_ms": 1000 * statistics.mean(r["selection_seconds"] for r in records),
                    "relationship_recall": (
                        sum(r["matched_count"] for r in relations) / sum(r["requirement_count"] for r in relations)
                        if relations and sum(r["requirement_count"] for r in relations) else None
                    ),
                }

    report = {
        "schema": REPORT_SCHEMA,
        "status": "generated-dev-screen-only",
        "not_heldout": True,
        "not_coding_model_evidence": True,
        "scopes": [str(path.relative_to(ROOT)) for path in SPEC_PATHS],
        "source_spec_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in SPEC_PATHS},
        "evaluator_version": EVALUATOR_VERSION,
        "tokenizer": tokenizer.profile,
        "selector": "greedy",
        "budget_scales": list(BUDGET_SCALES),
        "treatments": list(TREATMENTS),
        "aggregate": aggregates,
        "cases": rows,
        "mean_selector_ms_all_rows": 1000 * statistics.mean(selector_total_seconds) if selector_total_seconds else 0.0,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=HERE / "artifacts" / "dev-screen.json")
    args = parser.parse_args()
    report = run_screen(args.output)
    print(json.dumps({"output": str(args.output), "evaluator_version": report["evaluator_version"],
                      "aggregate": report["aggregate"]}, indent=2))


if __name__ == "__main__":
    main()
