"""Calibrate a small semantic/lexical fusion grid on approved DEV material.

Fresh-specs DEV cases are the weight-fit set. Round-2 DEV cases are reported
as a second development cohort. No confirmation or coding-agent data is read.
"""

from __future__ import annotations

from copy import deepcopy
import argparse
import hashlib
import json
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
from bench.evaluator_compare import _cost_fixed_candidates  # noqa: E402
from bench.selection_quality import evidence_metrics  # noqa: E402
from contextfish.evaluator_bm25 import evaluate as evaluate_bm25  # noqa: E402
from contextfish.evaluator_focus import evaluate as evaluate_focus  # noqa: E402
from contextfish.evaluator_structure import evaluate as evaluate_structure  # noqa: E402
from contextfish.indexer import build_index  # noqa: E402
from contextfish.rendering import HEADER  # noqa: E402
from contextfish.retrieval import retrieve  # noqa: E402
from contextfish.tokenizer import TokenCounter  # noqa: E402
import evaluator as semantic  # noqa: E402


DEV_ROOT = ROOT / "docs/evidence/evaluator-loop"
SPEC_DIRS = (
    DEV_ROOT / "fresh-specs",
    DEV_ROOT / "round2-specs",
)
NEURAL_WEIGHTS = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30)


def _sha256_json(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def _midrank_percentiles(scores: Mapping[str, float]) -> dict[str, int]:
    ordered = sorted(scores, key=lambda ident: (scores[ident], ident))
    if len(ordered) == 1:
        return {ordered[0]: 500}
    result: dict[str, int] = {}
    start = 0
    while start < len(ordered):
        end = start + 1
        while end < len(ordered) and scores[ordered[end]] == scores[ordered[start]]:
            end += 1
        rank = (start + end - 1) / 2
        value = round(1000 * rank / (len(ordered) - 1))
        for ident in ordered[start:end]:
            result[ident] = value
        start = end
    return result


def _top(candidates: Sequence[Mapping[str, Any]], count: int) -> list[Mapping[str, Any]]:
    return sorted(candidates, key=lambda item: (-int(item.get("value", 0)), item.get("id", "")))[:min(len(candidates), max(1, count))]


def _pairwise_model_accuracy(
    candidates: Sequence[Mapping[str, Any]],
    logits: Mapping[str, float],
    positive_requirements: Sequence[Mapping[str, Any]],
    negative_requirements: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    def matching(requirements):
        ids = set()
        for requirement in requirements:
            for candidate in candidates:
                if evidence_metrics([candidate], [requirement])["weighted_recall"] == 1.0:
                    ids.add(candidate["id"])
        return ids

    positive_ids = matching(positive_requirements)
    negative_ids = matching(negative_requirements)
    comparisons = [
        (positive, negative)
        for positive in positive_ids
        for negative in negative_ids
        if positive != negative
    ]
    if not comparisons:
        return {"positive_candidate_count": len(positive_ids), "negative_candidate_count": len(negative_ids),
                "comparisons": 0, "positive_over_negative_accuracy": None}
    return {
        "positive_candidate_count": len(positive_ids),
        "negative_candidate_count": len(negative_ids),
        "comparisons": len(comparisons),
        "positive_over_negative_accuracy": sum(logits[pos] > logits[neg] for pos, neg in comparisons) / len(comparisons),
    }


def _case_grid(task: Mapping[str, Any], counter: TokenCounter) -> dict[str, Any]:
    repo = Path(task["repo_path"])
    index = build_index(repo)
    retrieved = retrieve(index, task["task"], task.get("diagnostics", ""), task.get("pins", []))
    candidates = _cost_fixed_candidates(retrieved["candidates"], int(task["budget"]), counter)
    fixed = deepcopy(retrieved)
    fixed["candidates"] = candidates
    mandatory_cost = sum(int(item["cost"]) for item in candidates if item.get("mandatory") is True)
    fixed["context_budget"] = max(0, int(task["budget"]) - counter.count(HEADER) - mandatory_cost)

    structure = evaluate_structure(index, task["task"], task.get("diagnostics", ""), deepcopy(fixed))
    focus = evaluate_focus(index, task["task"], task.get("diagnostics", ""), deepcopy(fixed))
    bm25 = evaluate_bm25(index, task["task"], task.get("diagnostics", ""), deepcopy(fixed))
    optional = [item for item in candidates if item.get("mandatory") is not True]
    score_result = semantic._cross_encoder_scores(task["task"], task.get("diagnostics", ""), optional)
    logits = {item["id"]: float(item["logit"]) for item in score_result["scores"]}
    semantic_ranks = _midrank_percentiles(logits)
    by_id = {
        "structure": {item["id"]: item for item in structure["candidates"]},
        "focus": {item["id"]: item for item in focus["candidates"]},
        "bm25": {item["id"]: item for item in bm25["candidates"]},
    }
    rows = {}
    requirements = task.get("evidence", [])
    negatives = task.get("negative_evidence", [])
    for name in ("baseline", "structure", "focus"):
        source = candidates if name == "baseline" else by_id[name]
        ranked = candidates if name == "baseline" else [source[item["id"]] for item in candidates]
        top = _top(ranked, len(requirements))
        rows[name] = {
            "positive_weighted_recall_at_k": evidence_metrics(top, requirements)["weighted_recall"],
            "negative_weighted_capture_at_k": evidence_metrics(top, negatives)["weighted_recall"] if negatives else None,
        }
    for neural_weight in NEURAL_WEIGHTS:
        name = f"n{int(neural_weight * 100):02d}"
        structure_weight = 0.60
        bm25_weight = 0.40 - neural_weight
        scored = deepcopy(candidates)
        for candidate in scored:
            if candidate.get("mandatory") is True:
                continue
            ident = candidate["id"]
            struct_value = int(by_id["structure"][ident].get("value", 0))
            bm25_value = int(by_id["bm25"][ident].get("value", 0))
            neural_value = semantic_ranks[ident]
            blend = round(structure_weight * struct_value + bm25_weight * bm25_value + neural_weight * neural_value)
            candidate["value"] = max(struct_value, blend)
        top = _top(scored, len(requirements))
        rows[name] = {
            "positive_weighted_recall_at_k": evidence_metrics(top, requirements)["weighted_recall"],
            "negative_weighted_capture_at_k": evidence_metrics(top, negatives)["weighted_recall"] if negatives else None,
            "neural_weight": neural_weight,
            "structure_weight": structure_weight,
            "bm25_weight": bm25_weight,
            "semantic_demotion_floor": "structure value",
        }
    return {
        "id": task["id"],
        "split": task.get("split"),
        "archetype": task.get("archetype"),
        "pool_count": len(candidates),
        "pool_available_recall": evidence_metrics(candidates, requirements)["weighted_recall"],
        "model_pairwise": _pairwise_model_accuracy(candidates, logits, requirements, negatives),
        "model_load_seconds": score_result["load_seconds"],
        "model_inference_seconds": score_result["inference_seconds"],
        "subprocess_wall_seconds": score_result["subprocess_wall_seconds"],
        "arms": rows,
        "candidates": [
            {
                "id": item["id"], "path": item.get("path"), "kind": item.get("kind"),
                "partial": item.get("partial"), "mandatory": item.get("mandatory"),
                "cost": item.get("cost"), "logit": logits.get(item["id"]),
                "semantic_midrank": semantic_ranks.get(item["id"]),
                "structure_value": by_id["structure"][item["id"]].get("value"),
                "focus_value": by_id["focus"][item["id"]].get("value"),
                "bm25_value": by_id["bm25"][item["id"]].get("value"),
            }
            for item in candidates
        ],
    }


def _aggregate(rows: Sequence[Mapping[str, Any]], key: str) -> dict[str, Any]:
    values = [row["arms"][key] for row in rows]
    pos = [item["positive_weighted_recall_at_k"] for item in values]
    neg = [item["negative_weighted_capture_at_k"] for item in values if item["negative_weighted_capture_at_k"] is not None]
    return {
        "positive_weighted_recall_at_k_macro": statistics.fmean(pos),
        "negative_weighted_capture_at_k_macro": statistics.fmean(neg) if neg else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="fusion-sweep-results.json")
    args = parser.parse_args()
    counter = TokenCounter()
    case_rows = []
    specs = []
    for spec_dir in SPEC_DIRS:
        with tempfile.TemporaryDirectory(prefix="contextfish-semantic-v3-sweep-") as temp:
            tasks = materialize_split("development", temp, spec_dir=spec_dir)
            specs.append({"spec_dir": str(spec_dir.relative_to(ROOT)),
                          "spec_sha256": hashlib.sha256((spec_dir / "development.cases.json").read_bytes()).hexdigest(),
                          "case_ids": [task["id"] for task in tasks]})
            for task in tasks:
                case_rows.append(_case_grid(task, counter))

    train = [row for row in case_rows if row["id"] in set(specs[0]["case_ids"])]
    validation = [row for row in case_rows if row["id"] in set(specs[1]["case_ids"])]
    aggregates = {}
    for name in ["baseline", "structure", "focus", *(f"n{int(value * 100):02d}" for value in NEURAL_WEIGHTS)]:
        aggregates[name] = {"fresh_train": _aggregate(train, name), "round2_dev": _aggregate(validation, name)}

    output = {
        "schema": "contextfish.semantic-v3-fusion-sweep.v1",
        "status": "development-only-weight-screen; round2 is an independent generated DEV cohort, not real heldout",
        "weight_selection": "fresh-specs development only; round2-dev metrics reported separately",
        "semantic_candidates": "same fixed baseline retrieval pool; candidate-pool availability and source fields do not vary",
        "metric": "weighted positive evidence recall@K and explicit-negative capture@K; no selection/token/agent outcome",
        "specs": specs,
        "neural_weight_grid": list(NEURAL_WEIGHTS),
        "formula": "max(structure value, 0.60*structure + (0.40-neural_weight)*BM25F + neural_weight*semantic midrank)",
        "aggregates": aggregates,
        "cases": case_rows,
    }
    target = Path(__file__).resolve().parent / args.output
    target.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(target), "aggregates": aggregates}, indent=2))


if __name__ == "__main__":
    main()
