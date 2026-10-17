#!/usr/bin/env python3
"""Fit and cross-validate the frozen calibrated evaluator on dev cases only.

This command does not inspect sealed confirmation data.  Each training case
must declare a development split and include its source files and evidence
predicates.  Unmatched candidates remain unjudged and receive only a weak
pairwise comparison against a candidate that matches declared positive
evidence.  Explicit ``negative_evidence`` predicates receive full pair weight.

Example:
    uv run --extra dev --extra chess python bench/train_calibrated.py \
      --input /tmp/contextfish-evaluator-dev-v2/fixtures.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "bench"))

from contextfish.evaluator_calibrated import (  # noqa: E402
    FEATURE_NAMES,
    _candidate_features,
    _graph_features,
    _mentions_test_context,
)
from contextfish.indexer import build_index  # noqa: E402
from contextfish.retrieval import (  # noqa: E402
    _concept_terms,
    _explicit_query_identifiers,
    _extract_path_anchors,
    _norm_rel,
    retrieve,
)
from selection_quality import _freeze_source, _materialize_fixture, _requirement_match  # noqa: E402


DEFAULT_INPUT = Path("/tmp/contextfish-evaluator-dev-v2/fixtures.json")
UNJUDGED_PAIR_WEIGHT = 0.2
L2 = 0.08
LEARNING_RATE = 0.35
ITERATIONS = 1600


def _load_cases(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
    raw_bytes = path.read_bytes()
    spec = json.loads(raw_bytes)
    if isinstance(spec, dict):
        cases = spec.get("cases", spec.get("tasks"))
    else:
        cases = spec
    if not isinstance(cases, list):
        raise ValueError("input must be a list or an object containing cases/tasks")
    development: list[dict[str, Any]] = []
    for case in cases:
        if not isinstance(case, dict):
            raise ValueError("each training case must be an object")
        split = str(case.get("split", "")).casefold()
        if any(marker in split for marker in ("sealed", "confirm", "test")):
            raise ValueError("refusing an input that contains sealed or confirmation cases")
        if split not in {"dev", "development", "train", "training", "generated-development"}:
            raise ValueError(f"case {case.get('id')} is outside the declared development split")
        has_files = isinstance(case.get("files"), dict) and bool(case["files"])
        has_repo = isinstance(case.get("repo_path"), str) and bool(case["repo_path"])
        if not (has_files or has_repo):
            raise ValueError(f"case {case.get('id')} must include source files or a repo_path")
        if not isinstance(case.get("evidence"), list) or not case["evidence"]:
            raise ValueError(f"case {case.get('id')} must include positive evidence predicates")
        development.append(case)
    if not development:
        raise ValueError("no development cases with embedded files and evidence were found")
    identifiers = [str(case.get("id", "")) for case in development]
    if not all(identifiers) or len(set(identifiers)) != len(identifiers):
        raise ValueError("development case IDs must be non-empty and unique")
    return spec if isinstance(spec, dict) else {"cases": cases}, development, hashlib.sha256(raw_bytes).hexdigest()


def _feature_cases(cases: list[dict[str, Any]], development_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="contextfish-calibrated-") as temporary:
        root = Path(temporary)
        for position, case in enumerate(cases):
            if isinstance(case.get("files"), dict) and case["files"]:
                repo = root / f"case-{position:03d}"
                _materialize_fixture(repo, case["files"])
            else:
                development_root = development_root.resolve()
                repo = Path(case["repo_path"]).resolve()
                try:
                    repo.relative_to(development_root)
                except ValueError as exc:
                    raise ValueError(f"{case['id']}: repository is outside the development handoff") from exc
                _freeze_source(repo, case.get("base_commit"))
                declared_hashes = case.get("file_sha256", {})
                if isinstance(declared_hashes, dict):
                    for relative, expected_hash in declared_hashes.items():
                        source = repo / relative
                        actual_hash = hashlib.sha256(source.read_bytes()).hexdigest()
                        if actual_hash != expected_hash:
                            raise ValueError(f"{case['id']}: source hash mismatch for {relative}")
            index = build_index(repo)
            task = str(case.get("task", ""))
            diagnostics = str(case.get("diagnostics", ""))
            retrieved = retrieve(index, task, diagnostics, list(case.get("pins", [])))
            candidates = retrieved["candidates"]
            # The shared helper only needs path keys to resolve task anchors.
            from collections import defaultdict
            path_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for snippet in index["snippets"]:
                path = _norm_rel(snippet.get("path", ""))
                if path:
                    path_map[path].append(snippet)
            anchors = _extract_path_anchors(index, task, diagnostics, path_map)
            graph = _graph_features(retrieved.get("relationships", []))
            task_terms = _concept_terms(task)
            diagnostic_terms = _concept_terms(diagnostics)
            query_names = _explicit_query_identifiers(task + "\n" + diagnostics)
            test_requested = float(_mentions_test_context(task, diagnostics))
            candidate_rows: list[dict[str, Any]] = []
            for candidate in candidates:
                features = _candidate_features(
                    candidate,
                    task_terms=task_terms,
                    diagnostic_terms=diagnostic_terms,
                    query_names=query_names,
                    anchors=anchors,
                    graph=graph.get(candidate["id"], {}),
                    test_requested=test_requested,
                )
                positive_weight = sum(
                    float(requirement.get("weight", 1))
                    for requirement in case["evidence"]
                    if _requirement_match([candidate], requirement)[0]
                )
                negative_requirements = case.get("negative_evidence", [])
                if not isinstance(negative_requirements, list):
                    raise ValueError(f"{case['id']}: negative_evidence must be a list")
                negative_match = any(
                    _requirement_match([candidate], requirement)[0]
                    for requirement in negative_requirements
                )
                if positive_weight and negative_match:
                    raise ValueError(f"{case['id']}: candidate matches positive and negative evidence")
                candidate_rows.append({
                    "id": candidate["id"],
                    "features": features,
                    "positive_weight": positive_weight,
                    "explicit_negative": negative_match,
                    "baseline_value": int(candidate.get("value", 0)),
                    "evidence": list(case["evidence"]),
                    "source": candidate,
                })
            rows.append({
                "id": str(case["id"]),
                "group": str(case.get("archetype", case.get("scenario", case["id"]))),
                "case": case,
                "candidate_rows": candidate_rows,
            })
    return rows


def _pairs(rows: list[dict[str, Any]]) -> list[tuple[list[float], list[float], float]]:
    pairs: list[tuple[list[float], list[float], float]] = []
    for task_row in rows:
        candidates = task_row["candidate_rows"]
        total_positive_weight = sum(
            float(requirement.get("weight", 1))
            for requirement in task_row["case"]["evidence"]
        )
        if total_positive_weight <= 0:
            continue
        task_pairs: list[tuple[list[float], list[float], float]] = []
        for left in candidates:
            left_fraction = min(1.0, left["positive_weight"] / total_positive_weight)
            for right in candidates:
                if left["id"] == right["id"]:
                    continue
                right_fraction = min(1.0, right["positive_weight"] / total_positive_weight)
                if left_fraction > right_fraction:
                    if right["explicit_negative"]:
                        weight = left_fraction - right_fraction
                    elif right_fraction == 0.0:
                        weight = UNJUDGED_PAIR_WEIGHT * left_fraction
                    else:
                        weight = left_fraction - right_fraction
                    if weight > 0:
                        task_pairs.append((
                            _vector(left["features"]),
                            _vector(right["features"]),
                            weight,
                        ))
        normalizer = sum(weight for _, _, weight in task_pairs)
        if normalizer:
            pairs.extend((preferred, other, weight / normalizer) for preferred, other, weight in task_pairs)
    return pairs


def _vector(features: dict[str, float]) -> list[float]:
    return [float(features[name]) for name in FEATURE_NAMES]


def _dot(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right))


def _sigmoid(value: float) -> float:
    value = max(-30.0, min(30.0, value))
    return 1.0 / (1.0 + math.exp(-value))


def _fit(rows: list[dict[str, Any]]) -> tuple[list[float], int]:
    pairs = _pairs(rows)
    if not pairs:
        return [0.0] * len(FEATURE_NAMES), 0
    weights = [0.0] * len(FEATURE_NAMES)
    for _ in range(ITERATIONS):
        gradient = [L2 * weight for weight in weights]
        for preferred, other, pair_weight in pairs:
            difference = [a - b for a, b in zip(preferred, other)]
            probability_wrong = _sigmoid(-_dot(weights, difference))
            multiplier = pair_weight * probability_wrong
            for position, value in enumerate(difference):
                gradient[position] -= multiplier * value
        weights = [weight - LEARNING_RATE * grad for weight, grad in zip(weights, gradient)]
    return weights, len(pairs)


def _coverage_at_k(candidates: list[dict[str, Any]], values: dict[str, float], requirements: list[dict[str, Any]]) -> float:
    if not requirements:
        return 0.0
    count = min(len(candidates), max(1, len(requirements)))
    ordered = sorted(candidates, key=lambda item: (-values[item["id"]], item["id"]))[:count]
    total_weight = sum(float(req.get("weight", 1)) for req in requirements)
    selected_sources = [item["source"] for item in ordered]
    hit_weight = sum(
        float(requirement.get("weight", 1))
        for requirement in requirements
        if _requirement_match(selected_sources, requirement)[0]
    )
    return hit_weight / total_weight if total_weight else 0.0


def _validate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    groups = sorted({row["group"] for row in rows})
    folds: list[dict[str, Any]] = []
    for heldout in groups:
        training = [row for row in rows if row["group"] != heldout]
        validation = [row for row in rows if row["group"] == heldout]
        weights, pair_count = _fit(training)
        learned_values: list[float] = []
        baseline_values: list[float] = []
        for row in validation:
            candidates = row["candidate_rows"]
            requirements = row["case"]["evidence"]
            learned = {item["id"]: _dot(weights, _vector(item["features"])) for item in candidates}
            baseline = {item["id"]: item["baseline_value"] for item in candidates}
            learned_values.append(_coverage_at_k(candidates, learned, requirements))
            baseline_values.append(_coverage_at_k(candidates, baseline, requirements))
        if validation:
            folds.append({
                "heldout_group": heldout,
                "validation_case_count": len(validation),
                "training_pair_count": pair_count,
                "learned_positive_evidence_recall_at_k": sum(learned_values) / len(learned_values),
                "baseline_positive_evidence_recall_at_k": sum(baseline_values) / len(baseline_values),
            })
    count = sum(fold["validation_case_count"] for fold in folds)
    learned_mean = sum(
        fold["learned_positive_evidence_recall_at_k"] * fold["validation_case_count"] for fold in folds
    ) / max(1, count)
    baseline_mean = sum(
        fold["baseline_positive_evidence_recall_at_k"] * fold["validation_case_count"] for fold in folds
    ) / max(1, count)
    return {
        "method": "leave-one-archetype-out",
        "metric": "positive-only weighted evidence recall at k=number of declared requirements",
        "learned_mean": learned_mean,
        "baseline_mean": baseline_mean,
        "case_count": count,
        "group_count": len(folds),
        "folds": folds,
    }


def _format_weights(weights: list[float]) -> str:
    return "(" + ", ".join(f"{weight:.8f}" for weight in weights) + ",)"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, help="write the fit report JSON to this path")
    args = parser.parse_args()
    spec, cases, data_sha256 = _load_cases(args.input)
    rows = _feature_cases(cases, args.input.expanduser().resolve().parent)
    validation = _validate(rows)
    weights, pair_count = _fit(rows)
    fit_task_count = sum(bool(_pairs([row])) for row in rows)
    report = {
        "schema": "contextfish.calibrated-evaluator.fit.v1",
        "input": str(args.input),
        "input_sha256": data_sha256,
        "input_suite": spec.get("suite"),
        "input_status": spec.get("status"),
        "input_split": spec.get("split"),
        "input_generated_not_real_heldout": spec.get("generated_not_real_heldout"),
        "training_case_ids": [row["id"] for row in rows],
        "training_archetypes": sorted({row["group"] for row in rows}),
        "training_case_count": len(rows),
        "training_case_count_with_pairs": fit_task_count,
        "pair_count_after_task_weight_normalization": pair_count,
        "unjudged_pair_weight": UNJUDGED_PAIR_WEIGHT,
        "l2": L2,
        "learning_rate": LEARNING_RATE,
        "iterations": ITERATIONS,
        "feature_names": list(FEATURE_NAMES),
        "weights": weights,
        "weights_literal": _format_weights(weights),
        "validation": validation,
        "label_scope": "source evidence predicates; not agent usefulness or causal outcomes",
        "unjudged_policy": "unmatched candidates are unjudged, included only in weak positive-vs-unjudged pairs",
    }
    serialized = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized, encoding="utf-8")
    print(serialized)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
