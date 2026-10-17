"""Run the semantic candidate-ranker screen on explicitly approved DEV specs.

This reads only fresh-specs/development.cases.json and
round2-specs/development.cases.json. It does not call pack/selectors and does
not inspect any confirmation, broad-eval, or native-agent result data.
"""

from __future__ import annotations

from copy import deepcopy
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
from contextfish.evaluation import _validate, pool_fingerprint  # noqa: E402
from contextfish.evaluator_focus import evaluate as evaluate_focus  # noqa: E402
from contextfish.evaluator_structure import evaluate as evaluate_structure  # noqa: E402
from contextfish.indexer import build_index  # noqa: E402
from contextfish.rendering import HEADER  # noqa: E402
from contextfish.retrieval import retrieve  # noqa: E402
from contextfish.tokenizer import TokenCounter  # noqa: E402
import evaluator as semantic  # noqa: E402


SPEC_DIRS = (
    ROOT / "docs/evidence/evaluator-loop/fresh-specs",
    ROOT / "docs/evidence/evaluator-loop/round2-specs",
)
ARMS = ("baseline", "structure", "focus", "semantic")


def _sha256_json(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def _ranked(candidates: Sequence[Mapping[str, Any]], requirements: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    k = min(len(candidates), max(1, len(requirements)))
    return sorted(candidates, key=lambda item: (-int(item.get("value", 0)), item.get("id", "")))[:k]


def _protected_projection(candidates: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    mutable = {"value", "covers", "reasons"}
    return [
        {key: value for key, value in candidate.items() if key not in mutable}
        for candidate in candidates
    ]


def _check_immutable_pool(before: Mapping[str, Any], after: Mapping[str, Any]) -> None:
    before_candidates, after_candidates = before["candidates"], after["candidates"]
    if [item.get("id") for item in before_candidates] != [item.get("id") for item in after_candidates]:
        raise AssertionError("semantic evaluator changed candidate IDs or order")
    if _protected_projection(before_candidates) != _protected_projection(after_candidates):
        raise AssertionError("semantic evaluator changed protected source, cost, pin, or conflict fields")
    if before.get("relationships", []) != after.get("relationships", []):
        raise AssertionError("semantic evaluator changed retrieval relationships")


def _summary(values: Sequence[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "median": None, "p95": None, "mean": None}
    ordered = sorted(float(value) for value in values)
    p95 = ordered[min(len(ordered) - 1, max(0, int(0.95 * (len(ordered) - 1))))]
    return {"count": len(ordered), "median": statistics.median(ordered),
            "p95": p95, "mean": statistics.fmean(ordered)}


def _evaluate_case(task: Mapping[str, Any], counter: TokenCounter) -> dict[str, Any]:
    repo = Path(task["repo_path"])
    started = time.perf_counter()
    index = build_index(repo)
    retrieved = retrieve(index, task["task"], task.get("diagnostics", ""), task.get("pins", []))
    retrieval_seconds = time.perf_counter() - started
    fixed_candidates = _cost_fixed_candidates(retrieved["candidates"], int(task["budget"]), counter)
    mandatory_cost = sum(int(item["cost"]) for item in fixed_candidates if item.get("mandatory") is True)
    fixed = deepcopy(retrieved)
    fixed["candidates"] = fixed_candidates
    fixed["context_budget"] = max(0, int(task["budget"]) - counter.count(HEADER) - mandatory_cost)
    fixed_pool_sha = pool_fingerprint(fixed_candidates)
    base_projection = _protected_projection(fixed_candidates)

    results: dict[str, tuple[dict[str, Any], float]] = {"baseline": (deepcopy(fixed), 0.0)}
    for name, function in (("structure", evaluate_structure), ("focus", evaluate_focus),
                           ("semantic", semantic.evaluate)):
        begin = time.perf_counter()
        output = function(index, task["task"], task.get("diagnostics", ""), deepcopy(fixed))
        elapsed = time.perf_counter() - begin
        _validate(fixed, output)
        _check_immutable_pool(fixed, output)
        if _protected_projection(output["candidates"]) != base_projection:
            raise AssertionError(f"{name} changed protected candidate records")
        if pool_fingerprint(output["candidates"]) != fixed_pool_sha:
            raise AssertionError(f"{name} changed the fixed pool fingerprint")
        results[name] = (output, elapsed)

    positive = task.get("evidence", [])
    negative = task.get("negative_evidence", [])
    arms = {}
    for name, (output, elapsed) in results.items():
        candidates = output["candidates"]
        top = _ranked(candidates, positive)
        arms[name] = {
            "positive_weighted_recall_at_k": evidence_metrics(top, positive)["weighted_recall"],
            "positive_weighted_pool_availability": evidence_metrics(candidates, positive)["weighted_recall"],
            "negative_weighted_capture_at_k": evidence_metrics(top, negative)["weighted_recall"] if negative else None,
            "candidate_count": len(candidates),
            "evaluation_seconds": elapsed,
            "top_k": max(1, len(positive)),
            "top_ids": [item["id"] for item in top],
        }
        if name == "semantic":
            arms[name]["model_latency_seconds"] = output["scorer"]["latency_seconds"]

    return {
        "id": task["id"],
        "split": task.get("split"),
        "archetype": task.get("archetype"),
        "budget": task["budget"],
        "retrieval_seconds": retrieval_seconds,
        "candidate_pool_sha256": fixed_pool_sha,
        "candidate_count": len(fixed_candidates),
        "positive_evidence_count": len(positive),
        "negative_evidence_count": len(negative),
        "arms": arms,
        "semantic_ranked_candidates": [
            {"id": item["id"], "path": item.get("path"), "kind": item.get("kind"),
             "value": item.get("value"), "mandatory": item.get("mandatory", False),
             "covers": item.get("covers", [])}
            for item in sorted(results["semantic"][0]["candidates"],
                               key=lambda item: (-int(item.get("value", 0)), item.get("id", "")))
        ],
    }


def _mandatory_pin_adversarial_check(task: Mapping[str, Any], counter: TokenCounter) -> dict[str, Any]:
    repo = Path(task["repo_path"])
    index = build_index(repo)
    retrieved = retrieve(index, task["task"], task.get("diagnostics", ""), task.get("pins", []))
    fixed = deepcopy(retrieved)
    fixed["candidates"] = _cost_fixed_candidates(retrieved["candidates"], int(task["budget"]), counter)
    if not fixed["candidates"]:
        return {"status": "skipped_empty_pool"}
    pinned = fixed["candidates"][0]
    pinned["mandatory"] = True
    pinned["value"] = 137
    pinned["covers"] = ["pinned-sentinel"]
    pinned["reasons"] = ["pinned-sentinel"]
    before = deepcopy(fixed)
    output = semantic.evaluate(index, task["task"], task.get("diagnostics", ""), fixed)
    _validate(before, output)
    after_pin = next(item for item in output["candidates"] if item["id"] == pinned["id"])
    if any(after_pin.get(key) != pinned.get(key) for key in ("value", "covers", "reasons", "cost", "mandatory", "conflicts")):
        raise AssertionError("semantic evaluator changed mandatory pin data")
    _check_immutable_pool(before, output)
    return {"status": "passed", "pinned_candidate_id": pinned["id"],
            "candidate_pool_sha256": pool_fingerprint(output["candidates"])}


def main() -> None:
    counter = TokenCounter()
    case_rows = []
    materialized_manifests = []
    adversarial_pin = None
    for spec_dir in SPEC_DIRS:
        with tempfile.TemporaryDirectory(prefix="contextfish-semantic-v3-dev-") as temp:
            tasks = materialize_split("development", temp, spec_dir=spec_dir)
            materialized_manifests.append({
                "spec_dir": str(spec_dir.relative_to(ROOT)),
                "spec_sha256": hashlib.sha256((spec_dir / "development.cases.json").read_bytes()).hexdigest(),
                "case_ids": [task["id"] for task in tasks],
            })
            for task in tasks:
                row = _evaluate_case(task, counter)
                case_rows.append(row)
                if adversarial_pin is None:
                    adversarial_pin = _mandatory_pin_adversarial_check(task, counter)

    aggregates = {}
    for arm in ARMS:
        arm_rows = [row["arms"][arm] for row in case_rows]
        aggregates[arm] = {
            "positive_weighted_recall_at_k_macro": statistics.fmean(
                row["positive_weighted_recall_at_k"] for row in arm_rows
            ),
            "positive_weighted_pool_availability_macro": statistics.fmean(
                row["positive_weighted_pool_availability"] for row in arm_rows
            ),
            "negative_weighted_capture_at_k_macro": statistics.fmean(
                row["negative_weighted_capture_at_k"] for row in arm_rows
                if row["negative_weighted_capture_at_k"] is not None
            ) if any(row["negative_weighted_capture_at_k"] is not None for row in arm_rows) else None,
            "evaluation_seconds": _summary([row["evaluation_seconds"] for row in arm_rows]),
        }
        if arm == "semantic":
            for key in ("subprocess_wall", "model_load", "inference"):
                aggregates[arm][f"{key}_seconds"] = _summary([
                    row["model_latency_seconds"][key] for row in arm_rows
                ])

    output = {
        "schema": "contextfish.semantic-v3-dev-screen.v1",
        "status": "development-only-ranking-screen; generated examples, not real heldout tasks",
        "model": json.loads((Path(__file__).resolve().parent / "model-manifest.json").read_text()),
        "candidate_policies": "same baseline retrieval pool for all arms; source/cost/pin/conflict fields and order validated",
        "ranking_metric": "weighted source-evidence recall@K where K=min(pool size,max(1,evidence requirement count)); no selector or token outcome",
        "negative_metric": "weighted explicit-negative evidence capture within the same top-K",
        "latency_method": "per-case wall time for evaluator API, including isolated process/model load; model load and inference are also reported separately",
        "isolated_environment": {
            "python": sys.version,
            "platform": sys.platform,
            "machine": __import__("platform").machine(),
            "model_venv": "/tmp/contextfish-semantic-v3/.venv",
        },
        "development_specs": materialized_manifests,
        "case_count": len(case_rows),
        "aggregates": aggregates,
        "mandatory_pin_adversarial_check": adversarial_pin,
        "cases": case_rows,
    }
    target = Path(__file__).resolve().parent / "dev-screen-results.json"
    target.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(target), "case_count": len(case_rows),
                      "aggregates": aggregates, "pin_check": adversarial_pin},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
