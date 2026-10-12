"""Shared selectors and explicit deployment admission for v2 bundles."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import itertools
import time

from .contract import RESOURCE_NAMES
from .engine import run_engine


@dataclass(frozen=True)
class AdmissionRule:
    max_predicted_success_drop: float = 0.
    minimum_predicted_gain: float = 0.
    require_calibration: bool = True
    version: str = "contextfish.correctness-support-admission.v1"


def lexical_select(position, metadata):
    values = metadata["lexical_values"]

    def score(ids):
        return sum(values[position.candidates[i].id] for i in ids) + sum(
            40 for i, j in itertools.combinations(ids, 2)
            if position.candidates[j].id in position.candidates[i].edges or position.candidates[i].id in position.candidates[j].edges)

    # Deterministic pair seeds plus greedy extension allow complementary static
    # roles while preserving exactly the same source/rendering constraints.
    choices = [position.required]
    optional = [i for i in range(len(position.candidates)) if i not in position.required]
    for size in (1, 2):
        choices.extend(tuple(sorted((*position.required, *seed))) for seed in itertools.combinations(optional, size))
    current = max((ids for ids in choices if position.feasible(ids)), key=lambda ids: (score(ids), -len(ids), tuple(-i for i in ids)))
    while len(current) < 4:
        successors = [tuple(sorted((*current, i))) for i in optional if i not in current]
        best = max((ids for ids in successors if position.feasible(ids)), default=current,
                   key=lambda ids: (score(ids), tuple(-i for i in ids)))
        if score(best) <= score(current):
            break
        current = best
    return {"selected": list(current), "policy": "deterministic-lexical-structural-v2", "score": score(current),
            "admission": "source/budget feasible; deterministic baseline, no learned correctness guarantee"}


def neural_select(evaluator, position, *, method="engine", rule=AdmissionRule(), correctness_value=1.,
                  resource_weights=(0., 0., 0., 0., 0.), local_seconds_weight=0., deadline_ms=50, max_nodes=10000):
    if method not in {"engine", "greedy"}:
        raise ValueError("Expected neural engine or marginal greedy")
    started = time.perf_counter()
    exported = evaluator.export(position, correctness_value=correctness_value, resource_weights=resource_weights,
                                max_nodes=max_nodes if method == "engine" else 0, deadline_ms=deadline_ms)
    searched = run_engine(exported, expected_model_sha256=evaluator.model_sha256)
    selected = tuple(i for i in range(len(position.candidates)) if searched["mask"] & (1 << i))
    baseline = evaluator.evaluate(position, position.required)
    prediction = evaluator.evaluate(position, selected)
    elapsed = time.perf_counter() - started
    differences = {key: prediction["remaining_resources"][key] - baseline["remaining_resources"][key] for key in RESOURCE_NAMES}
    delta_p = prediction["success_probability"] - baseline["success_probability"]
    gain = correctness_value * delta_p - sum(w * differences[k] for w, k in zip(resource_weights, RESOURCE_NAMES)) - local_seconds_weight * elapsed
    supported = prediction["support"]["supported"] and (prediction["support"]["calibrated"] or not rule.require_calibration)
    admitted = supported and delta_p >= -rule.max_predicted_success_drop and gain > rule.minimum_predicted_gain
    return {"selected": list(selected if admitted else position.required), "proposed": list(selected),
            "policy": "neural-" + method, "model": evaluator.manifest, "engine": searched,
            "prediction": prediction, "empty_prediction": baseline, "component_differences": differences,
            "predicted_gain_after_measured_local_seconds": gain, "seconds": elapsed, "rule": asdict(rule),
            "admission": "admitted by prespecified statistical rule" if admitted else "empty action: unsupported, uncalibrated, correctness threshold or nonpositive gain",
            "correctness_guarantee": False}
