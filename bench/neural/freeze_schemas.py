"""Generate the frozen v2 JSON wire contracts, alongside semantic validators."""
from __future__ import annotations

from dataclasses import fields
from hashlib import sha256
import json
from pathlib import Path

from contextfish.neural import ARCHITECTURE_VERSION, FEATURE_VERSION, MODEL_KIND
from contextfish.neural.contract import POSITION_SCHEMA, SELECT_SCHEMA, Position

ROOT = Path(__file__).resolve().parents[2]
SHA = {"type": "string", "pattern": "^[0-9a-f]{64}$"}
STR = {"type": "string"}
BOOL = {"type": "boolean"}
FLOAT = {"type": "number"}
INT = {"type": "integer", "minimum": 0}


def array(item, minimum=0, maximum=None):
    result = {"type": "array", "items": item, "minItems": minimum}
    if maximum is not None:
        result["maxItems"] = maximum
    return result


def obj(properties, required=None, extras=False):
    return {"type": "object", "properties": properties, "required": list(properties) if required is None else required,
            "additionalProperties": extras}


def schemas():
    exposure = obj({"path": STR, "start_line": {"type": "integer", "minimum": 1},
                    "end_line": {"type": "integer", "minimum": 1}, "text": STR, "span_sha256": SHA})
    span = obj({"id": STR, "path": STR, "start_line": {"type": "integer", "minimum": 1},
                "end_line": {"type": "integer", "minimum": 1}, "text": {"type": "string", "minLength": 1},
                "source_sha256": SHA, "span_sha256": SHA, "kind": {"enum": ["file", "function", "method", "test", "range"]},
                "complete": BOOL, "mandatory": BOOL, "edges": array(STR), "edges_known": BOOL})
    model = obj({"kind": {"const": MODEL_KIND}, "architecture": {"const": ARCHITECTURE_VERSION},
                 "parameters": {"type": "integer", "minimum": 4_000_000, "maximum": 6_000_000},
                 "model_sha256": SHA, "tokenizer_sha256": SHA, "encoder_version": SHA, "head_version": SHA,
                 "feature_version": {"const": FEATURE_VERSION}, "training_target": {"type": "string", "minLength": 1},
                 "status": STR, "calibrated": BOOL, "supported_max_spans": {"type": "integer", "minimum": 0, "maximum": 4}}, extras=True)
    position = obj({"schema": {"const": POSITION_SCHEMA}, "task": {"type": "string", "minLength": 1}, "query": STR,
                    "feedback": STR, "repository_commit": {"anyOf": [{"type": "null"}, {"type": "string", "pattern": "^[a-f0-9]{40}$"}]},
                    "source_snapshot_sha256": SHA, "messages": array({"type": "object"}, 1), "candidates": array(span, 0, 32),
                    "continuation_policy_sha256": SHA, "versions": {"type": "object", "additionalProperties": STR},
                    "visible": array(exposure), "historical": array(exposure), "visibility": {"enum": ["known", "unknown"]},
                    "decision_index": INT, "previous_pack_ids": array(STR),
                    "remaining": {"type": "object", "additionalProperties": {"anyOf": [{"type": "null"}, {"type": "number", "minimum": 0}]}},
                    "budget": {"type": "integer", "minimum": 1, "maximum": 1500}, "budget_scope": {"enum": ["active_contextfish", "per_decision"]},
                    "tokenizer": STR, "intervention_boundary": {"const": "post-search/pre-provider"}})
    assert set(position["properties"]) == {"schema", *(f.name for f in fields(Position))}
    vector = lambda n: array(FLOAT, n, n)
    request = obj({"schema": {"const": SELECT_SCHEMA}, "model": model, "position_sha256": SHA,
                   "projections_sha256": SHA, "continuation_policy_sha256": SHA, "feature_version": {"const": FEATURE_VERSION},
                   "projections": obj({"state": vector(128), "sources": array(vector(128), 0, 32),
                                       "pairs": array(array(vector(64), 0, 32), 0, 32)}),
                   "layers": array(obj({"weight": array(array(FLOAT)), "bias": array(FLOAT)}), 3, 3),
                   "candidates": array(span, 0, 32), "bundle_costs": {"type": "object", "patternProperties": {"^[0-9]+$": INT}, "additionalProperties": False},
                   "required_mask": INT, "budget": {"type": "integer", "minimum": 1, "maximum": 1500},
                   "objective": obj({"correctness_value": {"type": "number", "minimum": 0}, "resource_weights": vector(5)}),
                   "limits": obj({"max_nodes": INT, "deadline_ms": {"type": "number", "minimum": 0}, "max_depth": {"type": "integer", "minimum": 0, "maximum": 8}}),
                   "preprocessing": {"type": "object"}, "source_window_provenance": array({"type": "object"}),
                   "operation": {"enum": ["search", "evaluate"]}, "masks": array(INT), "trace_limit": INT},
                  required=["schema", "model", "position_sha256", "projections_sha256", "continuation_policy_sha256", "feature_version",
                            "projections", "layers", "candidates", "bundle_costs", "required_mask", "budget", "objective", "limits", "preprocessing", "source_window_provenance"])
    common = {"schema": {"const": SELECT_SCHEMA}, "model": model, "position_sha256": SHA,
              "upstream_revision": {"const": "31275420c720e98fa5061c4e2a0bb4e716a85561"}}
    result = obj({**common, "mask": INT, "prediction": vector(6), "empty_optional_prediction": vector(6),
                  "selected": array(STR, 0, 4), "tokens": INT, "engine": {"const": "Stockfish-derived context engine"},
                  "gain_before_local_overhead": FLOAT, "greedy_mask": INT, "greedy_objective": FLOAT,
                  "principal_variation": array({"type": "object"}, 1), "neural_trace": array({"type": "object"}), "stats": {"type": "object"},
                  "engine_binary_sha256": SHA}, required=[*common, "mask", "prediction", "empty_optional_prediction", "selected", "tokens", "engine",
                                                        "gain_before_local_overhead", "greedy_mask", "greedy_objective", "principal_variation", "neural_trace", "stats"])
    evaluations = obj({**common, "evaluations": array(obj({"mask": INT, "prediction": vector(6), "absolute_objective": FLOAT})),
                       "engine_binary_sha256": SHA}, required=[*common, "evaluations"])
    error = obj({"schema": {"const": SELECT_SCHEMA}, "error": STR})
    result_schema = {"oneOf": [request, result, evaluations, error]}
    output = {POSITION_SCHEMA: position, SELECT_SCHEMA: result_schema, "contextfish.model-manifest.v1": model}
    for name, value in output.items():
        value.update({"$schema": "https://json-schema.org/draft/2020-12/schema", "$id": name,
                      "$comment": "JSON shape validation complements contract.py, neural manifest checks and C++ hard-constraint checks; neural utility is never a hard constraint."})
    return output


def freeze(destination=ROOT / "schemas"):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name, value in schemas().items():
        data = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()
        (destination / (name + ".schema.json")).write_bytes(data)
        hashes[name] = sha256(data).hexdigest()
    (destination / "neural-v2.lock.json").write_text(json.dumps({"schema": "contextfish.contract-lock.v1", "hashes": hashes}, indent=2) + "\n")
    return hashes


if __name__ == "__main__":
    print(json.dumps(freeze()))
