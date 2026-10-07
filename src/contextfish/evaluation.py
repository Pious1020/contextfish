"""Opt-in context evaluators over a fixed, costed source candidate pool."""

from copy import deepcopy
import hashlib
from importlib import import_module
import json


EVALUATORS = ("baseline", "bm25", "structure", "graph", "calibrated", "focus")
_MUTABLE = {"value", "covers", "reasons"}
_SOURCE_FIELDS = ("id", "path", "start_line", "end_line", "text", "sha256", "kind",
                  "symbols", "fallback", "partial", "window", "window_count", "role",
                  "cost", "mandatory", "conflicts")


def pool_fingerprint(candidates):
    """Scores/coverage/relationships are treatments, source and costs are fixed."""
    records = [{k: c[k] for k in _SOURCE_FIELDS if k in c}
               for c in sorted(candidates, key=lambda c: c["id"])]
    return hashlib.sha256(json.dumps(records, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _validate(before, after):
    if not isinstance(after, dict) or not isinstance(after.get("candidates"), list):
        raise ValueError("evaluator must return a retrieval object with candidates")
    original = {c["id"]: c for c in before["candidates"]}
    changed = after["candidates"]
    if any(not isinstance(c, dict) or not isinstance(c.get("id"), str) for c in changed):
        raise ValueError("evaluator candidate IDs must be strings")
    ids = [c["id"] for c in changed]
    if len(ids) != len(set(ids)) or set(ids) != set(original):
        raise ValueError("evaluator must preserve the fixed candidate pool")
    for c in changed:
        old = original[c["id"]]
        for key, value in old.items():
            if key not in _MUTABLE and (key not in c or c[key] != value):
                raise ValueError(f"evaluator changed protected candidate field {key}: {c['id']}")
        value = c.get("value")
        if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 1000:
            raise ValueError("evaluator values must be integers from 0 to 1000")
        for key in ("covers", "reasons"):
            values = c.get(key, [])
            if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
                raise ValueError(f"evaluator {key} must be a list of strings")
        if len(c.get("covers", [])) > 64:
            raise ValueError("evaluator coverage list exceeds 64 concepts")
    relationships = after.get("relationships", [])
    if not isinstance(relationships, list) or len(relationships) > 4096:
        raise ValueError("evaluator relationships must be a list of at most 4096 edges")
    seen = set()
    for edge in relationships:
        if not isinstance(edge, dict) or not isinstance(edge.get("kind"), str):
            raise ValueError("evaluator relationship must have a string kind")
        a, b = edge.get("a"), edge.get("b")
        if not isinstance(a, str) or not isinstance(b, str) or a not in original or b not in original or a == b:
            raise ValueError("evaluator relationship endpoints must be distinct candidate IDs")
        bonus = edge.get("bonus")
        if isinstance(bonus, bool) or not isinstance(bonus, int) or not 0 <= bonus <= 500:
            raise ValueError("evaluator relationship bonus must be an integer from 0 to 500")
        ident = (*sorted((a, b)), edge["kind"])
        if ident in seen:
            raise ValueError("evaluator contains duplicate relationships")
        seen.add(ident)
    if not isinstance(after.get("scorer"), dict):
        raise ValueError("evaluator must record scorer metadata")
    return after


def evaluate(name, index, task, diagnostics, retrieved):
    if name not in EVALUATORS:
        raise ValueError(f"unknown evaluator {name!r}; choose {', '.join(EVALUATORS)}")
    if name == "baseline":
        return retrieved
    module = import_module(f"contextfish.evaluator_{name}")
    before = deepcopy(retrieved)
    output = module.evaluate(index, task, diagnostics, deepcopy(retrieved))
    output = _validate(before, output)
    output["evaluator"] = {"name": name, "version": output["scorer"].get("version"),
                           "fixed_pool": True}
    return output
