from copy import deepcopy
from types import SimpleNamespace

import pytest

from contextfish import evaluation


def candidates():
    return {"candidates": [{"id": "body", "path": "policy.py", "text": "return value + 1",
                            "start_line": 1, "end_line": 1, "sha256": "original", "cost": 19,
                            "value": 42, "covers": ["value"], "mandatory": True, "conflicts": [],
                            "reasons": ["original"]}], "relationships": [], "scorer": {"version": "baseline"}}


def call(monkeypatch, mutate):
    source = candidates()
    def plugin(index, task, diagnostics, received):
        mutate(received)
        return received
    monkeypatch.setattr(evaluation, "import_module", lambda name: SimpleNamespace(evaluate=plugin))
    return evaluation.evaluate("structure", {}, "increment the value", "", source), source


@pytest.mark.parametrize("field,value", [("text", "invented source"), ("cost", 1), ("mandatory", False),
                                         ("sha256", "changed"), ("conflicts", ["invented"]),
                                         ("start_line", 99)])
def test_evaluators_cannot_change_source_or_constraints(monkeypatch, field, value):
    with pytest.raises(ValueError, match="protected"):
        call(monkeypatch, lambda r: r["candidates"][0].update({field: value}))


def test_values_may_change_without_mutating_baseline_or_pool_fingerprint(monkeypatch):
    before = candidates()
    scored, original = call(monkeypatch, lambda r: r["candidates"][0].update(value=800, covers=["boundary"]))
    assert original == before
    assert scored["candidates"][0]["value"] == 800
    assert evaluation.pool_fingerprint(scored["candidates"]) == evaluation.pool_fingerprint(before["candidates"])
    assert scored["evaluator"]["fixed_pool"]


@pytest.mark.parametrize("mutation", [
    lambda r: r["candidates"].clear(),
    lambda r: r["candidates"].append(deepcopy(r["candidates"][0])),
    lambda r: r["candidates"][0].update(value=True),
    lambda r: r["candidates"][0].update(value=1001),
    lambda r: r["candidates"][0].update(covers=[42]),
    lambda r: r.update(relationships=[{"a": [], "b": "body", "bonus": 10, "kind": "invalid"}]),
    lambda r: r.update(relationships=[{"a": "body", "b": "missing", "bonus": 10, "kind": "invalid"}]),
])
def test_invalid_evaluator_outputs_fail_explicitly(monkeypatch, mutation):
    with pytest.raises(ValueError):
        call(monkeypatch, mutation)


def test_unknown_evaluator_fails_without_loading_module(monkeypatch):
    monkeypatch.setattr(evaluation, "import_module", lambda name: pytest.fail("must not load unknown evaluator"))
    with pytest.raises(ValueError, match="unknown evaluator"):
        evaluation.evaluate("missing", {}, "task", "", candidates())


def test_explicit_null_source_metadata_cannot_be_deleted():
    original = candidates()
    original["candidates"][0]["partial"] = None
    changed = deepcopy(original)
    del changed["candidates"][0]["partial"]
    with pytest.raises(ValueError, match="protected"):
        evaluation._validate(original, changed)
