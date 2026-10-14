from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from contextfish.evaluator_calibrated import EVALUATOR_VERSION, evaluate  # noqa: E402


def _candidate(ident: str, path: str, kind: str, text: str, value: int, cost: int) -> dict:
    return {
        "id": ident,
        "path": path,
        "kind": kind,
        "start_line": 1,
        "end_line": text.count("\n") or 1,
        "text": text,
        "value": value,
        "covers": ["archive", "reply"],
        "mandatory": False,
        "reasons": ["baseline reason"],
        "conflicts": [],
        "cost": cost,
        "sha256": f"hash-{ident}",
    }


def test_calibrated_evaluator_reranks_without_changing_candidate_problem_inputs():
    source = _candidate(
        "code", "src/routes.py", "function",
        "def resolve_archive_mode():\n    return MOSAIC_REPLY\n", 150, 99,
    )
    decoy = _candidate(
        "docs", "docs/catalog.md", "text",
        "The catalog default describes archive mode and reply.\n", 500, 15,
    )
    source["conflicts"] = ["docs"]
    decoy["conflicts"] = ["code"]
    relationship = {
        "a": "code", "b": "docs", "kind": "references",
        "confidence": "resolved_import_binding", "bonus": 40,
    }
    index = {"snippets": deepcopy([source, decoy]), "relationships": [relationship]}
    retrieved = {
        "candidates": [source, decoy],
        "relationships": [relationship],
        "scorer": {"version": "baseline.v1"},
    }
    original = deepcopy(retrieved)

    result = evaluate(index, "Resolve archive mode and catalog reply in the source.", "", retrieved)

    values = {candidate["id"]: candidate["value"] for candidate in result["candidates"]}
    assert values["code"] > values["docs"]
    assert all(isinstance(value, int) and 0 <= value <= 1000 for value in values.values())
    assert [candidate["id"] for candidate in result["candidates"]] == ["code", "docs"]
    assert retrieved == original
    assert result["relationships"] == original["relationships"]
    assert result["scorer"]["version"] == EVALUATOR_VERSION
    assert result["scorer"]["retrieval_version"] == "baseline.v1"
    assert result["scorer"]["evaluator"]["training_cases"] == 12
    assert result["scorer"]["evaluator"]["scores_are_probabilities"] is False
    assert result["scorer"]["evaluator"]["stage"] == "stage-1-source-evidence-screen"
    for old, new in zip(original["candidates"], result["candidates"]):
        assert new is not old
        for key in old.keys() - {"value", "reasons"}:
            assert new[key] == old[key]
        assert "baseline reason" in new["reasons"]
        assert len(new["reasons"]) == len(set(new["reasons"]))


def test_cost_does_not_change_the_source_task_score_and_mandatory_value_is_retained():
    optional = _candidate(
        "source", "src/routes.py", "function",
        "def resolve_archive_mode():\n    return MOSAIC_REPLY\n", 150, 10,
    )
    mandatory = _candidate("pin", "docs/pinned.md", "file", "Pinned contract.\n", 0, 400)
    mandatory["mandatory"] = True
    index = {"snippets": [optional, mandatory]}

    first = evaluate(index, "Resolve archive mode and catalog reply in source.", "", {
        "candidates": [optional, mandatory], "relationships": [],
    })
    higher_cost = deepcopy([optional, mandatory])
    higher_cost[0]["cost"] = 9000
    second = evaluate(index, "Resolve archive mode and catalog reply in source.", "", {
        "candidates": higher_cost, "relationships": [],
    })

    first_values = {candidate["id"]: candidate["value"] for candidate in first["candidates"]}
    second_values = {candidate["id"]: candidate["value"] for candidate in second["candidates"]}
    assert first_values == second_values
    assert first_values["pin"] == 0
    assert second["candidates"][0]["cost"] == 9000


def test_rejects_invalid_baseline_values():
    candidate = _candidate("bad", "src/bad.py", "function", "def f(): pass\n", 1001, 3)
    with pytest.raises(ValueError, match="integer range 0..1000"):
        evaluate({"snippets": [candidate]}, "task", "", {"candidates": [candidate]})
