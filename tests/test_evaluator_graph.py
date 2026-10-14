from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from contextfish.evaluator_graph import EVALUATOR_VERSION, evaluate


def _candidate(
    ident: str,
    *,
    kind: str = "function",
    role: str = "source",
    value: int = 40,
    covers: list[str] | None = None,
    conflicts: list[str] | None = None,
) -> dict:
    return {
        "id": ident,
        "path": f"src/{ident}.py",
        "kind": kind,
        "role": role,
        "start_line": 4,
        "end_line": 10,
        "text": f"def {ident}():\n    return 1\n",
        "source_hash": f"sha-{ident}",
        "cost": 13,
        "value": value,
        "covers": list(covers or []),
        "mandatory": False,
        "conflicts": list(conflicts or []),
        "reasons": ["matches task terms: compute"],
    }


def _bundle_score(candidates: list[dict], relationships: list[dict], selected: set[str]) -> int:
    chosen = [candidate for candidate in candidates if candidate["id"] in selected]
    covers = set().union(*(set(candidate["covers"]) for candidate in chosen)) if chosen else set()
    incident = {candidate["id"]: 0 for candidate in chosen}
    for edge in relationships:
        if edge["a"] in selected and edge["b"] in selected:
            incident[edge["a"]] = min(500, incident[edge["a"]] + edge["bonus"])
            incident[edge["b"]] = min(500, incident[edge["b"]] + edge["bonus"])
    return sum(candidate["value"] for candidate in chosen) + 100 * len(covers) + sum(incident.values()) // 2


def test_evaluate_adds_task_grounded_test_complement_and_preserves_source_fields() -> None:
    candidates = [
        _candidate("impl", value=180, covers=["compute", "total", "compute_total"]),
        _candidate("test", role="test", value=70, covers=["compute"]),
    ]
    retrieved = {"candidates": candidates, "relationships": [], "warnings": ["kept"]}
    index = {
        "relationships": [{
            "a": "test",
            "b": "impl",
            "kind": "test_reference",
            "confidence": "resolved_import_binding",
        }]
    }
    before = deepcopy(retrieved)

    result = evaluate(index, "compute_total", "", retrieved)

    assert retrieved == before
    assert [item["id"] for item in result["candidates"]] == ["impl", "test"]
    result_by_id = {item["id"]: item for item in result["candidates"]}
    for ident, original in ((item["id"], item) for item in candidates):
        scored = result_by_id[ident]
        for field in ("path", "kind", "role", "start_line", "end_line", "text", "source_hash",
                      "cost", "mandatory", "conflicts"):
            assert scored[field] == original[field]
        assert scored["value"] == original["value"]

    test = result_by_id["test"]
    assert {"test_reference:compute", "test_reference:total", "test_reference:compute_total"} <= set(test["covers"])
    assert any("does not establish that the test checks" in reason for reason in test["reasons"])
    assert result["relationships"] == [{
        "a": "test",
        "b": "impl",
        "bonus": 86,
        "kind": "test_reference",
        "confidence": "resolved_import_binding",
    }]
    assert result["warnings"] == ["kept"]
    assert result["scorer"]["graph_evaluator"]["version"] == EVALUATOR_VERSION
    assert result["scorer"]["graph_evaluator"]["causal_claim"] is False

    alone = _bundle_score(result["candidates"], result["relationships"], {"impl"})
    together = _bundle_score(result["candidates"], result["relationships"], {"impl", "test"})
    without_link = _bundle_score(result["candidates"], [], {"impl", "test"})
    assert together - without_link == 86
    assert together > alone


def test_unknown_partial_conflicting_and_non_candidate_edges_are_ignored() -> None:
    candidates = [
        _candidate("anchor", value=220, covers=["normalize"], conflicts=["blocked"]),
        _candidate("blocked", covers=["normalize"]),
        _candidate("partial", covers=["normalize"]),
        _candidate("unrelated"),
    ]
    candidates[2]["partial"] = True
    edges = [
        {"a": "anchor", "b": "blocked", "kind": "references", "confidence": "resolved_import_binding"},
        {"a": "anchor", "b": "partial", "kind": "references", "confidence": "resolved_import_binding"},
        {"a": "anchor", "b": "unrelated", "kind": "references", "confidence": "unknown"},
        {"a": "anchor", "b": "outside", "kind": "references", "confidence": "resolved_import_binding"},
        {"a": "anchor", "b": "unrelated", "kind": "references"},
    ]

    result = evaluate({"relationships": edges}, "normalize", "", {"candidates": candidates})

    assert result["relationships"] == []
    assert [item["id"] for item in result["candidates"]] == ["anchor", "blocked", "partial", "unrelated"]


def test_relationships_are_sparse_and_hub_rewards_stay_bounded() -> None:
    center = _candidate("center", value=240, covers=["normalize"])
    leaves = [_candidate(f"leaf{i}") for i in range(8)]
    candidates = [center, *leaves]
    edges = [
        {
            "a": "center",
            "b": leaf["id"],
            "kind": "references",
            "confidence": "resolved_import_binding",
        }
        for leaf in leaves
    ]

    result = evaluate({"relationships": edges}, "normalize", "", {"candidates": candidates})

    assert len(result["relationships"]) == 3
    center_bonus = sum(edge["bonus"] for edge in result["relationships"] if edge["a"] == "center" or edge["b"] == "center")
    assert center_bonus <= 192
    assert all(edge["bonus"] == 60 for edge in result["relationships"])
    assert all(edge["a"] in {item["id"] for item in candidates} for edge in result["relationships"])
    assert all(edge["b"] in {item["id"] for item in candidates} for edge in result["relationships"])


def test_import_links_require_an_import_or_include_candidate() -> None:
    candidates = [
        _candidate("left", value=180, covers=["normalize"]),
        _candidate("right", covers=["normalize"]),
    ]
    edges = [{
        "a": "left",
        "b": "right",
        "kind": "imports",
        "confidence": "static",
    }]

    result = evaluate({"relationships": edges}, "normalize", "", {"candidates": candidates})

    assert result["relationships"] == []
