from __future__ import annotations

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.selection_quality import (
    DEFAULT_TASKS,
    _load_spec,
    candidate_problem_fingerprint,
    evidence_metrics,
)


def test_evidence_recall_requires_path_and_source_predicates_and_weights_correctly():
    selected = [
        {
            "id": "impl-span",
            "path": "src/policy.py",
            "kind": "function",
            "start_line": 10,
            "end_line": 15,
            "text": "def normalize_window(value):\n    return min(max(value, 0), 100)\n",
        },
        {
            "id": "wrong-file",
            "path": "docs/policy.md",
            "kind": "file",
            "start_line": 1,
            "end_line": 1,
            "text": "def normalize_window(value): return min(max(value, 0), 100)\n",
        },
    ]
    requirements = [
        {
            "id": "implementation",
            "weight": 2,
            "path": "src/policy.py",
            "symbols": ["normalize_window", "min(max(value, 0), 100)"],
            "span": {"start_line": 11, "end_line": 12, "mode": "overlap"},
        },
        {"id": "regression-test", "weight": 3, "path": "tests/test_policy.py", "symbols": ["test_clamps_negative"]},
    ]

    result = evidence_metrics(selected, requirements)

    assert result["matched_ids"] == ["implementation"]
    assert result["missed_ids"] == ["regression-test"]
    assert result["unweighted_recall"] == pytest.approx(0.5)
    assert result["weighted_recall"] == pytest.approx(2 / 5)
    assert result["requirements"][0]["matched_snippet_ids"] == ["impl-span"]


def test_evidence_requirement_cannot_award_credit_for_path_or_whole_file_alone():
    whole_file = [{
        "id": "whole-file",
        "path": "src/engine.py",
        "kind": "file",
        "start_line": 1,
        "end_line": 900,
        "text": "unrelated file text",
    }]
    with pytest.raises(ValueError, match="path-only match"):
        evidence_metrics(whole_file, [{"id": "engine", "path": "src/engine.py"}])

    result = evidence_metrics(
        whole_file,
        [{"id": "engine-call", "path": "src/engine.py", "symbols": ["evaluate_position"]}],
    )
    assert result["unweighted_recall"] == 0


def test_candidate_problem_fingerprint_ignores_selector_and_resource_limits_only():
    problem = {
        "schema": "contextfish.select.v1",
        "selector": "greedy",
        "budget": 100,
        "limits": {"max_nodes": 10},
        "candidates": [{"id": "a", "cost": 10, "value": 3, "covers": ["x"], "mandatory": False, "conflicts": []}],
        "relationships": [],
    }
    other_arm = {**problem, "selector": "beam", "limits": {"max_nodes": 900, "beam_width": 4}}
    changed_budget = {**other_arm, "budget": 99}
    changed_candidate = {**other_arm, "candidates": [{**problem["candidates"][0], "cost": 11}]}

    assert candidate_problem_fingerprint(problem) == candidate_problem_fingerprint(other_arm)
    assert candidate_problem_fingerprint(problem) != candidate_problem_fingerprint(changed_budget)
    assert candidate_problem_fingerprint(problem) != candidate_problem_fingerprint(changed_candidate)


def test_preregistered_tasks_have_unique_path_and_symbol_or_span_requirements():
    spec = _load_spec(DEFAULT_TASKS)
    task_ids = [task["id"] for task in spec["tasks"]]
    assert len(task_ids) == len(set(task_ids))
    assert {"rank", "greedy", "beam"} == set(spec["selectors"])
    for task in spec["tasks"]:
        for requirement in task["evidence"]:
            assert requirement["path"]
            assert requirement.get("symbols") or requirement.get("literals") or requirement.get("span")
    assert any(task.get("expected_error") for task in spec["tasks"])

