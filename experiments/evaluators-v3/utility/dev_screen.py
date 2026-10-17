"""Small no-history screen over the authorized generated DEVELOPMENT specs.

This screen asks one narrow question: does the evaluator invent utility when
no actual trajectory evidence is available? It is not an agent benchmark and
does not use confirmation or heldout cases.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from utility import evaluate


ROOT = Path(__file__).resolve().parents[3]
SPEC_PATHS = (
    ROOT / "docs/evidence/evaluator-loop/fresh-specs/development.cases.json",
    ROOT / "docs/evidence/evaluator-loop/round2-specs/development.cases.json",
)


def _terms(text: str) -> list[str]:
    return re.findall(r"[A-Za-z_][A-Za-z_0-9]*", text.casefold())


def _candidate(case_id: str, path: str, source: str, query: set[str]) -> dict:
    words = set(_terms(source))
    cost = max(1, len(_terms(source)) + 2)
    overlap = len(words & query)
    value = round(1000 * overlap / max(1, len(query)))
    source_hash = hashlib.sha256(source.encode("utf-8")).hexdigest()
    return {
        "id": f"{case_id}:{source_hash[:16]}",
        "path": path,
        "start_line": 1,
        "end_line": max(1, source.count("\n") + 1),
        "text": source,
        "sha256": source_hash,
        "kind": "file",
        "cost": cost,
        "mandatory": False,
        "pinned": False,
        "conflicts": [],
        "value": value,
        "covers": [],
        "reasons": [],
    }


def _select(candidates: list[dict], budget: int) -> list[dict]:
    selected = []
    used = 0
    for candidate in sorted(
        candidates,
        key=lambda item: (-item["value"] / item["cost"], item["id"]),
    ):
        if used + candidate["cost"] <= budget:
            selected.append(candidate)
            used += candidate["cost"]
    return selected


def _case_result(case: dict, suite_path: Path) -> dict[str, Any]:
    query = set(_terms(" ".join((case.get("task", ""), case.get("diagnostics", "")))))
    candidates = [
        _candidate(case["id"], path, source, query)
        for path, source in sorted(case.get("files", {}).items())
    ]
    pack = {
        "candidates": candidates,
        "relationships": [],
        "scorer": {"name": "generic-development-screen-baseline"},
    }
    before = {candidate["id"]: candidate["value"] for candidate in candidates}
    result = evaluate(None, case.get("task", ""), case.get("diagnostics", ""), pack)
    after = {candidate["id"]: candidate["value"] for candidate in result["candidates"]}
    baseline_selected = _select(candidates, case.get("budget", 0))
    utility_selected = _select(result["candidates"], case.get("budget", 0))
    baseline_paths = {candidate["path"] for candidate in baseline_selected}
    utility_paths = {candidate["path"] for candidate in utility_selected}

    def evidence_weight(paths: set[str]) -> int:
        return sum(
            int(item.get("weight", 0))
            for item in case.get("evidence", [])
            if item.get("path") in paths
        )

    def negative_weight(paths: set[str]) -> int:
        return sum(
            int(item.get("weight", 0))
            for item in case.get("negative_evidence", [])
            if item.get("path") in paths
        )

    return {
        "suite": suite_path.relative_to(ROOT).as_posix(),
        "case_id": case["id"],
        "candidate_count": len(candidates),
        "budget": case.get("budget"),
        "baseline_cost": sum(item["cost"] for item in baseline_selected),
        "utility_cost": sum(item["cost"] for item in utility_selected),
        "baseline_weighted_evidence": evidence_weight(baseline_paths),
        "utility_weighted_evidence": evidence_weight(utility_paths),
        "baseline_negative_evidence_selected": negative_weight(baseline_paths),
        "utility_negative_evidence_selected": negative_weight(utility_paths),
        "value_changes_without_trajectory": sum(before[key] != after[key] for key in before),
    }


def screen() -> dict[str, Any]:
    rows = []
    for path in SPEC_PATHS:
        suite = json.loads(path.read_text())
        if suite.get("split") != "development" or suite.get("generated_not_real_heldout") is not True:
            raise ValueError(f"unexpected or non-development fixture suite: {path}")
        rows.extend(_case_result(case, path) for case in suite.get("cases", []))
    return {
        "schema": "contextfish.utility.dev-screen.v1",
        "purpose": "no-history abstention smoke screen only; not agent utility or heldout evaluation",
        "specs": [
            {
                "path": path.relative_to(ROOT).as_posix(),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            for path in SPEC_PATHS
        ],
        "case_count": len(rows),
        "all_values_unchanged_without_trajectory": all(
            row["value_changes_without_trajectory"] == 0 for row in rows
        ),
        "all_selection_metrics_match_baseline": all(
            row["baseline_cost"] == row["utility_cost"]
            and row["baseline_weighted_evidence"] == row["utility_weighted_evidence"]
            and row["baseline_negative_evidence_selected"] == row["utility_negative_evidence_selected"]
            for row in rows
        ),
        "aggregate": {
            "baseline_weighted_evidence": sum(row["baseline_weighted_evidence"] for row in rows),
            "utility_weighted_evidence": sum(row["utility_weighted_evidence"] for row in rows),
            "baseline_negative_evidence_selected": sum(row["baseline_negative_evidence_selected"] for row in rows),
            "utility_negative_evidence_selected": sum(row["utility_negative_evidence_selected"] for row in rows),
            "baseline_cost": sum(row["baseline_cost"] for row in rows),
            "utility_cost": sum(row["utility_cost"] for row in rows),
        },
        "cases": rows,
    }


if __name__ == "__main__":
    print(json.dumps(screen(), indent=2, sort_keys=True))
