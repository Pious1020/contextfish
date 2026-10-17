#!/usr/bin/env python3
"""Conservative fixed-pool probe for source-derived implementation focus.

This diagnostic compares the current structure scorer with one prototype that
promotes an affordable complete body only when a rare definition name appears
in task text or an exact assignment from the task appears in executable body
source. It never changes candidate membership or provenance.

Run with:
    uv run --extra dev --extra chess python bench/evaluator_focus_prototype.py
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any

from contextfish.core import select
from contextfish.evaluator_focus import (
    EVALUATOR_VERSION as VERSION,
    _PARAMETERS as PARAMETERS,
    evaluate as production_focus_evaluate,
)
from contextfish.evaluator_structure import evaluate as structure_evaluate
from contextfish.indexer import build_index
from contextfish.rendering import HEADER, render_snippet
from contextfish.retrieval import retrieve
from contextfish.tokenizer import TokenCounter


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FROZEN_BASE = Path("/tmp/contextfish-bm25-frozen-base")

PUBLIC_TASKS = (
    {
        "id": "more-itertools-1304",
        "manifest": ROOT / "bench/manifests/more-itertools-1304.json",
        "git_source": DEFAULT_FROZEN_BASE / "more-itertools.git",
        "repo_url": "https://github.com/more-itertools/more-itertools.git",
        "body_path": "more_itertools/more.py",
        "body_symbol": "ichunked",
        "source_markers": ["rest = islice(iterator, n - 1)", "yield chain([first], rest, cache)"],
        "context_budget": 2000,
    },
    {
        "id": "psf__requests-1963",
        "manifest": ROOT / "bench/manifests/requests-1963.native.json",
        "git_source": DEFAULT_FROZEN_BASE / "requests.git",
        "repo_url": "https://github.com/psf/requests.git",
        "body_path": "requests/sessions.py",
        "body_symbol": "resolve_redirects",
        "source_markers": ["if (resp.status_code == codes.see_other", "prepared_request.method = method", "yield resp"],
        "context_budget": 2000,
    },
    {
        "id": "psf__requests-2317",
        "manifest": ROOT / "bench/manifests/requests-2317.native.json",
        "git_source": DEFAULT_FROZEN_BASE / "requests.git",
        "repo_url": "https://github.com/psf/requests.git",
        "body_path": "requests/sessions.py",
        "body_symbol": "request",
        "source_markers": ["method = builtin_str(method)", "method = method.upper()", "self.send(prep, **send_kwargs)"],
        "context_budget": 2000,
    },
)


def _candidate_cost(candidate: dict[str, Any], counter: TokenCounter) -> int:
    value = candidate.get("cost")
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return max(1, counter.count(render_snippet(candidate)) + 2)


def evaluate_focus(
    index: dict[str, Any],
    task: str,
    diagnostics: str,
    retrieved: dict[str, Any],
    *,
    context_budget: int | None = None,
) -> dict[str, Any]:
    """Apply a conservative focus policy to the structure evaluator's result.

    ``context_budget`` is optional available material-context capacity after
    the rendered header and mandatory pinned snippets. It is used only to
    decide whether a full focus body can fit; it is not changed or used to
    mutate the fixed candidate pool. If omitted, the function also checks an
    optional integer ``retrieved["context_budget"]`` field.
    """
    payload = copy.deepcopy(retrieved)
    if context_budget is not None:
        payload["context_budget"] = context_budget
    return production_focus_evaluate(index, task, diagnostics, payload)



def _cost_candidates(candidates: list[dict[str, Any]], counter: TokenCounter) -> None:
    for candidate in candidates:
        candidate["cost"] = max(1, counter.count(render_snippet(candidate)) + 2)


def _candidate_contract_digest(result: dict[str, Any]) -> str:
    candidates = []
    for item in result.get("candidates", []):
        candidates.append({
            key: value for key, value in item.items()
            if key not in {"value", "covers", "reasons"}
        })
    payload = {"candidates": candidates}
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def _selected_ids(result: dict[str, Any], budget: int, selector: str) -> list[str]:
    counter = TokenCounter()
    request = {
        "schema": "contextfish.select.v1",
        "selector": selector,
        "budget": max(0, budget - counter.count(HEADER)),
        "candidates": copy.deepcopy(result["candidates"]),
        "relationships": copy.deepcopy(result.get("relationships", [])),
        "limits": {"beam_width": 16, "max_nodes": 10000, "deadline_ms": 1000},
    }
    return list(select(request).get("selected", []))


def _archive_public_tree(git_dir: Path, commit: str, target: Path) -> None:
    prefix = ["git", f"--git-dir={git_dir}"]
    subprocess.run([*prefix, "cat-file", "-e", f"{commit}^{{commit}}"], check=True, capture_output=True)
    archive = subprocess.run([*prefix, "archive", "--format=tar", commit], check=True, capture_output=True).stdout
    target.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as tar:
        for member in tar.getmembers():
            path = Path(member.name)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError(f"unsafe archived path: {member.name}")
        if "filter" in tarfile.TarFile.extractall.__code__.co_varnames:
            tar.extractall(target, filter="data")
        else:
            for member in tar.getmembers():
                if member.issym() or member.islnk():
                    continue
                if member.isdir() or member.isfile():
                    tar.extract(member, target)
    _git_init(target)


def _git_init(target: Path) -> None:
    subprocess.run(["git", "-C", str(target), "init", "--quiet"], check=True)
    subprocess.run(["git", "-C", str(target), "add", "--all"], check=True)
    subprocess.run([
        "git", "-C", str(target), "-c", "user.name=Contextfish Probe",
        "-c", "user.email=probe@example.invalid", "commit", "--quiet", "-m", "probe source",
    ], check=True)


def _materialize_case(case: dict[str, Any], target: Path) -> None:
    for rel, content in case.get("files", {}).items():
        path = Path(rel)
        if path.is_absolute() or ".." in path.parts or not isinstance(content, str):
            raise ValueError(f"unsafe development source path: {rel}")
        destination = target / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(content, encoding="utf-8")
    _git_init(target)


def _public_source_check(root: Path, case: dict[str, Any]) -> dict[str, Any]:
    source = (root / case["body_path"]).read_text(encoding="utf-8", errors="replace")
    markers = case["source_markers"]
    return {
        "path": case["body_path"],
        "definition_name": case["body_symbol"],
        "all_source_markers_found": all(marker in source for marker in markers),
        "source_markers_found": {marker: marker in source for marker in markers},
    }


def _run_case(
    *, case_id: str, task: str, diagnostics: str, budget: int, index: dict[str, Any],
    counter: TokenCounter, provenance: dict[str, Any], source_check: dict[str, Any] | None = None,
) -> dict[str, Any]:
    retrieved = retrieve(index, task, diagnostics)
    _cost_candidates(retrieved["candidates"], counter)
    before_digest = _candidate_contract_digest(retrieved)
    baseline = structure_evaluate(index, task, diagnostics, retrieved)
    mandatory_cost = sum(
        _candidate_cost(item, counter)
        for item in retrieved["candidates"]
        if item.get("mandatory") is True
    )
    available_context = max(0, budget - counter.count(HEADER) - mandatory_cost)
    focus_input = copy.deepcopy(retrieved)
    focus_input["context_budget"] = available_context
    prototype = production_focus_evaluate(index, task, diagnostics, focus_input)
    after_digest = _candidate_contract_digest(prototype)

    info = prototype.get("focus_evaluator", {})
    focus_ids = set(info.get("affordable_focus_body_ids", []))
    baseline_selected = _selected_ids(baseline, budget, "greedy")
    prototype_selected = _selected_ids(prototype, budget, "greedy")
    by_id = {item.get("id"): item for item in prototype.get("candidates", [])}
    return {
        "id": case_id,
        "provenance": provenance,
        "budget": budget,
        "candidate_count": len(prototype.get("candidates", [])),
        "candidate_contract_preserved_including_cost": before_digest == after_digest,
        "candidate_pool_digest": before_digest,
        "source_check": source_check,
        "focus": {
            "rare_definition_names": info.get("task_rare_definition_names", {}),
            "assignment_anchors": info.get("task_assignment_anchors", []),
            "body_ids_in_fixed_pool": sorted(
                set(info.get("affordable_focus_body_ids", []))
                | set(info.get("unaffordable_focus_body_ids", []))
            ),
            "affordable_body_ids": sorted(focus_ids),
            "unaffordable_body_ids": info.get("unaffordable_focus_body_ids", []),
            "fallback_reason": info.get("fallback_reason"),
            "relationship_policy": info.get("relationship_policy"),
        },
        "greedy_selection": {
            "baseline_selected_focus_body_ids": sorted(focus_ids & set(baseline_selected)),
            "prototype_selected_focus_body_ids": sorted(focus_ids & set(prototype_selected)),
            "baseline_selected_count": len(baseline_selected),
            "prototype_selected_count": len(prototype_selected),
            "focus_candidates": [
                {
                    "id": ident,
                    "path": by_id[ident].get("path"),
                    "qualified_name": by_id[ident].get("qualified_name"),
                    "kind": by_id[ident].get("kind"),
                    "cost": by_id[ident].get("cost"),
                    "baseline_structure_value": next(
                        (item.get("value") for item in baseline["candidates"] if item.get("id") == ident), None
                    ),
                    "prototype_value": by_id[ident].get("value"),
                }
                for ident in sorted(focus_ids)
            ],
        },
    }


def _run_adversarial_checks() -> dict[str, Any]:
    """Small source-text checks for the intended failure boundaries."""
    from contextfish.evaluator_structure import _is_complete_body

    body = {
        "id": "body", "kind": "function", "definition_kind": "function", "path": "m.py",
        "qualified_name": "resolve_anchor", "defined_symbols": ["resolve_anchor"], "start_line": 1,
        "end_line": 3, "signature": "def resolve_anchor(x):", "partial": False,
        "text": "def resolve_anchor(x):\n    return x + 1\n", "cost": 80, "value": 20,
        "covers": [], "reasons": [], "mandatory": False, "conflicts": [],
    }
    signature = {
        **body, "id": "signature", "kind": "signature", "definition_kind": "function",
        "end_line": 1, "text": "def resolve_anchor(x):\n", "cost": 10,
    }
    long_unrelated = {
        **body, "id": "long", "qualified_name": "unrelated_transform", "defined_symbols": ["unrelated_transform"],
        "signature": "def unrelated_transform(x):", "text": "def unrelated_transform(x):\n" + "    x = x + 1\n" * 50,
        "end_line": 51, "cost": 900,
    }
    comment_body = {
        **body, "id": "comment", "signature": "def comment_anchor(x):", "qualified_name": "comment_anchor",
        "defined_symbols": ["comment_anchor"],
        "text": "def comment_anchor(x):\n    # marker = exact_value()\n    return x\n", "cost": 60,
    }
    assignment_body = {
        **body, "id": "assignment", "signature": "def assignment_anchor(x):", "qualified_name": "assignment_anchor",
        "defined_symbols": ["assignment_anchor"],
        "text": "def assignment_anchor(x):\n    marker = exact_value()\n    return marker\n", "cost": 70,
    }
    pinned = {
        **body, "id": "pin", "kind": "file", "definition_kind": None, "qualified_name": None,
        "defined_symbols": [], "signature": None, "text": "# pinned source\n", "cost": 15,
        "mandatory": True, "value": 17, "covers": ["pin-label"], "reasons": ["pinned"],
    }

    def synthetic(
        candidates: list[dict[str, Any]], task: str, idx_snippets: list[dict[str, Any]],
        relationships: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        index = {"snippets": copy.deepcopy(idx_snippets)}
        retrieved = {
            "candidates": copy.deepcopy(candidates), "relationships": copy.deepcopy(relationships or []),
            "scorer": {"version": "test"},
        }
        return evaluate_focus(index, task, "", retrieved, context_budget=2000)

    exact_index = [copy.deepcopy(body), copy.deepcopy(signature), copy.deepcopy(long_unrelated)]
    long_unrelated_2 = {
        **long_unrelated, "id": "long2", "qualified_name": "unrelated_second", "defined_symbols": ["unrelated_second"],
        "signature": "def unrelated_second(x):", "text": "def unrelated_second(x):\n    return x\n", "cost": 40,
    }
    relation_inputs = [
        {"a": "body", "b": "long", "bonus": 40, "kind": "imports", "confidence": "static"},
        {"a": "long", "b": "long2", "bonus": 40, "kind": "imports", "confidence": "static"},
        {"a": "body", "b": "long2", "bonus": 40, "kind": "weak", "confidence": "guessed"},
    ]
    result = synthetic([copy.deepcopy(body), copy.deepcopy(signature), copy.deepcopy(long_unrelated), copy.deepcopy(long_unrelated_2)],
                       "Fix resolve_anchor with complete behavior", exact_index + [copy.deepcopy(long_unrelated_2)], relation_inputs)
    by_id = {item["id"]: item for item in result["candidates"]}
    assert by_id["body"]["value"] >= PARAMETERS["focus_value_floor"]
    assert by_id["signature"]["covers"] == []
    assert by_id["long"]["value"] == 0 and by_id["long"]["covers"] == []
    assert result["relationships"] == [relation_inputs[0]]

    assignment_index = [copy.deepcopy(assignment_body)]
    assignment_result = synthetic([copy.deepcopy(assignment_body)],
                                  "Handle this case:\nmarker = exact_value()", assignment_index)
    assignment_candidate = assignment_result["candidates"][0]
    assert assignment_candidate["value"] >= PARAMETERS["focus_value_floor"]
    assert "assignment_anchor" not in assignment_result["focus_evaluator"]["task_rare_definition_names"]

    comment_result = synthetic([copy.deepcopy(comment_body)],
                               "Handle this case:\nmarker = exact_value()", [copy.deepcopy(comment_body)])
    comment_candidate = comment_result["candidates"][0]
    assert comment_candidate["value"] < PARAMETERS["focus_value_floor"]
    assert comment_result["focus_evaluator"]["fallback_reason"] is not None

    stub = {
        **body, "id": "stub", "path": "m.pyi", "text": "def resolve_anchor(x): ...\n",
        "end_line": 1, "cost": 20,
    }
    stub_result = synthetic([copy.deepcopy(stub)], "Fix resolve_anchor", [copy.deepcopy(stub)])
    assert stub_result["focus_evaluator"]["fallback_reason"] is not None
    assert stub_result["focus_evaluator"]["matching_complete_body_count"] == 0

    pin_result = synthetic([copy.deepcopy(body), copy.deepcopy(pinned)],
                            "Fix resolve_anchor", [copy.deepcopy(body), copy.deepcopy(pinned)])
    pin_after = next(item for item in pin_result["candidates"] if item["id"] == "pin")
    assert pin_after["mandatory"] is True and pin_after["value"] == 17
    assert pin_after["covers"] == ["pin-label"] and pin_after["reasons"] == ["pinned"]
    return {
        "signature_vs_body": "passed",
        "unrelated_long_code": "passed",
        "assignment_comment_vs_executable_code": "passed",
        "declaration_stub_not_implementation": "passed",
        "unrelated_relationships_filtered": "passed",
        "mandatory_pin_preserved": "passed",
    }


def _development_cases(counter: TokenCounter) -> list[dict[str, Any]]:
    spec = json.loads((ROOT / "docs/evidence/evaluator-loop/fresh-specs/development.cases.json").read_text(encoding="utf-8"))
    results: list[dict[str, Any]] = []
    for case in spec.get("cases", []):
        if not isinstance(case, dict) or not isinstance(case.get("files"), dict):
            continue
        # Deliberately whitelist inputs and never read evidence, negative
        # evidence, relationship labels, or expected invariants.
        case_id = str(case.get("id", "unknown"))
        task = str(case.get("task", ""))
        diagnostics = str(case.get("diagnostics", ""))
        budget = int(case.get("budget", 2000))
        with tempfile.TemporaryDirectory(prefix="contextfish-focus-dev-") as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            _materialize_case(case, repo)
            started = time.perf_counter()
            index = build_index(repo)
            index_seconds = time.perf_counter() - started
            result = _run_case(
                case_id=case_id, task=task, diagnostics=diagnostics, budget=budget,
                index=index, counter=counter,
                provenance={"kind": "generated development source fixture", "index_seconds": round(index_seconds, 4)},
            )
            results.append(result)
    return results


def _public_cases(counter: TokenCounter, more_git_dir: Path, requests_git_dir: Path) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for task_def in PUBLIC_TASKS:
        source_git = more_git_dir if task_def["id"].startswith("more-") else requests_git_dir
        if not source_git.exists():
            raise SystemExit(f"missing exact-base Git object database: {source_git}")
        manifest = json.loads(task_def["manifest"].read_text(encoding="utf-8"))
        manifest_task = next(item for item in manifest["tasks"] if item["id"] == task_def["id"])
        commit = manifest_task["base_commit"]
        with tempfile.TemporaryDirectory(prefix="contextfish-focus-public-") as tmp:
            repo = Path(tmp) / "repo"
            _archive_public_tree(source_git, commit, repo)
            started = time.perf_counter()
            index = build_index(repo)
            index_seconds = time.perf_counter() - started
            source_check = _public_source_check(repo, task_def)
            results.append(_run_case(
                case_id=task_def["id"],
                task=manifest_task["task"],
                diagnostics=manifest_task.get("diagnostics", ""),
                budget=int(task_def["context_budget"]),
                index=index,
                counter=counter,
                provenance={
                    "kind": "public manifest task at exact pinned base commit",
                    "repository": task_def["repo_url"],
                    "base_commit": commit,
                    "index_seconds": round(index_seconds, 4),
                },
                source_check=source_check,
            ))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--more-git-dir", type=Path, default=DEFAULT_FROZEN_BASE / "more-itertools.git")
    parser.add_argument("--requests-git-dir", type=Path, default=DEFAULT_FROZEN_BASE / "requests.git")
    parser.add_argument("--skip-development", action="store_true")
    parser.add_argument("--skip-public", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    counter = TokenCounter()
    output = {
        "schema": "contextfish.evaluator-focus-prototype-probe.v1",
        "hypothesis": (
            "Within a fixed retrieved pool, a rare exact definition name or exact executable assignment can identify a useful complete body; "
            "structure-only utility elsewhere can then be reduced enough to let that body compete under cost constraints."
        ),
        "limitations": [
            "This is a generic source-aware heuristic, not proof that the focused body contains or fixes the reported behavior.",
            "It cannot recover implementation bodies omitted from the fixed retrieval pool.",
            "A rare symbol mentioned for comparison can still be focused unless the existing BM25 explicit exclusion policy recognizes that clause.",
            "Source-exact assignment anchoring is lexical and does not establish runtime semantics.",
        ],
        "method": {
            "evaluator_version": VERSION,
            "candidate_pool_expanded": False,
            "candidate_scores_and_existing_relationships_changed_only": True,
            "source_imported_or_executed": False,
            "development_case_evidence_fields_read": False,
            "native_attempt_or_confirmation_data_read": False,
            "public_sources": "exact manifest base commits archived from local bare Git object stores",
            "cost": "TokenCounter.count(render_snippet(candidate)) + 2, calculated before scorer comparison",
            "selector": "greedy with HEADER reserve, same candidates, IDs, exact costs, pins, conflicts, and relationships",
            "adversarial_checks": _run_adversarial_checks(),
        },
        "parameters": PARAMETERS,
        "development_cases": [] if args.skip_development else _development_cases(counter),
        "public_cases": [] if args.skip_public else _public_cases(counter, args.more_git_dir, args.requests_git_dir),
    }
    rendered = json.dumps(output, indent=2, sort_keys=True)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)


if __name__ == "__main__":
    main()
