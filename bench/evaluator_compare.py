"""Controlled comparison of Contextfish candidate evaluators.

Every evaluator sees the same materialized source tree and costed candidate
pool. Greedy and beam run on every case; stockfish runs on a frozen, stratified
subset. The generated confirmation split is only readable after a code/data
freeze marker has been written.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
import time
from typing import Any, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from contextfish.benchmark import _pipeline_versions  # noqa: E402
from contextfish.evaluation import EVALUATORS, pool_fingerprint  # noqa: E402
from contextfish.indexer import build_index  # noqa: E402
from contextfish.packing import pack  # noqa: E402
from contextfish.rendering import HEADER, render, render_snippet, verify_sources  # noqa: E402
from contextfish.retrieval import retrieve  # noqa: E402
from contextfish.retrieval_global import RETRIEVERS, retrieve_global  # noqa: E402
from contextfish.tokenizer import TokenCounter  # noqa: E402

from bench.evaluator_fixtures import (  # noqa: E402
    CONFIRMATION_SPEC,
    DEV_SPEC,
    SPEC_DIR,
    implementation_fingerprint,
    freeze_manifest,
    materialize_split,
    read_spec,
    spec_paths,
    validate_freeze_marker,
)
from bench.selection_quality import evidence_metrics  # noqa: E402


REPORT_SCHEMA = "contextfish.evaluator-comparison.v1"
DEFAULT_EVALUATORS = ("baseline", "bm25", "structure", "graph", "calibrated")
DEFAULT_RETRIEVERS = ("baseline",)
ALLOWED_RETRIEVERS = RETRIEVERS
DEFAULT_SELECTORS = ("greedy", "beam")
STOCKFISH_SELECTORS = ("stockfish",)
STOCKFISH_CASE_SUFFIXES = ("-01", "-03")
DEFAULT_LIMITS = {
    "beam_width": 16,
    "max_nodes": 10000,
    "deadline_ms": 1000,
    "chess_nodes": 500,
    "chess_seed": 0,
    "chess_feature": "density",
    "chess_deadline_ms": 10000,
}


def _canonical(value: Any) -> bytes:
    # Match packing's default JSON encoding exactly for objective fingerprints.
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _source_pool_fingerprint(base_candidates: Sequence[Mapping[str, Any]], problem: Mapping[str, Any]) -> str:
    """Rebuild the immutable source/cost/constraint fingerprint independently."""

    problem_candidates = problem.get("candidates")
    if not isinstance(problem_candidates, list):
        raise ValueError("selection problem has no candidate list")
    problem_by_id = {candidate.get("id"): candidate for candidate in problem_candidates if isinstance(candidate, dict)}
    source_by_id = {candidate.get("id"): candidate for candidate in base_candidates if isinstance(candidate, dict)}
    if len(problem_by_id) != len(problem_candidates) or set(problem_by_id) != set(source_by_id):
        raise ValueError("evaluator changed the fixed candidate IDs")
    merged = []
    for ident in sorted(source_by_id):
        source = dict(source_by_id[ident])
        treatment = problem_by_id[ident]
        for key in ("cost", "mandatory", "conflicts"):
            if key not in treatment:
                raise ValueError(f"selection problem omitted protected candidate field {key}")
            source[key] = treatment[key]
        merged.append(source)
    return pool_fingerprint(merged)


def _objective_candidate_fingerprint(pack_result: Mapping[str, Any]) -> str:
    problem = pack_result.get("selection_problem")
    if not isinstance(problem, dict):
        raise ValueError("pack omitted selection_problem")
    expected = pack_result.get("candidate_problem_sha256")
    candidate_problem = {key: value for key, value in problem.items() if key not in {"selector", "limits"}}
    actual = _sha256(_canonical(candidate_problem))
    if expected != actual:
        raise ValueError("candidate_problem_sha256 does not match the objective inputs")
    return actual


def _endpoint_ids(candidates: Sequence[Mapping[str, Any]], endpoint: Mapping[str, Any]) -> set[str]:
    path, symbol = endpoint.get("path"), endpoint.get("symbol")
    if not isinstance(path, str) or not isinstance(symbol, str):
        raise ValueError("relationship evidence endpoints need path and symbol")
    found = set()
    for candidate in candidates:
        if candidate.get("path") != path:
            continue
        # Relationship endpoints name definitions, not arbitrary mentions.
        # `symbols` and source text also contain references, comments, and
        # docstrings (especially in fallback and whole-file candidates), so
        # only the indexer's exact definition metadata can establish identity.
        definitions = candidate.get("defined_symbols", [])
        if isinstance(definitions, list) and symbol in definitions:
            found.add(str(candidate["id"]))
    return found


def relationship_metrics(
    selected: Sequence[Mapping[str, Any]],
    base_candidates: Sequence[Mapping[str, Any]],
    problem: Mapping[str, Any],
    expectations: Sequence[Mapping[str, Any]],
) -> dict[str, Any] | None:
    if not expectations:
        return None
    selected_ids = {item.get("id") for item in selected}
    candidate_ids = {item.get("id") for item in base_candidates}
    edges = problem.get("relationships", [])
    if not isinstance(edges, list):
        raise ValueError("selection problem relationships must be an array")
    checked = []
    for requirement in expectations:
        left = _endpoint_ids(base_candidates, requirement["a"])
        right = _endpoint_ids(base_candidates, requirement["b"])
        kind = requirement.get("kind")
        endpoints_available = bool(left and right)
        edge_present = endpoints_available and any(
            edge.get("kind") == kind
            and ((edge.get("a") in left and edge.get("b") in right)
                 or (edge.get("a") in right and edge.get("b") in left))
            for edge in edges if isinstance(edge, dict)
        )
        left_selected = bool(left & selected_ids)
        right_selected = bool(right & selected_ids)
        checked.append({
            "id": requirement.get("id"),
            "kind": kind,
            "endpoints_available_in_fixed_pool": endpoints_available,
            "edge_present": edge_present,
            "both_endpoints_selected": left_selected and right_selected,
            "matched": edge_present and left_selected and right_selected,
            "left_candidate_ids": sorted(left & candidate_ids),
            "right_candidate_ids": sorted(right & candidate_ids),
        })
    matched = sum(bool(item["matched"]) for item in checked)
    return {
        "requirement_count": len(checked),
        "matched_count": matched,
        "recall": matched / len(checked),
        "requirements": checked,
    }


def _fixture_context(
    repo: Path,
    task: Mapping[str, Any],
    *,
    retriever: str = "baseline",
    counter: TokenCounter | None = None,
) -> tuple[dict[str, Any], dict[str, Any], float]:
    if retriever not in ALLOWED_RETRIEVERS:
        raise ValueError(f"unknown retriever {retriever!r}; choose from {', '.join(ALLOWED_RETRIEVERS)}")
    started = time.monotonic()
    index = build_index(repo)
    diagnostics = task.get("diagnostics", "")
    pins = task.get("pins", [])
    baseline = retrieve(index, task["task"], diagnostics, pins)
    if retriever == "bm25-global":
        retrieved = retrieve_global(
            index,
            task["task"],
            diagnostics,
            pins,
            counter or TokenCounter(),
            baseline=baseline,
        )
    else:
        retrieved = baseline
    return index, retrieved, time.monotonic() - started


def _cost_fixed_candidates(
    candidates: Sequence[Mapping[str, Any]],
    budget: int,
    counter: TokenCounter,
) -> list[dict[str, Any]]:
    """Apply pack's deterministic source-cost rule before evaluator treatment."""

    fixed = [dict(candidate) for candidate in candidates]
    for candidate in fixed:
        candidate["cost"] = max(1, counter.count(render_snippet(candidate)) + 2)
    mandatory = [candidate for candidate in fixed if candidate.get("mandatory")]
    selector_budget = max(0, budget - counter.count(HEADER))
    if sum(candidate["cost"] for candidate in mandatory) > selector_budget:
        for candidate in mandatory:
            candidate["cost"] = max(1, counter.count(render_snippet(candidate)))
    return fixed


def _fixed_pool_manifest(
    task: Mapping[str, Any],
    retriever: str,
    retrieved: Mapping[str, Any],
    candidates: Sequence[Mapping[str, Any]],
    retrieval_seconds: float,
) -> dict[str, Any]:
    fixed_fields = (
        "id", "path", "start_line", "end_line", "text", "sha256", "kind",
        "symbols", "fallback", "partial", "window", "window_count", "role",
        "cost", "mandatory", "conflicts",
    )
    fixed_candidates = [
        {key: candidate[key] for key in fixed_fields if key in candidate}
        for candidate in sorted(candidates, key=lambda item: item["id"])
    ]
    total_cost = sum(int(candidate["cost"]) for candidate in candidates)
    mandatory_cost = sum(int(candidate["cost"]) for candidate in candidates if candidate.get("mandatory"))
    return {
        "task_id": task["id"],
        "retriever": retriever,
        "retrieval_policy": retrieved.get("retrieval_policy", {"name": retriever}),
        "retrieval_seconds": retrieval_seconds,
        "candidate_count": len(candidates),
        "total_cost": total_cost,
        "mandatory_cost": mandatory_cost,
        "candidate_pool_sha256": pool_fingerprint(candidates),
        "candidates": fixed_candidates,
    }


def _assert_fingerprint_scope(
    seen: dict[tuple[str, ...], str],
    key: tuple[str, ...],
    fingerprint: str,
    message: str,
) -> None:
    previous = seen.setdefault(key, fingerprint)
    if previous != fingerprint:
        raise ValueError(message)


def _verify_pack(
    packed: Mapping[str, Any],
    repo: Path,
    task: Mapping[str, Any],
    base_candidates: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    selected = packed.get("selected")
    if not isinstance(selected, list):
        raise ValueError("pack returned no selected snippets")
    verify_sources(repo, selected)
    counter = TokenCounter(packed.get("tokenizer"))
    rendered = render(selected)
    actual_tokens = counter.count(rendered)
    if actual_tokens != packed.get("tokens") or actual_tokens > task["budget"]:
        raise ValueError("rendered token count disagrees with pack or exceeds the frozen budget")
    problem = packed.get("selection_problem")
    if not isinstance(problem, dict):
        raise ValueError("pack returned no selection problem")
    source_fingerprint = _source_pool_fingerprint(base_candidates, problem)
    declared_pool = packed.get("candidate_pool_sha256")
    if source_fingerprint != declared_pool:
        raise ValueError("pack candidate pool fingerprint does not match fixed source IDs, content, costs, or constraints")
    positive = evidence_metrics(selected, task.get("evidence", []))
    pool_positive = evidence_metrics(base_candidates, task.get("evidence", []))
    negative = evidence_metrics(selected, task["negative_evidence"]) if task.get("negative_evidence") else None
    pool_negative = evidence_metrics(base_candidates, task["negative_evidence"]) if task.get("negative_evidence") else None
    relations = relationship_metrics(selected, base_candidates, problem, task.get("relationship_pairs", []))
    available_positive = set(pool_positive["matched_ids"])
    return {
        "tokens": actual_tokens,
        "source_verified": True,
        "rendered_sha256": _sha256(rendered.encode("utf-8")),
        "fixed_pool_sha256": source_fingerprint,
        "objective_sha256": _objective_candidate_fingerprint(packed),
        "positive_evidence": positive,
        "candidate_pool_evidence_availability": pool_positive,
        "missing_source_requirements": sorted(set(item["id"] for item in task.get("evidence", [])) - available_positive),
        "availability_limited_misses": sorted(set(positive["missed_ids"]) - available_positive),
        "negative_evidence": negative,
        "candidate_pool_negative_evidence_availability": pool_negative,
        "relationships": relations,
        "selected_ids": [item["id"] for item in selected],
        "selected_sources": [
            {
                "id": item["id"],
                "path": item["path"],
                "kind": item.get("kind"),
                "start_line": item["start_line"],
                "end_line": item["end_line"],
                "partial": bool(item.get("partial")),
                "sha256": item["sha256"],
            }
            for item in selected
        ],
    }


def _stockfish_ids(tasks: Sequence[Mapping[str, Any]]) -> list[str]:
    return sorted(
        task["id"] for task in tasks
        if any(task["id"].endswith(suffix) for suffix in STOCKFISH_CASE_SUFFIXES)
    )


def _write_jsonl(path: Path, record: Mapping[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n")


def compare(
    output: str | Path,
    *,
    split: str,
    evaluators: Sequence[str] = DEFAULT_EVALUATORS,
    retrievers: Sequence[str] = DEFAULT_RETRIEVERS,
    stockfish: bool = True,
    freeze_marker: str | Path | None = None,
    spec_dir: str | Path | None = None,
    limits: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run one preregistered split, writing fixed pools before any pack call."""

    target = Path(output).resolve()
    if target.exists():
        raise FileExistsError(f"comparison output already exists: {target}")
    target.mkdir(parents=True)
    selected_spec_dir = Path(spec_dir).resolve() if spec_dir is not None else SPEC_DIR.resolve()
    if split == "confirmation":
        if freeze_marker is None:
            raise ValueError("confirmation comparison requires --freeze-marker")
        frozen = validate_freeze_marker(Path(freeze_marker), spec_dir=selected_spec_dir)
        if list(evaluators) != frozen.get("evaluators"):
            raise ValueError("confirmation evaluator list differs from the frozen plan")
        frozen_selectors = list(DEFAULT_SELECTORS) + (["stockfish"] if stockfish else [])
        if frozen_selectors != frozen.get("selectors"):
            raise ValueError("confirmation selectors differ from the frozen plan")
        if list(retrievers) != frozen.get("retrievers", ["baseline"]):
            raise ValueError("confirmation retriever list differs from the frozen plan")
    else:
        frozen = None

    materialized_root = target / "fixtures"
    tasks = materialize_split(
        split,
        materialized_root,
        freeze_marker=freeze_marker,
        spec_dir=selected_spec_dir,
    )
    evaluator_names = list(evaluators)
    if not evaluator_names or len(evaluator_names) != len(set(evaluator_names)):
        raise ValueError("evaluators must be a non-empty list without duplicates")
    if any(name not in EVALUATORS for name in evaluator_names):
        raise ValueError(f"unknown evaluator; choose from {', '.join(EVALUATORS)}")
    retriever_names = list(retrievers)
    if not retriever_names or len(retriever_names) != len(set(retriever_names)):
        raise ValueError("retrievers must be a non-empty list without duplicates")
    if any(name not in ALLOWED_RETRIEVERS for name in retriever_names):
        raise ValueError(f"unknown retriever; choose from {', '.join(ALLOWED_RETRIEVERS)}")
    stockfish_tasks = _stockfish_ids(tasks) if stockfish else []
    run_limits = dict(DEFAULT_LIMITS)
    if limits:
        run_limits.update(limits)
    dev_spec_path, confirmation_spec_path = spec_paths(selected_spec_dir)
    spec_path = dev_spec_path if split == "development" else confirmation_spec_path
    selector_plan = list(DEFAULT_SELECTORS)

    # Retrieve each policy-specific pool before any evaluator or selector call.
    # These manifests freeze all source identity/content/cost/constraint inputs
    # used to interpret later scores as evaluator treatments.
    counter = TokenCounter()
    fixed_pools: dict[tuple[str, str], dict[str, Any]] = {}
    fixed_pool_records: list[dict[str, Any]] = []
    for task in tasks:
        repo = Path(task["repo_path"])
        for retriever_name in retriever_names:
            _, retrieved, retrieval_seconds = _fixture_context(
                repo,
                task,
                retriever=retriever_name,
                counter=counter,
            )
            candidates = _cost_fixed_candidates(retrieved["candidates"], task["budget"], counter)
            pool_record = _fixed_pool_manifest(
                task,
                retriever_name,
                retrieved,
                candidates,
                retrieval_seconds,
            )
            fixed_pools[(retriever_name, task["id"])] = {
                "candidates": candidates,
                "manifest": pool_record,
            }
            fixed_pool_records.append(pool_record)

    expected_calls = sum(
        len(selector_plan) + (1 if task["id"] in stockfish_tasks else 0)
        for task in tasks
    ) * len(evaluator_names) * len(retriever_names)
    fixed_pool_manifest_bytes = _canonical(
        [{key: value for key, value in record.items() if key != "retrieval_seconds"}
         for record in fixed_pool_records]
    )
    plan = {
        "schema": "contextfish.evaluator-comparison.plan.v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "split": split,
        "generated_confirmation_not_real_heldout": split == "confirmation",
        "spec_dir": str(selected_spec_dir),
        "fixture_spec_sha256": _sha256(spec_path.read_bytes()),
        "freeze_marker_sha256": _sha256(Path(freeze_marker).read_bytes()) if freeze_marker else None,
        "implementation_sha256": implementation_fingerprint(),
        "pipeline_versions": _pipeline_versions(),
        "python": platform.python_version(),
        "evaluators": evaluator_names,
        "retrievers": retriever_names,
        "selectors": selector_plan,
        "stockfish_selector": "stockfish" if stockfish else None,
        "stockfish_task_ids": stockfish_tasks,
        "task_count": len(tasks),
        "fixed_pool_count": len(fixed_pool_records),
        "planned_pack_count": expected_calls,
        "fixed_pool_manifest_sha256": _sha256(fixed_pool_manifest_bytes),
        "fixed_candidate_pools": fixed_pool_records,
        "limits": run_limits,
        "tokenizer_profile": "Contextfish default tokenizer profile",
        "tasks": [
            {
                "id": task["id"],
                "archetype": task["archetype"],
                "base_commit": task["base_commit"],
                "source_sha256": task["source_sha256"],
                "budget": task["budget"],
            }
            for task in tasks
        ],
        "primary_metrics": [
            "positive weighted/unweighted source-evidence recall",
            "negative evidence capture",
            "relationship edge and endpoint recall",
            "full rendered token count",
            "verified source IDs and content digests",
            "index/retrieval/evaluation/selection/total wall time",
        ],
        "comparability_rule": "Source IDs, text/digests, costs, mandatory flags, and conflicts are fixed within each retriever/task; evaluator objective fields may differ, and retrieval pools may differ across retriever policies.",
    }
    # This file is deliberately persisted before the first evaluator/selector call.
    (target / "plan.json").write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (target / "results.jsonl").touch()

    rows: list[dict[str, Any]] = []
    objective_by_evaluator: dict[tuple[str, str, str], str] = {}
    pool_by_retriever_task: dict[tuple[str, str], str] = {
        key: value["manifest"]["candidate_pool_sha256"]
        for key, value in fixed_pools.items()
    }
    errors = 0
    for task in tasks:
        repo = Path(task["repo_path"])
        selectors = list(selector_plan)
        if task["id"] in stockfish_tasks:
            selectors += ["stockfish"]
        for retriever_name in retriever_names:
            pool = fixed_pools[(retriever_name, task["id"])]
            base_candidates = pool["candidates"]
            pool_metadata = pool["manifest"]
            for evaluator_name in evaluator_names:
                for selector in selectors:
                    started = time.monotonic()
                    record: dict[str, Any] = {
                        "task_id": task["id"],
                        "split": split,
                        "archetype": task["archetype"],
                        "retriever": retriever_name,
                        "retrieval_policy": pool_metadata["retrieval_policy"],
                        "evaluator": evaluator_name,
                        "selector": selector,
                        "base_commit": task["base_commit"],
                        "source_sha256": task["source_sha256"],
                        "budget": task["budget"],
                        "candidate_count": len(base_candidates),
                        "candidate_pool_sha256": pool_metadata["candidate_pool_sha256"],
                        "planned_retrieval_seconds": pool_metadata["retrieval_seconds"],
                    }
                    try:
                        packed = pack(
                            repo,
                            task["task"],
                            task["budget"],
                            selector=selector,
                            diagnostics=task.get("diagnostics", ""),
                            limits=run_limits,
                            evaluator=evaluator_name,
                            retriever=retriever_name,
                        )
                        verified = _verify_pack(packed, repo, task, base_candidates)
                        pool_key = (retriever_name, task["id"])
                        if verified["fixed_pool_sha256"] != pool_by_retriever_task[pool_key]:
                            raise ValueError("pack source pool differs from the pre-evaluation retriever/task manifest")
                        _assert_fingerprint_scope(
                            pool_by_retriever_task,
                            pool_key,
                            verified["fixed_pool_sha256"],
                            "fixed source candidate pool changed within a retriever/task",
                        )
                        objective_key = (retriever_name, task["id"], evaluator_name)
                        _assert_fingerprint_scope(
                            objective_by_evaluator,
                            objective_key,
                            verified["objective_sha256"],
                            "objective fingerprint changed across selectors for a fixed retriever/evaluator/task",
                        )
                        stats = packed.get("stats", {})
                        record.update(
                            status="ok",
                            evaluator_version=packed.get("evaluator", {}).get("version"),
                            retrieval_policy=packed.get("retrieval_policy", pool_metadata["retrieval_policy"]),
                            scorer=packed.get("scorer"),
                            candidate_pool_sha256=verified["fixed_pool_sha256"],
                            candidate_problem_sha256=verified["objective_sha256"],
                            tokens=verified["tokens"],
                            source_verified=verified["source_verified"],
                            rendered_sha256=verified["rendered_sha256"],
                            positive_evidence=verified["positive_evidence"],
                            candidate_pool_evidence_availability=verified["candidate_pool_evidence_availability"],
                            missing_source_requirements=verified["missing_source_requirements"],
                            availability_limited_misses=verified["availability_limited_misses"],
                            negative_evidence=verified["negative_evidence"],
                            candidate_pool_negative_evidence_availability=verified["candidate_pool_negative_evidence_availability"],
                            relationships=verified["relationships"],
                            selected_ids=verified["selected_ids"],
                            selected_sources=verified["selected_sources"],
                            score=packed.get("score"),
                            index_seconds=stats.get("index_seconds"),
                            retrieval_seconds=stats.get("retrieval_seconds"),
                            evaluation_seconds=stats.get("evaluation_seconds"),
                            selection_seconds=stats.get("selection_seconds"),
                            pack_total_seconds=stats.get("total_seconds"),
                            harness_total_seconds=time.monotonic() - started,
                            search=stats.get("search", {}),
                            warnings=packed.get("warnings", []),
                        )
                    except Exception as exc:
                        errors += 1
                        record.update(
                            status="error",
                            error_type=type(exc).__name__,
                            error=str(exc),
                            harness_total_seconds=time.monotonic() - started,
                        )
                    rows.append(record)
                    _write_jsonl(target / "results.jsonl", record)
                    print(task["id"], retriever_name, evaluator_name, selector, record["status"], flush=True)

    if frozen is not None and implementation_fingerprint() != frozen.get("implementation_sha256"):
        raise ValueError("Contextfish implementation changed during frozen confirmation comparison")
    report = {
        "schema": REPORT_SCHEMA,
        "plan": plan,
        "results": rows,
        "errors": errors,
        "fixed_candidate_pool_count": len(fixed_pools),
        "fixed_candidate_pool_count_by_retriever": {
            retriever_name: sum(1 for name, _task_id in fixed_pools if name == retriever_name)
            for retriever_name in retriever_names
        },
        "generated_confirmation_not_real_heldout": split == "confirmation",
    }
    (target / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--split", choices=("development", "confirmation"))
    parser.add_argument("--evaluators", nargs="+", default=list(DEFAULT_EVALUATORS))
    parser.add_argument("--retrievers", nargs="+", default=list(DEFAULT_RETRIEVERS))
    parser.add_argument("--spec-dir", type=Path, default=SPEC_DIR,
                        help="fixture spec root (default: the original round1 fixture root)")
    parser.add_argument("--stockfish", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--freeze-marker", type=Path)
    parser.add_argument("--freeze-only", action="store_true", help="write the immutable split/code freeze record; make no pack calls")
    parser.add_argument("--freeze-marker-out", type=Path, help="destination for --freeze-only")
    parser.add_argument("--chess-nodes", type=int, default=DEFAULT_LIMITS["chess_nodes"])
    args = parser.parse_args()
    if args.freeze_only:
        if args.freeze_marker_out is None:
            parser.error("--freeze-only requires --freeze-marker-out")
        if any(name not in EVALUATORS for name in args.evaluators):
            parser.error(f"unknown evaluator; choose from {', '.join(EVALUATORS)}")
        if any(name not in ALLOWED_RETRIEVERS for name in args.retrievers):
            parser.error(f"unknown retriever; choose from {', '.join(ALLOWED_RETRIEVERS)}")
        frozen_selectors = list(DEFAULT_SELECTORS) + (["stockfish"] if args.stockfish else [])
        marker = freeze_manifest(
            args.freeze_marker_out,
            evaluators=args.evaluators,
            selectors=frozen_selectors,
            retrievers=args.retrievers,
            spec_dir=args.spec_dir,
        )
        print(json.dumps(marker, indent=2, ensure_ascii=False))
        return
    if args.output is None or args.split is None:
        parser.error("comparison requires both --output and --split")
    result = compare(
        args.output,
        split=args.split,
        evaluators=args.evaluators,
        retrievers=args.retrievers,
        stockfish=args.stockfish,
        freeze_marker=args.freeze_marker,
        spec_dir=args.spec_dir,
        limits={"chess_nodes": args.chess_nodes},
    )
    raise SystemExit(1 if result["errors"] else 0)


if __name__ == "__main__":
    main()
