"""Paired Stockfish probe and generated-development source-pack controls.

The tactical probe uses a real, indexer-resolved import edge from one frozen
generated development case, equalizes candidate material/features, and tests
the same source IDs under a risk encoding, a relation-blind encoding, and a
condition where the imported target is already selected. The pack matrix then
runs every generated development case with baseline/structure evaluators,
dependency-risk/dependency-blind encodings, and Stockfish/chess-material
selectors. It never opens the sealed confirmation specification.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from bench.evaluator_fixtures import DEV_SPEC, implementation_fingerprint, materialize_case  # noqa: E402
from bench.selection_quality import evidence_metrics  # noqa: E402
from contextfish.benchmark import _pipeline_versions  # noqa: E402
from contextfish.chess_mapping import StockfishOracle  # noqa: E402
from contextfish.chess_semantics import encode_semantic_board  # noqa: E402
from contextfish.indexer import build_index  # noqa: E402
from contextfish.packing import pack  # noqa: E402
from contextfish.rendering import render, verify_sources  # noqa: E402
from contextfish.retrieval import retrieve  # noqa: E402
from contextfish.tokenizer import TokenCounter  # noqa: E402


TACTICAL_CASE_ID = "dependency_test_complement-dev-01"
EVALUATORS = ("baseline", "structure")
ENCODINGS = ("dependency-risk", "dependency-blind")
SELECTORS = ("stockfish", "chess-material")
TACTICAL_SEEDS = (0, 1, 2)
NODE_LIMITS = (500, 2000)
PACK_NODES = 500
PACK_SEED = 0


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_json(value: Any) -> str:
    return _sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode())


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _append_jsonl(path: Path, value: Any) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, sort_keys=True, ensure_ascii=False) + "\n")


def _sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or f"git {' '.join(args)} failed")
    return result.stdout.strip()


def _stockfish_binary_metadata() -> dict[str, Any]:
    locator = os.environ.get("CONTEXTFISH_STOCKFISH", "stockfish")
    path = shutil.which(locator)
    if path is None:
        raise ValueError("Stockfish binary not found; set CONTEXTFISH_STOCKFISH or put stockfish on PATH")
    resolved = Path(path).resolve()
    return {"requested": locator, "path": str(resolved), "sha256": _sha_file(resolved)}


def _score_info(info: Mapping[str, Any], chess: Any) -> dict[str, Any]:
    score = info.get("score")
    white_score = score.pov(chess.WHITE) if score is not None else None
    return {
        "depth": info.get("depth"),
        "seldepth": info.get("seldepth"),
        "nodes": info.get("nodes"),
        "score_cp_white_pov": white_score.score() if white_score is not None else None,
        "mate_white_pov": white_score.mate() if white_score is not None else None,
        "pv_uci": [move.uci() for move in info.get("pv", [])],
    }


def _source_provenance(candidate: Mapping[str, Any]) -> dict[str, Any]:
    text = str(candidate.get("text", ""))
    return {
        "id": candidate["id"],
        "path": candidate.get("path"),
        "start_line": candidate.get("start_line"),
        "end_line": candidate.get("end_line"),
        "kind": candidate.get("kind"),
        "sha256": candidate.get("sha256"),
        "snippet_text_sha256": _sha256(text.encode("utf-8")),
        "text": text,
    }


def _tactical_source_inputs(case: Mapping[str, Any], repo: Path) -> dict[str, Any]:
    index = build_index(repo)
    retrieved = retrieve(index, str(case["task"]), str(case.get("diagnostics", "")), list(case.get("pins", [])))
    candidates = retrieved["candidates"]
    candidate_ids = {candidate["id"] for candidate in candidates}
    trusted = [
        edge for edge in retrieved.get("relationships", [])
        if edge.get("kind") == "imports" and edge.get("confidence") in {"static", "local_include"}
        and edge.get("a") in candidate_ids and edge.get("b") in candidate_ids
    ]
    if not trusted:
        raise ValueError(f"tactical fixture {case['id']} has no trusted import edge in the fixed retrieved pool")
    edge = next((item for item in trusted if item.get("confidence") == "static"), trusted[0])
    importer = next((candidate for candidate in candidates if candidate["id"] == edge["a"]), None)
    target = next((candidate for candidate in candidates if candidate["id"] == edge["b"]), None)
    options = [candidate for candidate in candidates if candidate["id"] != edge["b"]]
    if importer is None or target is None or len(options) < 2:
        raise ValueError("tactical fixture does not provide an import source, target, and at least two root options")
    if all(candidate["id"] != importer["id"] for candidate in options):
        raise ValueError("tactical root choices omit the source of the trusted import edge")
    return {
        "index": index,
        "retrieved": retrieved,
        "candidates": candidates,
        "options": options,
        "import_edge": edge,
        "importer": importer,
        "target": target,
    }


def _build_tactical_boards(inputs: Mapping[str, Any], seed: int) -> dict[str, dict[str, Any]]:
    options = inputs["options"]
    edge = inputs["import_edge"]
    target_id = inputs["target"]["id"]
    feature = {"piece_type": 1, "distance": 1, "marginal_utility": 1, "token_cost": 1,
               "feature_fraction": [1, 1], "controlled_equal_feature": True}
    features = {candidate["id"]: dict(feature) for candidate in options}
    variants = {
        "dependency_risk": (inputs["retrieved"]["relationships"], []),
        "dependency_blind": ([], []),
        "target_supplied": (inputs["retrieved"]["relationships"], [target_id]),
    }
    encoded: dict[str, dict[str, Any]] = {}
    square_maps: dict[str, dict[str, str]] = {}
    for name, (relationships, selected) in variants.items():
        board, assignments, legend = encode_semantic_board(
            options, features, relationships, selected, seed=seed,
        )
        square_maps[name] = {assignment["id"]: assignment["square"] for assignment in assignments}
        encoded[name] = {
            "board": board,
            "assignments": assignments,
            "legend": legend,
            "fen": board.fen(),
        }
    if not (square_maps["dependency_risk"] == square_maps["dependency_blind"] == square_maps["target_supplied"]):
        raise ValueError("controlled semantic conditions changed candidate lanes or source IDs")
    importer_id = inputs["importer"]["id"]
    risk_guards = {a["id"] for a in encoded["dependency_risk"]["assignments"] if a.get("guard")}
    blind_guards = {a["id"] for a in encoded["dependency_blind"]["assignments"] if a.get("guard")}
    supplied_guards = {a["id"] for a in encoded["target_supplied"]["assignments"] if a.get("guard")}
    if risk_guards != {importer_id}:
        raise ValueError(f"expected exactly the actual import source to be guarded, got {sorted(risk_guards)}")
    if blind_guards or supplied_guards:
        raise ValueError("relation-blind or target-supplied position retained an import guard")
    if any(a["piece_type"] != 1 or a["distance"] != 1 for a in encoded["dependency_risk"]["assignments"]):
        raise ValueError("tactical probe failed to hold piece value and capture distance constant")
    return encoded


def run_tactical_probe(
    output: Path,
    source_manifest: Mapping[str, Any],
    case: Mapping[str, Any],
    *,
    seeds: Sequence[int] = TACTICAL_SEEDS,
    node_limits: Sequence[int] = NODE_LIMITS,
) -> dict[str, Any]:
    import chess
    import chess.engine

    repo = Path(source_manifest["repo_path"])
    inputs = _tactical_source_inputs(case, repo)
    records_path = output / "tactical-results.jsonl"
    records_path.touch()
    metadata_by_limit: dict[int, Any] = {}
    board_records: list[dict[str, Any]] = []
    importer_id = inputs["importer"]["id"]
    importer_text = str(inputs["importer"].get("text", ""))
    target_id = inputs["target"]["id"]
    target_text = str(inputs["target"].get("text", ""))

    for seed in seeds:
        boards = _build_tactical_boards(inputs, seed)
        for condition, encoded in boards.items():
            board = encoded["board"]
            assignments = encoded["assignments"]
            move_lookup = {item["move"]: item for item in assignments}
            for node_limit in node_limits:
                oracle = StockfishOracle(nodes=node_limit)
                metadata_by_limit[node_limit] = oracle.metadata
                try:
                    overall_winner, overall = oracle.choose(board, assignments)
                    per_root = []
                    for assignment in assignments:
                        move = chess.Move.from_uci(assignment["move"])
                        info = oracle.engine.analyse(
                            board,
                            chess.engine.Limit(nodes=node_limit),
                            root_moves=[move],
                            game=object(),
                            info=chess.engine.INFO_ALL,
                        )
                        row = {
                            "candidate_id": assignment["id"],
                            "root_move_uci": assignment["move"],
                            "assigned_square": assignment["square"],
                            "guard": assignment.get("guard"),
                            **_score_info(info, chess),
                        }
                        guard = assignment.get("guard")
                        if guard:
                            reply = f"{guard['square']}{assignment['square']}"
                            row["named_guard_reply_uci"] = reply
                            row["named_guard_reply_in_pv"] = len(row["pv_uci"]) > 1 and row["pv_uci"][1] == reply
                        per_root.append(row)
                    if overall["bestmove"] not in move_lookup:
                        raise ValueError("Stockfish bestmove did not map to a source candidate")
                    record = {
                        "case_id": case["id"],
                        "source_base_commit": source_manifest["base_commit"],
                        "source_sha256": source_manifest["source_sha256"],
                        "case_spec_sha256": _sha256_json(case),
                        "import_edge": dict(inputs["import_edge"]),
                        "importer": _source_provenance(inputs["importer"]),
                        "target": _source_provenance(inputs["target"]),
                        "seed": seed,
                        "node_limit_per_search": node_limit,
                        "condition": condition,
                        "selected_context_ids": list(encoded["legend"]["selected_context"]),
                        "candidate_count": len(assignments),
                        "feature_control": {"piece_type": 1, "distance": 1, "marginal_utility": 1,
                                            "token_cost": 1, "feature_fraction": [1, 1]},
                        "fen": encoded["fen"],
                        "candidate_lanes": {item["id"]: item["square"] for item in assignments},
                        "guards": encoded["legend"]["guards"],
                        "legend": encoded["legend"],
                        "overall_stockfish": {"winner_id": overall_winner, **overall},
                        "per_root_stockfish": per_root,
                        "per_root_actual_nodes_sum": sum(item.get("nodes") or 0 for item in per_root),
                        "stockfish": dict(oracle.metadata),
                        "interpretation_limit": (
                            "Stockfish scores ordinary chess positions, not source code; the controlled source edge "+
                            "only labels one recapture hypothesis. Root move and named guard reply are the only "+
                            "source-linked actions in this probe."
                        ),
                    }
                finally:
                    oracle.close()
                _append_jsonl(records_path, record)
                board_records.append(record)
                print("tactical", seed, node_limit, condition, "guards", len(record["guards"]), flush=True)

    summary = {
        "schema": "contextfish.chess-semantics.tactical-probe.v1",
        "case_id": case["id"],
        "source_base_commit": source_manifest["base_commit"],
        "source_sha256": source_manifest["source_sha256"],
        "source_file_hashes": source_manifest["file_sha256"],
        "import_edge": dict(inputs["import_edge"]),
        "importer": _source_provenance(inputs["importer"]),
        "target": _source_provenance(inputs["target"]),
        "root_candidate_ids": sorted(item["id"] for item in inputs["options"]),
        "equal_feature_control": {"piece_type": 1, "distance": 1, "marginal_utility": 1,
                                   "token_cost": 1, "feature_fraction": [1, 1]},
        "seeds": list(seeds),
        "node_limits": list(node_limits),
        "stockfish_metadata_by_node_limit": metadata_by_limit,
        "records": len(board_records),
        "records_path": records_path.name,
        "falsifiable_checks": {
            "risk_guard_count": sum(len(row["guards"]) for row in board_records if row["condition"] == "dependency_risk"),
            "blind_guard_count": sum(len(row["guards"]) for row in board_records if row["condition"] == "dependency_blind"),
            "target_supplied_guard_count": sum(len(row["guards"]) for row in board_records if row["condition"] == "target_supplied"),
            "same_candidate_lanes_across_conditions": True,
            "same_ids_across_conditions": True,
        },
    }
    _write_json(output / "tactical-summary.json", summary)
    return summary


def run_development_pack_matrix(
    output: Path,
    cases: Sequence[Mapping[str, Any]],
    manifests: Mapping[str, Mapping[str, Any]],
    *,
    nodes: int = PACK_NODES,
    seed: int = PACK_SEED,
) -> dict[str, Any]:
    records_path = output / "source-pack-results.jsonl"
    records_path.touch()
    rows: list[dict[str, Any]] = []
    source_pool_by_case: dict[str, str] = {}
    objective_by_case_evaluator: dict[tuple[str, str], str] = {}
    candidate_problem_by_case_evaluator: dict[tuple[str, str], str] = {}

    for case in cases:
        manifest = manifests[case["id"]]
        repo = Path(manifest["repo_path"])
        for evaluator in EVALUATORS:
            for encoding in ENCODINGS:
                for selector in SELECTORS:
                    limits = {
                        "beam_width": 16,
                        "max_nodes": 10000,
                        "deadline_ms": 1000,
                        "chess_nodes": nodes,
                        "chess_seed": seed,
                        "chess_feature": "density",
                        "chess_deadline_ms": 30000,
                        "chess_encoding": encoding,
                    }
                    record: dict[str, Any] = {
                        "task_id": case["id"],
                        "split": "development",
                        "generated_not_real_heldout": True,
                        "evaluator": evaluator,
                        "selector": selector,
                        "encoding": encoding,
                        "expected_width": 7,
                        "chess_nodes_per_board": nodes,
                        "chess_seed": seed,
                        "budget": case["budget"],
                        "source_base_commit": manifest["base_commit"],
                        "source_tree_sha256": manifest["source_sha256"],
                        "source_file_sha256": manifest["file_sha256"],
                        "task_spec_sha256": _sha256_json({k: case[k] for k in sorted(case) if k != "files"})
                        + ":" + _sha256_json(case.get("files", {})),
                    }
                    started = time.monotonic()
                    try:
                        packed = pack(
                            repo,
                            case["task"],
                            case["budget"],
                            selector=selector,
                            diagnostics=str(case.get("diagnostics", "")),
                            limits=limits,
                            evaluator=evaluator,
                        )
                        rendered = render(packed["selected"])
                        exact_tokens = TokenCounter(packed["tokenizer"]).count(rendered)
                        if rendered != packed["text"] or exact_tokens != packed["tokens"] or exact_tokens > case["budget"]:
                            raise ValueError("rendered source or token budget did not verify exactly")
                        verify_sources(repo, packed["selected"])
                        search = packed["stats"]["search"]
                        if search.get("tournament_width") != 7:
                            raise ValueError(f"semantic selector used unexpected tournament width: {search.get('tournament_width')}")
                        pool_sha = packed["candidate_pool_sha256"]
                        previous_pool = source_pool_by_case.setdefault(case["id"], pool_sha)
                        if pool_sha != previous_pool:
                            raise ValueError("candidate source pool fingerprint changed across arms")
                        problem = packed["selection_problem"]
                        objective_sha = packed["candidate_problem_sha256"]
                        objective_key = (case["id"], evaluator)
                        prior_objective = objective_by_case_evaluator.setdefault(objective_key, objective_sha)
                        if objective_sha != prior_objective:
                            raise ValueError("candidate objective fingerprint changed across encodings/selectors")
                        if _sha256_json({key: value for key, value in problem.items() if key not in {"selector", "limits"}}) != objective_sha:
                            raise ValueError("candidate objective fingerprint failed independent verification")
                        if packed["selection_problem_sha256"] != _sha256_json(problem):
                            raise ValueError("full selection problem fingerprint failed independent verification")
                        evidence = evidence_metrics(packed["selected"], case["evidence"])
                        guard_records = [
                            {
                                "decision": trace.get("decision"),
                                "tier": trace.get("tier"),
                                "batch": trace.get("batch"),
                                "candidate_id": assignment["id"],
                                "guard": assignment.get("guard"),
                                "source_edges": assignment.get("missing_dependency_edges", []),
                            }
                            for trace in search.get("trace", [])
                            for assignment in trace.get("assignments", [])
                            if assignment.get("guard")
                        ]
                        record.update(
                            status="ok",
                            candidate_count=problem["candidates"].__len__(),
                            candidate_pool_sha256=pool_sha,
                            candidate_problem_sha256=objective_sha,
                            selection_problem_sha256=packed["selection_problem_sha256"],
                            actual_relationships=problem.get("relationships", []),
                            encoding_relationship_edges=[edge for edge in problem.get("relationships", [])
                                                         if edge.get("kind") == "imports"
                                                         and edge.get("confidence") in {"static", "local_include"}],
                            selected_ids=[item["id"] for item in packed["selected"]],
                            selected_source_hashes={item["id"]: item.get("sha256") for item in packed["selected"]},
                            tokens=exact_tokens,
                            budget_remaining=case["budget"] - exact_tokens,
                            score=packed["score"],
                            evidence=evidence,
                            evaluator_metadata=packed.get("evaluator"),
                            scorer=packed.get("scorer"),
                            mapping_version=search.get("mapping_version"),
                            tournament_width=search.get("tournament_width"),
                            board_calls=search.get("board_calls"),
                            nodes=search.get("nodes"),
                            engine=search.get("engine"),
                            guards=guard_records,
                            selection_trace=search.get("trace", []),
                            selection_seconds=packed["stats"].get("selection_seconds"),
                            total_seconds=packed["stats"].get("total_seconds"),
                        )
                        case_out = output / "source-packs" / case["id"] / evaluator / encoding / selector
                        case_out.mkdir(parents=True, exist_ok=True)
                        _write_json(case_out / "pack.json", packed)
                        record["pack_artifact"] = str((case_out / "pack.json").relative_to(output))
                    except Exception as exc:
                        record.update(status="error", error_type=type(exc).__name__, error=str(exc))
                    record["harness_seconds"] = time.monotonic() - started
                    _append_jsonl(records_path, record)
                    rows.append(record)
                    print(case["id"], evaluator, encoding, selector, record["status"], flush=True)

    by_case_evaluator_encoding: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in rows:
        if row.get("status") != "ok":
            continue
        by_case_evaluator_encoding.setdefault(
            (row["task_id"], row["evaluator"], row["encoding"]), []
        ).append(row)
    for key, group in by_case_evaluator_encoding.items():
        if {item["selector"] for item in group} != set(SELECTORS):
            raise ValueError(f"selector arms incomplete for {key}")
        if len({item["candidate_problem_sha256"] for item in group}) != 1:
            raise ValueError(f"selector objective fingerprints differ for {key}")
    if len(rows) != len(cases) * len(EVALUATORS) * len(ENCODINGS) * len(SELECTORS):
        raise ValueError("source-pack matrix did not emit the complete frozen arm roster")

    summary = {
        "schema": "contextfish.chess-semantics.generated-development-packs.v1",
        "split": "development",
        "generated_not_real_heldout": True,
        "case_count": len(cases),
        "arm_count": len(rows),
        "successful_arms": sum(row.get("status") == "ok" for row in rows),
        "errors": [
            {"task_id": row["task_id"], "evaluator": row["evaluator"], "encoding": row["encoding"],
             "selector": row["selector"], "error": row.get("error")}
            for row in rows if row.get("status") != "ok"
        ],
        "total_trusted_import_edge_arm_count": sum(
            bool(row.get("encoding_relationship_edges")) for row in rows if row.get("status") == "ok"
        ),
        "total_named_guard_events": sum(len(row.get("guards", [])) for row in rows if row.get("status") == "ok"),
        "trusted_import_edge_tasks": sorted({
            row["task_id"] for row in rows if row.get("status") == "ok" and row.get("encoding_relationship_edges")
        }),
        "guarded_candidate_tasks": sorted({
            row["task_id"] for row in rows if row.get("status") == "ok" and row.get("guards")
        }),
        "source_pool_fingerprints": source_pool_by_case,
        "objective_fingerprints": {f"{case}/{evaluator}": value for (case, evaluator), value in objective_by_case_evaluator.items()},
        "records_path": records_path.name,
    }
    _write_json(output / "source-pack-summary.json", summary)
    return summary


def run(output: Path) -> dict[str, Any]:
    import chess

    if output.exists():
        raise FileExistsError(f"experiment output already exists: {output}")
    output.mkdir(parents=True)
    spec_bytes = DEV_SPEC.read_bytes()
    spec = json.loads(spec_bytes)
    if spec.get("split") != "development" or not spec.get("generated_not_real_heldout"):
        raise ValueError("source fixture is not the generated development spec")
    cases = list(spec["cases"])
    repo_root = output / "repositories"
    repo_root.mkdir()
    manifests: dict[str, Mapping[str, Any]] = {}
    manifest_root = output / "source-manifests"
    manifest_root.mkdir()
    for case in cases:
        manifest = materialize_case(case, repo_root / case["id"])
        manifest["tree_sha256"] = _git(Path(manifest["repo_path"]), "rev-parse", "HEAD^{tree}")
        _write_json(manifest_root / f"{case['id']}.json", manifest)
        manifests[case["id"]] = manifest
    tactical_case = next(case for case in cases if case["id"] == TACTICAL_CASE_ID)
    binary = _stockfish_binary_metadata()
    script_sha = _sha_file(Path(__file__).resolve())
    plan = {
        "schema": "contextfish.chess-semantics.probe-plan.v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "generated_development_spec_sha256": _sha256(spec_bytes),
        "generated_not_real_heldout": True,
        "confirmation_spec_opened": False,
        "script_sha256": script_sha,
        "implementation_fingerprint": implementation_fingerprint(),
        "pipeline_versions": _pipeline_versions(),
        "python": platform.python_version(),
        "python_chess_version": chess.__version__,
        "stockfish_binary": binary,
        "tactical_probe": {
            "case_id": TACTICAL_CASE_ID,
            "source": "the generated development case's retrieved, static import edge; no edge is invented",
            "conditions": ["dependency_risk", "dependency_blind", "target_supplied"],
            "candidate_features_equalized": {"piece_type": 1, "distance": 1, "marginal_utility": 1,
                                               "token_cost": 1, "feature_fraction": [1, 1]},
            "seeds": list(TACTICAL_SEEDS),
            "node_limits": list(NODE_LIMITS),
            "node_limit_applies_per_search": True,
            "per_root_scores": "Each legal mapped root move is independently searched with root_moves=[that move]; a separate all-root play result is also retained.",
            "engine": {"threads": 1, "hash_mb": 16, "new_game_per_search": True},
        },
        "development_source_pack_matrix": {
            "cases": [case["id"] for case in cases],
            "evaluators": list(EVALUATORS),
            "encodings": list(ENCODINGS),
            "selectors": list(SELECTORS),
            "arms": len(cases) * len(EVALUATORS) * len(ENCODINGS) * len(SELECTORS),
            "node_limit_per_board": PACK_NODES,
            "seed": PACK_SEED,
            "width": 7,
            "feature": "density",
            "budgets_frozen_from_spec": {case["id"]: case["budget"] for case in cases},
            "exact_source_fingerprints": {
                case["id"]: {
                    "base_commit": manifests[case["id"]]["base_commit"],
                    "tree_sha256": manifests[case["id"]]["tree_sha256"],
                    "source_sha256": manifests[case["id"]]["source_sha256"],
                    "file_sha256": manifests[case["id"]]["file_sha256"],
                }
                for case in cases
            },
        },
        "claims": [
            "The unchanged Stockfish executable evaluates ordinary chess positions and receives no source labels.",
            "Only a root capture and, in the tactical probe, the named immediate recapture have source-level meanings.",
            "The experiment tests evaluator interaction and geometry sensitivity; it is not a downstream coding or token-saving estimate.",
        ],
    }
    _write_json(output / "plan.json", plan)

    tactical_summary = run_tactical_probe(
        output, manifests[TACTICAL_CASE_ID], tactical_case,
    )
    pack_summary = run_development_pack_matrix(output, cases, manifests)
    report = {
        "schema": "contextfish.chess-semantics.probe-report.v1",
        "plan_sha256": _sha_file(output / "plan.json"),
        "tactical": tactical_summary,
        "development_packs": pack_summary,
        "source_spec_sha256": _sha256(spec_bytes),
        "implementation_fingerprint_after": implementation_fingerprint(),
        "pipeline_versions_after": _pipeline_versions(),
    }
    if report["implementation_fingerprint_after"] != plan["implementation_fingerprint"]:
        raise ValueError("frozen Contextfish implementation changed during the probe")
    if report["pipeline_versions_after"] != plan["pipeline_versions"]:
        raise ValueError("pipeline version markers changed during the probe")
    _write_json(output / "report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.output.resolve())
    failures = len(report["development_packs"]["errors"])
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
