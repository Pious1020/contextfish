"""Frozen source-evidence comparison of literal chess selectors and controls."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

from bench.selection_quality import DEFAULT_TASKS, _freeze_source, _materialize_fixture, evidence_metrics
from contextfish.benchmark import _pipeline_versions
from contextfish.packing import pack
from contextfish.rendering import render
from contextfish.tokenizer import TokenCounter


def compare(output: Path, *, nodes=1000, stockfish_repo=None, requests_repo=None):
    output.mkdir(parents=True, exist_ok=False)
    specification = json.loads(DEFAULT_TASKS.read_text())
    variants = [
        ("rank", "rank", 0, "density"), ("greedy", "greedy", 0, "density"),
        ("beam", "beam", 0, "density"), ("material", "chess-material", 0, "density"),
        ("stockfish-seed0", "stockfish", 0, "density"),
        ("stockfish-seed1", "stockfish", 1, "density"),
        ("stockfish-seed2", "stockfish", 2, "density"),
        ("stockfish-blind", "stockfish-blind", 0, "density"),
        ("stockfish-utility", "stockfish", 0, "utility"),
    ]
    tasks = list(specification["tasks"])
    if stockfish_repo:
        for task in tasks:
            if task["corpus"] == "external-stockfish-cpp":
                task["repo_path"] = str(stockfish_repo.resolve())
    if requests_repo:
        issue = json.loads((Path(__file__).parent / "manifests/requests-2317.native.json").read_text())["tasks"][0]
        tasks.append({
            "id": "requests-public-expression", "corpus": "external-requests-python",
            "split": "development-post-hoc-public-expression", "repo_path": str(requests_repo.resolve()),
            "base_commit": issue["base_commit"], "task": issue["task"], "budget": 8000,
            "evidence": [{"id": "public-issue-expression", "path": "requests/sessions.py", "literals": ["builtin_str(method)"]}],
        })
    implementation = _pipeline_versions()
    plan = {"schema": "contextfish.chess.experiment.plan.v1", "implementation": implementation,
            "tasks": tasks, "variants": variants, "nodes_per_board": nodes,
            "annotation_source_sha256": hashlib.sha256(DEFAULT_TASKS.read_bytes()).hexdigest(),
            "limitations": ["Existing generated/development evidence, not held out.",
                            "Requests expression endpoint is explicitly post-hoc.",
                            "Node budget is bounded; this is one encoder, not all possible chess mappings."]}
    (output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    results = []
    with tempfile.TemporaryDirectory(prefix="contextfish-chess-fixtures-") as temporary:
        for task in tasks:
            if "files" in task:
                repo = Path(temporary) / task["id"]
                source_commit, _ = _materialize_fixture(repo, task["files"])
            else:
                repo = Path(task["repo_path"])
                source_commit, _ = _freeze_source(repo, task["base_commit"])
            for name, selector, seed, feature in variants:
                artifact = output / task["id"] / name
                artifact.mkdir(parents=True)
                record = {"task_id": task["id"], "variant": name, "selector": selector,
                          "base_commit": source_commit, "split": task["split"]}
                try:
                    packed = pack(repo, task["task"], task["budget"], selector,
                                  diagnostics=task.get("diagnostics", ""), pins=task.get("pins", []),
                                  limits={"beam_width": 16, "max_nodes": 10000, "deadline_ms": 1000,
                                          "chess_nodes": nodes, "chess_seed": seed, "chess_feature": feature,
                                          "chess_deadline_ms": 30000})
                    exact = TokenCounter(packed["tokenizer"]).count(render(packed["selected"]))
                    assert exact == packed["tokens"] <= task["budget"]
                    (artifact / "pack.json").write_text(json.dumps(packed, indent=2) + "\n")
                    (artifact / "pack.md").write_text(packed["text"])
                    search = packed["stats"]["search"]
                    record.update(status="unexpected_success" if task.get("expected_error") else "ok",
                                  evidence=evidence_metrics(packed["selected"], task["evidence"]) if task.get("evidence") else None,
                                  candidate_problem_sha256=packed["candidate_problem_sha256"],
                                  selected_ids=[c["id"] for c in packed["selected"]],
                                  selected_count=len(packed["selected"]), tokens=exact, score=packed["score"],
                                  selection_seconds=packed["stats"]["selection_seconds"],
                                  total_seconds=packed["stats"]["total_seconds"],
                                  board_calls=search.get("board_calls", 0), nodes=search.get("nodes", 0),
                                  engine=search.get("engine"), first_board=(search.get("trace") or [None])[0])
                except ValueError as exc:
                    record.update(status="expected_error" if task.get("expected_error") and "mandatory" in str(exc) else "error", error=str(exc))
                results.append(record)
                (artifact / "record.json").write_text(json.dumps(record, indent=2) + "\n")
                evidence = record.get("evidence") or {}
                print(task["id"], name, record["status"], f"{evidence.get('matched_requirements', '-')}/{evidence.get('requirement_count', '-')} evidence", flush=True)
    for task in tasks:
        hashes = {r["candidate_problem_sha256"] for r in results if r["task_id"] == task["id"] and r.get("candidate_problem_sha256")}
        if len(hashes) > 1:
            raise ValueError(f"candidate problems changed across variants: {task['id']}")
    if implementation != _pipeline_versions():
        raise ValueError("pipeline changed during frozen chess experiment")
    report = {"schema": "contextfish.chess.experiment.v1", "plan": plan, "results": results,
              "unexpected_failures": sum(r["status"] in {"error", "unexpected_success"} for r in results)}
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stockfish-repo", type=Path)
    parser.add_argument("--requests-repo", type=Path)
    parser.add_argument("--nodes", type=int, default=1000)
    args = parser.parse_args()
    result = compare(args.output, nodes=args.nodes, stockfish_repo=args.stockfish_repo, requests_repo=args.requests_repo)
    raise SystemExit(1 if result["unexpected_failures"] else 0)


if __name__ == "__main__":
    main()
