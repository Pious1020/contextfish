"""Connected source-body/model/FP32-engine development demonstration.

Unrefined utility heads are reported as such. Their proposed pack is auditable
but is not admitted to a hosted agent. This is not the final M7 demonstration.
"""
from __future__ import annotations

import argparse
import ast
from dataclasses import asdict
import json
from pathlib import Path
import re
import time

import torch

from contextfish.neural.contract import Position, SourceSpan, digest, text_hash
from contextfish.neural.engine import run_engine
from contextfish.neural.runtime import NeuralEvaluator


def source_candidates(row, query, limit=8):
    text = row["text"]
    lines = text.splitlines(keepends=True)
    words = set(re.findall(r"[A-Za-z_]\w*", query))
    spans = []
    try:
        nodes = ast.walk(ast.parse(text))
        for node in nodes:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) or node.end_lineno is None:
                continue
            start = min([node.lineno] + [d.lineno for d in node.decorator_list])
            body = "".join(lines[start - 1:node.end_lineno])
            c = SourceSpan(f"{row['path']}:{start}-{node.end_lineno}", row["path"], start, node.end_lineno,
                           body, row["source_sha256"], text_hash(body))
            score = 5 * len(words & {node.name}) + len(words & set(re.findall(r"[A-Za-z_]\w*", body)))
            spans.append((score, c))
    except SyntaxError:
        # A parsing failure does not discard a useful affordable source body.
        for start in range(0, len(lines), 40):
            body = "".join(lines[start:start + 40])
            spans.append((0, SourceSpan(f"{row['path']}:{start+1}", row["path"], start+1,
                                       start+len(body.splitlines()), body, row["source_sha256"], text_hash(body),
                                       kind="range", complete=False)))
    return tuple(c for _, c in sorted(spans, key=lambda item: (-item[0], len(item[1].text), item[1].id))[:limit])


def demonstrate(checkpoint, corpus, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    started = time.perf_counter()
    evaluator = NeuralEvaluator.load(checkpoint)
    rows = [json.loads(line) for line in Path(corpus).read_text().splitlines()]
    row = next(r for r in rows if r.get("checkpoints") and r["split"] == "validation"
               and len(source_candidates(r, r["checkpoints"][0]["query"])) >= 2)
    trace = row["checkpoints"][0]
    candidates = source_candidates(row, trace["query"])
    position = Position(task=trace["task"], query=trace["query"], feedback="",
                        repository_commit=row["base_commit"], source_snapshot_sha256=digest({row["path"]: row["source_sha256"]}),
                        messages=({"role": "user", "content": trace["task"]},), candidates=candidates,
                        continuation_policy_sha256=digest({"policy": "offline-plumbing-no-agent-v1"}),
                        versions={"harness": "contextfish.neural.demo.v1"}, visibility="unknown")
    # Drop unaffordable complete spans explicitly; real candidate generation
    # must additionally window them and measure missing-evidence recall.
    from dataclasses import replace
    position = replace(position, candidates=tuple(c for i, c in enumerate(candidates) if position.feasible((i,))))
    if len(position.candidates) < 2:
        raise ValueError("Demonstration needs two affordable original source spans")
    exported = evaluator.export(position, max_nodes=100000, deadline_ms=1000, max_depth=4)
    searched = run_engine(exported)
    masks = sorted(map(int, exported["bundle_costs"]))
    reference = run_engine({**exported, "operation": "evaluate", "masks": masks})
    max_error = 0.
    for result in reference["evaluations"]:
        ids = tuple(i for i in range(len(position.candidates)) if result["mask"] & (1 << i))
        expected = evaluator.evaluate(position, ids)
        actual = [expected["success_probability"], *expected["remaining_resources"].values()]
        max_error = max(max_error, max(abs(a-b) for a, b in zip(actual, result["prediction"])))
    empty = evaluator.evaluate(position, ())
    individual = [evaluator.evaluate(position, (i,)) for i in range(len(position.candidates))]
    first, second = 0, 1
    pair = evaluator.evaluate(position, (first, second)) if position.feasible((first, second)) else None
    ids = tuple(i for i in range(len(position.candidates)) if searched["mask"] & (1 << i))
    report = {"schema": "contextfish.connected-neural-slice.v1", "model": evaluator.manifest,
              "source_repository": row["repository"], "task_id": trace["instance_id"],
              "checkpoint_reconstructed": False, "initial_provider_visibility": "unknown; historical task/source provenance only",
              "position_sha256": position.identity, "candidate_count": len(position.candidates),
              "individual_predictions": [{"id": c.id, **p} for c, p in zip(position.candidates, individual)],
              "empty_prediction": empty, "pair_prediction": pair,
              "second_marginal_alone": individual[second]["success_probability"] - empty["success_probability"],
              "second_marginal_after_first": None if pair is None else pair["success_probability"] - individual[first]["success_probability"],
              "engine": searched, "reference_export_max_absolute_error": max_error,
              "proposed_source_ids": [position.candidates[i].id for i in ids], "proposed_pack_tokens": position.tokens(ids),
              "delivered_pack": "", "admission": "abstained: outcome heads unrefined and uncalibrated",
              "agent_outcome": "not run", "wall_seconds": time.perf_counter()-started,
              "status": "connected development slice; no source-semantic utility or efficiency claim"}
    for name, value in (("position.json", position.to_dict()), ("engine-request.json", exported), ("report.json", report)):
        (output / name).write_text(json.dumps(value, indent=2) + "\n")
    (output / "proposed-pack.txt").write_text(position.render(ids))
    if max_error > 2e-6:
        raise ValueError("Real-source reference/export disagreement")
    return {"report": str(output / "report.json"), "model_sha256": evaluator.model_sha256,
            "parameters": evaluator.model.parameter_count, "candidate_count": len(position.candidates),
            "max_absolute_error": max_error, "neural_leaf_evaluations": searched["stats"]["neural_leaf_evaluations"],
            "admission": report["admission"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(demonstrate(args.checkpoint, args.corpus, args.output)))
