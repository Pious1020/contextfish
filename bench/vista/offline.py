"""CPU-parallel source features and development-only ranker sensitivity study.

These are source-evidence diagnostics, never agent-utility labels or proof of
coding gains. No sealed fixtures or future agent outcomes enter the sweep.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import itertools
import json
import os
from pathlib import Path
import re
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def extract_file(item):
    digest, path = item
    text = Path(path).read_text(errors="replace")
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError):
        return {"sha256": digest, "parseable": False}
    functions = []
    lines = text.splitlines()
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        body = "\n".join(lines[node.lineno-1:node.end_lineno])
        identifiers = Counter(re.findall(r"[A-Za-z_][A-Za-z_0-9]*", body))
        functions.append({"name": node.name, "start": node.lineno, "end": node.end_lineno,
                          "body_sha256": sha256(body.encode()).hexdigest(),
                          "identifiers": dict(identifiers.most_common(128)),
                          "calls": sorted({ast.unparse(n.func) for n in ast.walk(node) if isinstance(n, ast.Call)})[:128],
                          "ast_counts": dict(Counter(type(n).__name__ for n in ast.walk(node)))})
    return {"sha256": digest, "parseable": True, "functions": functions}


def fit_fold(item):
    # Independently fit each setting/fold. Cached input features are inherited
    # read-only by forked workers; no nested BLAS threads.
    import numpy as np
    import train_calibrated as train
    l2, rate, iterations, group = item
    rows = FEATURE_ROWS
    training = [r for r in rows if r["group"] != group]
    validation = [r for r in rows if r["group"] == group]
    pairs = train._pairs(training)
    weights = np.zeros(len(train.FEATURE_NAMES))
    if pairs:
        differences = np.asarray([[a-b for a, b in zip(left, right)] for left, right, _ in pairs])
        pair_weights = np.asarray([w for _, _, w in pairs])
        for _ in range(iterations):
            probability = 1 / (1 + np.exp(np.clip(differences @ weights, -30, 30)))
            weights -= rate * (l2 * weights - differences.T @ (pair_weights * probability))
    scores, baselines = [], []
    for row in validation:
        candidates = row["candidate_rows"]
        values = {c["id"]: float(np.dot(weights, train._vector(c["features"]))) for c in candidates}
        baseline = {c["id"]: c["baseline_value"] for c in candidates}
        scores.append(train._coverage_at_k(candidates, values, row["case"]["evidence"]))
        baselines.append(train._coverage_at_k(candidates, baseline, row["case"]["evidence"]))
    return {"l2": l2, "rate": rate, "iterations": iterations, "heldout_archetype": group,
            "training_pairs": len(pairs), "validation_cases": len(validation),
            "evidence_recall": sum(scores)/len(scores), "baseline_recall": sum(baselines)/len(baselines),
            "weights": weights.tolist()}


FEATURE_ROWS = []


def main(root, output, workers):
    import multiprocessing
    import train_calibrated as train
    global FEATURE_ROWS
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    unique, provenance = {}, []
    for path in sorted((root / "bases").glob("*")):
        for file in sorted(path.rglob("*.py")):
            if file.is_symlink() or ".git" in file.parts or file.stat().st_size > 1_000_000:
                continue
            digest = sha256(file.read_bytes()).hexdigest()
            unique.setdefault(digest, str(file))
            provenance.append({"task": path.name, "path": str(file.relative_to(path)), "sha256": digest})
    # Linux fork avoids copying the feature matrix for every independent fit.
    context = multiprocessing.get_context("fork")
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool, gzip.open(output / "source-features.jsonl.gz", "wt") as writer:
        function_count = 0
        for result in pool.map(extract_file, unique.items(), chunksize=8):
            function_count += len(result.get("functions", []))
            writer.write(json.dumps(result) + "\n")
    (output / "source-provenance.json").write_text(json.dumps(provenance))
    fixture = Path(__file__).resolve().parents[2] / "docs/evidence/evaluator-loop/fresh-specs/development.cases.json"
    _, cases, digest = train._load_cases(fixture)
    FEATURE_ROWS = train._feature_cases(cases, root)
    (output / "development-feature-rows.json").write_text(json.dumps(FEATURE_ROWS))
    groups = sorted({r["group"] for r in FEATURE_ROWS})
    settings = list(itertools.product((0.001, 0.003, 0.01, 0.03, 0.08, 0.2, 0.5, 1.0), (0.03, 0.1, 0.2, 0.35), (200, 800, 1600), groups))
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool, (output / "ranker-folds.jsonl").open("w") as writer:
        count = 0
        for row in pool.map(fit_fold, settings, chunksize=1):
            writer.write(json.dumps(row) + "\n")
            count += 1
    summary = {"status": "completed", "unique_source_files": len(unique), "file_provenances": len(provenance),
               "functions": function_count, "development_cases": len(cases), "development_sha256": digest,
               "fold_fits": count, "settings": len(settings)//len(groups), "workers": workers,
               "seconds": time.monotonic()-started,
               "limitation": "Repeated model fits on 12 generated development cases are sensitivity diagnostics, not independent tasks, causal utility training, or untouched confirmation. No winner automatically deployed."}
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=112)
    a = p.parse_args()
    main(a.root, a.output, a.workers)
