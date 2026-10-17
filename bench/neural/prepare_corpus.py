"""Freeze merged source groups before fitting vocabulary or model parameters."""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from bench.neural.collect_sources import PARTITIONS, partition


def prepare(inputs, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    lock = json.loads(PARTITIONS.read_text())
    groups, manifests, semantics = {}, [], {}
    for corpus in sorted(map(Path, inputs)):
        manifests.append({"path": str(corpus.resolve()), "sha256": sha256(corpus.read_bytes()).hexdigest()})
        for line in corpus.read_text().splitlines():
            row = json.loads(line)
            if not row["verified_checkpoint_source"] or sha256(row["text"].encode()).hexdigest() != row["source_sha256"]:
                raise ValueError("Source integrity mismatch")
            if partition(row["repository"], lock) != row["split"] or row["split"] not in {"train", "validation"}:
                raise ValueError("Source partition mismatch or reserved confirmation repository")
            row["input_corpus"] = str(corpus.resolve())
            groups.setdefault(row["source_sha256"], []).append(row)
            try:
                normalized = ast.dump(ast.parse(row["text"]), include_attributes=False)
                semantic = sha256(normalized.encode()).hexdigest()
                semantics.setdefault(semantic, set()).add(row["split"])
                row["syntax_equivalence_sha256"] = semantic
            except (SyntaxError, RecursionError, ValueError):
                row["syntax_equivalence_sha256"] = None
    exact_conflicts = {h for h, g in groups.items() if len({r["split"] for r in g}) > 1}
    syntax_conflicts = {h for h, s in semantics.items() if len(s) > 1}
    accepted = []
    for h, group in sorted(groups.items()):
        if h in exact_conflicts or any(r["syntax_equivalence_sha256"] in syntax_conflicts for r in group):
            continue
        # Prefer observed checkpoints when an auxiliary body is identical.
        row = dict(max(group, key=lambda r: len(r.get("checkpoints", []))))
        checkpoints = {sha256(json.dumps(c, sort_keys=True).encode()).hexdigest(): c for r in group for c in r.get("checkpoints", [])}
        row["checkpoints"] = list(checkpoints.values())
        row["task_ids"] = sorted({t for r in group for t in r.get("task_ids", [])})
        origins = {}
        for r in group:
            # A previously frozen input can already represent multiple origins.
            # Keep those origins when merging again; otherwise weak labels might
            # incorrectly attach a checkpoint to one representative file path.
            for original in r.get("duplicate_sources", [r]):
                origin = {k: original[k] for k in ("repository", "base_commit", "path", "git_blob")}
                origin["input_corpus"] = original.get("input_corpus", r["input_corpus"])
                origins[json.dumps(origin, sort_keys=True)] = origin
        row["duplicate_sources"] = [origins[k] for k in sorted(origins)]
        accepted.append(row)
    corpus = output / "corpus.jsonl"
    corpus.write_text("".join(json.dumps(row) + "\n" for row in accepted))
    report = {"schema": "contextfish.frozen-source-corpus.v1", "inputs": manifests,
              "partition_lock_sha256": sha256(PARTITIONS.read_bytes()).hexdigest(),
              "corpus_sha256": sha256(corpus.read_bytes()).hexdigest(), "bodies": len(accepted),
              "source_bytes": sum(len(r["text"].encode()) for r in accepted), "split_sources": dict(Counter(r["split"] for r in accepted)),
              "repositories": {split: sorted({r["repository"].lower() for r in accepted if r["split"] == split}) for split in ("train", "validation")},
              "unique_observed_tasks": len({t for r in accepted for t in r["task_ids"]}),
              "exact_cross_partition_groups_quarantined": len(exact_conflicts), "syntax_equivalent_cross_partition_groups_quarantined": len(syntax_conflicts),
              "contamination_limits": ["AST equivalence removes formatting/comment duplicates, not arbitrary semantic or fork-family overlap",
                                        "hosted-model upstream pretraining exposure is unknown; benchmark task novelty cannot guarantee no pretraining contamination"],
              "source_licenses": "retained beside every input corpus; duplicate_sources preserves original corpus/revision provenance",
              "training_target": "source representation and weak observed-search relevance; no causal intervention labels"}
    (output / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.inputs, args.output)))
