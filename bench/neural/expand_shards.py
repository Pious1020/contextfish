"""Hash-prespecified source-only expansion, with per-repository retention caps."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
import time

from bench.neural.expand_corpus import expand
from bench.neural.collect_sources import PARTITIONS, partition


def expand_shards(shard, output, *, train_repositories=48, validation_repositories=16, workers=4):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    lock = json.loads(PARTITIONS.read_text())
    groups = {}
    for line in Path(shard).read_text().splitlines():
        row = json.loads(line)
        repo = row["repository"].lower()
        if partition(repo, lock) != row["split"]:
            raise ValueError("Frozen repository partition mismatch")
        key = sha256(("source-expansion-131:" + row["base_commit"]).encode()).hexdigest()
        if repo not in groups or key < groups[repo][0]:
            groups[repo] = key, row
    choices = []
    for split, count in (("train", train_repositories), ("validation", validation_repositories)):
        ordered = sorted((r for _, r in groups.values() if r["split"] == split),
                         key=lambda r: sha256(("source-expansion-131:" + r["repository"].lower()).encode()).hexdigest())
        choices.extend(ordered[:count])
    plan = {"input_sha256": sha256(Path(shard).read_bytes()).hexdigest(), "partition_lock_sha256": sha256(PARTITIONS.read_bytes()).hexdigest(),
            "expander_sha256": sha256(Path(__file__).with_name("expand_corpus.py").read_bytes()).hexdigest(),
            "repository_choices": [{k: r[k] for k in ("repository", "base_commit", "split")} for r in choices],
            "per_repository_source_byte_limit": 2 << 20, "per_repository_compressed_byte_limit": 64 << 20,
            "network_workers": workers, "selection": "seed-131 repository/base hash, before validation outcomes; source-only auxiliary data"}
    plan_path = output / "plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
        raise ValueError("Expansion plan changed")
    plan_path.write_text(json.dumps(plan, indent=2) + "\n")
    started, progress = time.monotonic(), []

    def run(index, row):
        target = output / f"repository-{index:03d}"
        input_path = output / f"source-{index:03d}.jsonl"
        input_path.write_text(json.dumps(row) + "\n")
        if (target / "manifest.json").exists():
            manifest = json.loads((target / "manifest.json").read_text())
            if manifest["corpus_sha256"] != sha256((target / "corpus.jsonl").read_bytes()).hexdigest():
                raise ValueError("Expanded corpus integrity mismatch")
            return {"index": index, "status": "complete", "bodies": manifest["unique_bodies"]}
        if target.exists():
            return {"index": index, "status": "preserved prior incomplete expansion"}
        try:
            manifest = expand(input_path, target, source_limit=2 << 20, download_limit=64 << 20)
            return {"index": index, "status": "complete", "bodies": manifest["unique_bodies"]}
        except Exception as error:
            report = {"index": index, "repository": row["repository"], "status": "expansion failed; no partial bodies admitted", "error": str(error)}
            (output / f"failure-{index:03d}.json").write_text(json.dumps(report, indent=2) + "\n")
            return report

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for future in as_completed([pool.submit(run, i, r) for i, r in enumerate(choices)]):
            result = future.result()
            progress.append(result)
            (output / "progress.json").write_text(json.dumps({"repositories": progress, "seconds": time.monotonic() - started}, indent=2) + "\n")
            print(json.dumps(result), flush=True)
    return progress


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    expand_shards(args.shard, args.output)
