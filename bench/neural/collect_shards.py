"""Bounded, restartable body joins; four network workers, no trajectory execution.

Each immutable shard has its own source/object ceilings. Completed shards are
verified on resume, then duplicate groups are quarantined across ALL shards.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
import time

from bench.neural.collect_sources import PARTITIONS, collect


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def collect_shards(audit, output, *, shards=32, workers=4, source_limit=128 << 20):
    if not 1 <= workers <= 8 or shards < workers or source_limit < shards:
        raise ValueError("Bounded network concurrency and positive shard budgets required")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    identity = {"audit_sha256": sha256(Path(audit).read_bytes()).hexdigest(), "shards": shards,
                "workers": workers, "source_limit_bytes": source_limit,
                "partition_lock_sha256": sha256(PARTITIONS.read_bytes()).hexdigest(),
                "collector_sha256": sha256(Path(__file__).with_name("collect_sources.py").read_bytes()).hexdigest()}
    plan = output / "plan.json"
    if plan.exists() and json.loads(plan.read_text()) != identity:
        raise ValueError("Existing collection belongs to a different immutable plan")
    write(plan, identity)
    buckets = [[] for _ in range(shards)]
    groups = {}
    for line in Path(audit).read_text().splitlines():
        row = json.loads(line)
        if row["status"] == "base_join_eligible":
            groups.setdefault((row["repository"].lower(), row["base_commit"]), []).append(row)
    # Round-robin sorted repo/revisions balances the number of network fetches.
    for index, (_, rows) in enumerate(sorted(groups.items())):
        buckets[index % shards].extend(rows)
    started = time.monotonic()

    def run(index):
        shard = output / f"shard-{index:03d}"
        audit_path = output / f"audit-{index:03d}.jsonl"
        data = "".join(json.dumps(row) + "\n" for row in buckets[index])
        if audit_path.exists() and audit_path.read_text() != data:
            raise ValueError("Shard audit changed")
        audit_path.write_text(data)
        manifest_path = shard / "manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text())
            if manifest["audit_sha256"] != sha256(data.encode()).hexdigest() or manifest["corpus_sha256"] != sha256((shard / "corpus.jsonl").read_bytes()).hexdigest():
                raise ValueError("Completed source shard hash mismatch")
            return index, manifest
        # Failed partial shards are preserved for review, never overwritten.
        if shard.exists():
            raise ValueError(f"Incomplete shard requires review before resuming: {shard}")
        return index, collect(audit_path, shard, source_limit=source_limit // shards)

    completed = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for future in as_completed([pool.submit(run, i) for i in range(shards)]):
            index, manifest = future.result()
            completed.append({"shard": index, "body_records": manifest["body_records"], "failures": len(manifest["failures"])})
            write(output / "progress.json", {"completed": sorted(completed, key=lambda r: r["shard"]), "seconds": time.monotonic() - started})
            print(json.dumps(completed[-1]), flush=True)
    records, splits, manifests = [], {}, []
    for index in range(shards):
        shard = output / f"shard-{index:03d}"
        manifests.append(json.loads((shard / "manifest.json").read_text()))
        for line in (shard / "corpus.jsonl").read_text().splitlines():
            row = json.loads(line)
            for license in row.get("license_artifacts", []):
                license["artifact"] = f"{shard.name}/" + license["artifact"]
                if sha256((output / license["artifact"]).read_bytes()).hexdigest() != license["sha256"]:
                    raise ValueError("Source license integrity mismatch")
            records.append(row)
            splits.setdefault(row["source_sha256"], set()).add(row["split"])
    conflicts = {key for key, values in splits.items() if len(values) > 1}
    records = [row for row in records if row["source_sha256"] not in conflicts]
    corpus = output / "corpus.jsonl"
    corpus.write_text("".join(json.dumps(row) + "\n" for row in records))
    report = {"schema": "contextfish.body-join-shards.v1", **identity,
              "body_records": len(records), "unique_tasks": len({task for r in records for task in r["task_ids"]}),
              "unique_repositories": len({r["repository"].lower() for r in records}),
              "source_bytes": sum(m["source_bytes"] for m in manifests), "split_sources": dict(Counter(r["split"] for r in records)),
              "duplicate_groups_quarantined": sorted(conflicts), "failures": sum(len(m["failures"]) for m in manifests),
              "corpus_sha256": sha256(corpus.read_bytes()).hexdigest(), "seconds": time.monotonic() - started,
              "source_license_files": sum(len(g["files"]) for m in manifests for g in m["licenses"]),
              "future_patch_columns_read": [], "status": "verified source bodies; token volume and validation curves pending"}
    write(output / "manifest.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(collect_shards(args.audit, args.output)))
