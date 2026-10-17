"""Bounded Vista source expansion and fixed-seed representation training.

This job owns no hosted-agent credentials or outcome labels. Slurm owns its
lifetime; persistent results and recovery checkpoints survive SSH disconnects.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

from bench.neural.collect_sources import PARTITIONS, partition
from bench.neural.expand_corpus import expand
from bench.neural.prepare_corpus import prepare


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def file_hash(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def verify(source):
    source = Path(source)
    manifest = json.loads((source / "manifest.json").read_text())
    for name, expected in manifest["files"].items():
        if file_hash(source / name) != expected:
            raise ValueError("Immutable overnight input changed: " + name)
    return manifest


def repository_choices(records, excluded, *, train_count=128, validation_count=32):
    lock = json.loads(PARTITIONS.read_text())
    groups = {}
    for row in records:
        repo = row["repository"].lower()
        if partition(repo, lock) != row["split"] or row["split"] not in {"train", "validation"}:
            raise ValueError("Reserved repository or frozen partition mismatch")
        if repo in excluded:
            continue
        priority = sha256(("overnight-source-131:" + row["base_commit"]).encode()).hexdigest()
        if repo not in groups or priority < groups[repo][0]:
            groups[repo] = priority, row
    choices = []
    for split, count in (("train", train_count), ("validation", validation_count)):
        ordered = sorted((r for _, r in groups.values() if r["split"] == split),
                         key=lambda r: sha256(("overnight-source-131:" + r["repository"].lower()).encode()).hexdigest())
        choices.extend(ordered[:count])
    return choices


def bound_records(records, tokenizer, *, limits=None):
    """Retain whole verified bodies; choose the scale before fitting new weights."""
    limits = limits or {"train": 40_000_000, "validation": 10_000_000}
    counts = {s: 0 for s in limits}
    omitted = {s: 0 for s in limits}
    retained = []
    # Preserve observed search sources first; hash order is unrelated to outcomes.
    ordered = sorted(records, key=lambda r: (not bool(r.get("checkpoints")), r["source_sha256"]))
    for row in ordered:
        split = row["split"]
        size = len(tokenizer.tokenizer.encode(row["text"]).ids)
        if counts[split] + size > limits[split]:
            omitted[split] += 1
            continue
        counts[split] += size
        retained.append(row)
    if any(not counts[s] for s in limits):
        raise ValueError("Both frozen source partitions must remain nonempty")
    return retained, {"reference_token_counts": counts, "whole_bodies_omitted": omitted,
                      "reference_token_limits": limits,
                      "selection": "observed source first, then source SHA256; no outcomes or validation scores"}


def thread_probe(corpus, tokenizer_path, threads):
    import torch
    from torch.nn.utils.rnn import pad_sequence
    from bench.neural.train import batch_loss, read_corpus
    from contextfish.neural.model import BundleNetwork
    from contextfish.neural.tokenizer import SourceTokenizer
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    tokenizer = SourceTokenizer.load(tokenizer_path)
    records = read_corpus(corpus)
    windows = []
    for row in records:
        if row["split"] == "train":
            windows.extend(torch.tensor(w.ids) for w in tokenizer.windows(row["text"]))
        if len(windows) >= 8:
            break
    ids = pad_sequence(windows[:8], batch_first=True)
    model = BundleNetwork()
    optimizer = torch.optim.AdamW(model.encoder.parameters(), lr=3e-4)
    generator = torch.Generator().manual_seed(317)
    samples = []
    for index in range(4):
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        loss, _, _ = batch_loss(model, ids, generator)
        loss.backward()
        optimizer.step()
        if index:
            samples.append(time.perf_counter() - start)
    return {"threads": threads, "seconds_per_update_median": statistics.median(samples),
            "samples": samples, "parameters": model.parameter_count, "torch": str(torch.__version__)}


def run(source, output):
    import torch
    from bench.neural.source_relevance import prepare as prepare_relevance, train as train_relevance
    from bench.neural.train import train
    from contextfish.neural.tokenizer import SourceTokenizer
    source, output = Path(source).resolve(), Path(output).resolve()
    manifest = verify(source)
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    write(output / "job.json", {"source_identity": manifest["identity"], "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
          "host": platform.node(), "machine": platform.machine(), "torch": str(torch.__version__),
          "parameters": 4_640_070, "training_target": "source representation and weak logged-search relevance only",
          "outcome_training": "none", "seeds": [317, 811], "epochs_each": 3,
          "retention_limit_bytes": 10 << 30, "repository_network_workers": 4})
    base = source / "data/corpus.jsonl"
    records = [json.loads(x) for x in base.read_text().splitlines()]
    excluded = {r["repository"].lower() for r in json.loads((source / "data/previous-expansion-plan.json").read_text())["repository_choices"]}
    choices = repository_choices(records, excluded)
    expansion = output / "expansion"
    expansion.mkdir()
    write(expansion / "plan.json", {"choices": [{k: r[k] for k in ("repository", "base_commit", "split")} for r in choices],
          "source_bytes_per_repository": 2 << 20, "compressed_bytes_per_repository": 64 << 20,
          "existing_expansion_repositories_excluded": sorted(excluded), "network_workers": 4})
    results = []

    def collect(index, row):
        shard = expansion / f"input-{index:03d}.jsonl"
        shard.write_text(json.dumps(row) + "\n")
        target = expansion / f"repository-{index:03d}"
        try:
            report = expand(shard, target, source_limit=2 << 20, download_limit=64 << 20)
            return {"index": index, "repository": row["repository"], "status": "verified",
                    "bodies": report["unique_bodies"], "corpus": str(target / "corpus.jsonl")}
        except Exception as error:
            failure = {"index": index, "repository": row["repository"], "status": "failed; no partial source admitted",
                       "error": type(error).__name__ + ": " + str(error)}
            write(expansion / f"failure-{index:03d}.json", failure)
            return failure

    with ThreadPoolExecutor(max_workers=4) as pool:
        for future in as_completed([pool.submit(collect, i, row) for i, row in enumerate(choices)]):
            result = future.result()
            results.append(result)
            write(expansion / "progress.json", {"results": results, "seconds": time.monotonic() - started})
            print(json.dumps(result), flush=True)
    admitted = [Path(r["corpus"]) for r in results if r["status"] == "verified" and r["bodies"]]
    if not admitted:
        raise ValueError("No verified new source; refusing to relabel a duplicate baseline fit as expansion")
    merged = output / "merged"
    prepare([base, *admitted], merged)
    reference = SourceTokenizer.load(source / "data/tokenizer.json")
    bounded, scale = bound_records([json.loads(x) for x in (merged / "corpus.jsonl").read_text().splitlines()], reference)
    frozen = output / "frozen"
    frozen.mkdir()
    corpus = frozen / "corpus.jsonl"
    corpus.write_text("".join(json.dumps(r) + "\n" for r in bounded))
    scale.update({"corpus_sha256": file_hash(corpus), "bodies": len(bounded),
                  "reference_tokenizer_sha256": reference.sha256, "merged_manifest_sha256": file_hash(merged / "manifest.json"),
                  "source_license_provenance": "original immutable input licenses plus expansion/repository-*/licenses"})
    write(frozen / "manifest.json", scale)
    tokenizer = SourceTokenizer.train(r for r in bounded if r["split"] == "train")
    tokenizer_path = frozen / "tokenizer.json"
    tokenizer.save(tokenizer_path)
    actual = {s: sum(len(tokenizer.tokenizer.encode(r["text"]).ids) for r in bounded if r["split"] == s)
              for s in ("train", "validation")}
    write(frozen / "token-volume.json", {"actual_new_vocabulary_source_tokens": actual, "tokenizer_sha256": tokenizer.sha256})
    if actual["train"] > 50_000_000:
        raise ValueError("Actual train-only vocabulary exceeds prespecified 50M source-token ceiling; preserved for review")
    probes = []
    for threads in (4, 16, 32, 64, 128):
        try:
            value = subprocess.run([sys.executable, "-m", "bench.neural.overnight", "--probe", "--corpus", str(corpus),
                 "--tokenizer", str(tokenizer_path), "--threads", str(threads)], capture_output=True, text=True, timeout=90)
            if value.returncode:
                raise ValueError(value.stderr[-1000:])
            probes.append(json.loads(value.stdout))
        except (ValueError, subprocess.TimeoutExpired) as error:
            probes.append({"threads": threads, "error": str(error)})
        write(output / "thread-throughput.json", probes)
    valid = [p for p in probes if "seconds_per_update_median" in p]
    if not valid:
        raise RuntimeError("Every measured CPU training configuration failed")
    chosen = min(valid, key=lambda p: p["seconds_per_update_median"])["threads"]
    torch.set_num_threads(chosen)
    torch.set_num_interop_threads(1)
    write(output / "chosen-threads.json", {"threads": chosen, "criterion": "minimum median real forward/backward/optimizer time; 3 measured updates after warmup"})
    relevance = output / "weak-relevance-data"
    prepare_relevance(corpus, relevance)
    fits = []
    for seed in (317, 811):
        target = output / f"representation-seed-{seed}"
        trained = train(corpus, target, epochs=3, batch_size=8, seed=seed, device="cpu", tokenizer_path=tokenizer_path,
                        recovery_interval=1000)
        weak = output / f"weak-relevance-seed-{seed}"
        train_relevance(relevance, target / "best.pt", weak, epochs=12, seed=seed)
        fits.append({"seed": seed, "representation_model_sha256": trained["manifest"]["model_sha256"],
                     "representation": str(target), "weak_relevance": str(weak)})
        write(output / "completed-seeds.json", fits)
    write(output / "completed.json", {"status": "source-pretrained; outcome heads unrefined", "fits": fits,
          "actual_training_source_tokens": actual["train"], "seconds": time.monotonic() - started,
          "utility_or_efficiency_claim": False})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--threads", type=int)
    args = parser.parse_args()
    if args.probe:
        print(json.dumps(thread_probe(args.corpus, args.tokenizer, args.threads)))
    else:
        run(args.source, args.output)
