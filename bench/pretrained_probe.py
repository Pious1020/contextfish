#!/usr/bin/env python3
"""Prepare and score an isolated pretrained code-embedding probe.

The prepare subcommand runs in Contextfish's normal development environment
and freezes query/snippet pairs from the v3 generated-development handoff. The
score subcommand runs in a separate venv containing PyTorch/Transformers only.
Neither path reads sealed confirmation data or changes project dependencies.

Examples:
    uv run --extra dev --extra chess -- python bench/pretrained_probe.py prepare
    /tmp/contextfish-pretrained-probe/.venv/bin/python bench/pretrained_probe.py score
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEV_ROOT = Path("/tmp/contextfish-evaluator-dev-v3").resolve()
DEV_MANIFEST = DEV_ROOT / "fixtures.json"
PUBLIC_QUERIES = ROOT / "bench/manifests/pilot.issue-only.json"
WORK_ROOT = Path("/tmp/contextfish-pretrained-probe")
PAIRS_FILE = WORK_ROOT / "pairs.json"
RESULT_FILE = WORK_ROOT / "result.json"
MODEL_ID = "jinaai/jina-embeddings-v2-base-code"
MODEL_REVISION = "fa8baa2e34f0fe28aae07f9bd7bcd1215de41dce"
MODEL_CODE_ID = "jinaai/jina-bert-v2-qk-post-norm"
MODEL_CODE_REVISION = "84441b5f091d8f6b5e907d4f15774791fd2c8240"
MODEL_WEIGHT_SHA256 = "8b53bfd4ae2cd586004a6ca4a16551b630a2a1b1d655ff1ee9be1286a1781c5b"
MODEL_CODE_HASHES = {
    "configuration_bert.py": "3866dabde9264ef5057df1d0d7eefb4dbdf79a49e5bce6c699e7889792eaf650",
    "modeling_bert.py": "0b39ed77af135b9d19b831c83d72d189b776a43805a04294a8b6e968a37adf07",
}
DEFAULT_MAX_LENGTH = 512
MODEL_SUPPORTED_LENGTH = 8192
PAIR_TARGET = 128


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _fetch_model() -> None:
    """Download immutable model/code revisions and localize auto_map imports."""
    import shutil

    from huggingface_hub import snapshot_download

    model_snapshot = snapshot_download(
        repo_id=MODEL_ID,
        revision=MODEL_REVISION,
        local_dir=str(WORK_ROOT / "embedding"),
        allow_patterns=[
            "README.md", "config.json", "model.safetensors", "tokenizer.json",
            "tokenizer_config.json", "special_tokens_map.json", "vocab.json", "merges.txt",
        ],
    )
    code_snapshot = snapshot_download(
        repo_id=MODEL_CODE_ID,
        revision=MODEL_CODE_REVISION,
        local_dir=str(WORK_ROOT / "custom-code"),
        allow_patterns=["configuration_bert.py", "modeling_bert.py"],
    )
    target = WORK_ROOT / "model-fa8baa2"
    target.mkdir(parents=True, exist_ok=True)
    for filename in (
        "README.md", "config.json", "model.safetensors", "tokenizer.json",
        "tokenizer_config.json", "special_tokens_map.json", "vocab.json", "merges.txt",
    ):
        source = Path(model_snapshot) / filename
        if source.exists():
            destination = target / filename
            if destination.exists() or destination.is_symlink():
                destination.unlink()
            destination.symlink_to(source)
    for filename in MODEL_CODE_HASHES:
        source = Path(code_snapshot) / filename
        actual = _sha256_file(source)
        if actual != MODEL_CODE_HASHES[filename]:
            raise ValueError(f"unexpected pinned custom code hash for {filename}: {actual}")
        destination = target / filename
        if destination.exists() or destination.is_symlink():
            destination.unlink()
        destination.symlink_to(source)
    config_path = target / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["auto_map"] = {
        "AutoConfig": "configuration_bert.JinaBertConfig",
        "AutoModel": "modeling_bert.JinaBertModel",
        "AutoModelForMaskedLM": "modeling_bert.JinaBertForMaskedLM",
        "AutoModelForSequenceClassification": "modeling_bert.JinaBertForSequenceClassification",
    }
    config_path.unlink()
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    weight_hash = _sha256_file(target / "model.safetensors")
    if weight_hash != MODEL_WEIGHT_SHA256:
        raise ValueError(f"unexpected model weight hash: {weight_hash}")
    print(json.dumps({
        "model_dir": str(target),
        "model_revision": MODEL_REVISION,
        "model_code_revision": MODEL_CODE_REVISION,
        "weights_sha256": weight_hash,
        "model_code_sha256": MODEL_CODE_HASHES,
        "note": "config auto_map was patched to use the separately pinned local code snapshot",
    }, indent=2))


def _freeze_pair_manifest() -> dict[str, Any]:
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT / "bench"))
    from contextfish.evaluator_bm25 import evaluate as evaluate_bm25
    from contextfish.indexer import build_index
    from contextfish.retrieval import retrieve
    from selection_quality import _freeze_source, _requirement_match

    raw = DEV_MANIFEST.read_bytes()
    spec = json.loads(raw)
    if not isinstance(spec, dict) or spec.get("split") != "development":
        raise ValueError("the v3 development handoff is not declared as development")
    if spec.get("status") != "generated-development-training-not-real-heldout":
        raise ValueError("unexpected dev-handoff status; refusing an unreviewed fixture set")
    if spec.get("generated_not_real_heldout") is not True:
        raise ValueError("the handoff must explicitly declare generated-development data")
    cases = spec.get("cases")
    if not isinstance(cases, list) or len(cases) != 12:
        raise ValueError("expected exactly the twelve v3 development cases")
    if any(case.get("split") != "development" for case in cases):
        raise ValueError("only development cases may be read")

    public_raw = PUBLIC_QUERIES.read_bytes()
    public_spec = json.loads(public_raw)
    # These are the ten development public SWE-bench Lite query texts. The
    # heldout query records are not used as probe inputs.
    public_queries = [
        {"id": case["id"], "query": case["task"]}
        for case in public_spec.get("tasks", [])
        if case.get("split") == "development"
    ]
    if len(public_queries) != 10 or any(not row["query"] for row in public_queries):
        raise ValueError("expected ten development-only public query texts")

    rows: list[dict[str, Any]] = []
    by_case: dict[str, dict[str, Any]] = {}
    case_labels: dict[str, dict[str, Any]] = {}
    bm25_full_index_seconds = 0.0
    bm25_retrieved_pool_seconds = 0.0
    bm25_public_smoke_seconds = 0.0
    index_seconds = 0.0
    dev_pair_count = 0

    for case in cases:
        case_id = str(case["id"])
        repo = Path(case["repo_path"]).resolve(strict=True)
        try:
            repo.relative_to(DEV_ROOT)
        except ValueError as exc:
            raise ValueError(f"{case_id}: repo is outside the v3 development tree") from exc
        _freeze_source(repo, case.get("base_commit"))
        for relative, expected_hash in case.get("file_sha256", {}).items():
            actual_hash = _sha256_bytes((repo / relative).read_bytes())
            if actual_hash != expected_hash:
                raise ValueError(f"{case_id}: source hash mismatch for {relative}")

        started = time.perf_counter()
        index = build_index(repo)
        index_seconds += time.perf_counter() - started
        task = str(case.get("task", ""))
        diagnostics = str(case.get("diagnostics", ""))
        retrieved = retrieve(index, task, diagnostics)
        retrieved_by_id = {item["id"]: item for item in retrieved["candidates"]}
        all_candidates = deepcopy(index["snippets"])
        for candidate in all_candidates:
            candidate["mandatory"] = False
            candidate.setdefault("value", 0)
            candidate.setdefault("covers", [])
            candidate.setdefault("reasons", [])
            candidate.setdefault("conflicts", [])
        started = time.perf_counter()
        bm25_result = evaluate_bm25(
            index,
            task,
            diagnostics,
            {"candidates": all_candidates, "relationships": []},
        )
        bm25_full_index_seconds += time.perf_counter() - started
        bm25_by_id = {item["id"]: item for item in bm25_result["candidates"]}
        started = time.perf_counter()
        retrieved_bm25 = evaluate_bm25(index, task, diagnostics, retrieved)
        bm25_retrieved_pool_seconds += time.perf_counter() - started
        retrieved_bm25_by_id = {item["id"]: item for item in retrieved_bm25["candidates"]}
        case_labels[case_id] = {
            "archetype": str(case.get("archetype", "")),
            "evidence": deepcopy(case["evidence"]),
            "retrieved_candidate_ids": [item["id"] for item in retrieved["candidates"]],
            "indexed_candidate_ids": [item["id"] for item in index["snippets"]],
        }

        total_positive_weight = sum(float(req.get("weight", 1)) for req in case["evidence"])
        if total_positive_weight <= 0:
            raise ValueError(f"{case_id}: no positive evidence weight")
        for candidate in index["snippets"]:
            positive_weight = sum(
                float(requirement.get("weight", 1))
                for requirement in case["evidence"]
                if _requirement_match([candidate], requirement)[0]
            )
            negative = any(
                _requirement_match([candidate], requirement)[0]
                for requirement in case.get("negative_evidence", [])
            )
            if positive_weight and negative:
                raise ValueError(f"{case_id}: one snippet matches both positive and explicit negative evidence")
            pool_candidate = retrieved_by_id.get(candidate["id"])
            rows.append({
                "pair_id": f"dev:{case_id}:{candidate['id']}",
                "group": "development",
                "case_id": case_id,
                "archetype": str(case.get("archetype", "")),
                "query": task,
                "diagnostics": diagnostics,
                "candidate_id": candidate["id"],
                "path": candidate.get("path", ""),
                "kind": candidate.get("kind", ""),
                "whole_file": candidate.get("whole_file") is True,
                "start_line": candidate.get("start_line"),
                "end_line": candidate.get("end_line"),
                "text": candidate.get("text", ""),
                "positive_weight": positive_weight,
                "positive_fraction": min(1.0, positive_weight / total_positive_weight),
                "explicit_negative": negative,
                "judgment": "positive" if positive_weight else "explicit_negative" if negative else "unjudged",
                "in_retrieval_pool": candidate["id"] in retrieved_by_id,
                "retrieval_value": int(pool_candidate.get("value", 0)) if pool_candidate else None,
                "bm25f_value": int(bm25_by_id[candidate["id"]]["value"]),
                "retrieved_bm25f_value": (
                    int(retrieved_bm25_by_id[candidate["id"]]["value"])
                    if candidate["id"] in retrieved_bm25_by_id else None
                ),
                "source_sha256": candidate.get("sha256"),
                "index_path": str(repo),
                "index": index,
            })
            dev_pair_count += 1
        by_case[case_id] = {
            "query": task,
            "diagnostics": diagnostics,
            "index": index,
            "repo_path": str(repo),
        }

    if dev_pair_count != 116:
        raise ValueError(f"expected 116 indexed source pairs from the v3 cases, saw {dev_pair_count}")

    # Add twelve unlabeled smoke pairs: the ten public dev query texts are
    # paired with generated-v3 snippets solely to round the inference workload
    # to 128 and measure mixed-query text lengths. These cross-corpus pairs
    # are excluded from every relevance/separation statistic.
    source_candidates = [row for row in rows if row["group"] == "development"]
    public_rows: list[dict[str, Any]] = []
    for position, public_query in enumerate(public_queries):
        count = 2 if position < 2 else 1
        for replica in range(count):
            source = source_candidates[(position * 7 + replica * 13) % len(source_candidates)]
            index = by_case[source["case_id"]]["index"]
            bm25_candidates = deepcopy(index["snippets"])
            for candidate in bm25_candidates:
                candidate["mandatory"] = False
                candidate.setdefault("value", 0)
                candidate.setdefault("covers", [])
                candidate.setdefault("reasons", [])
                candidate.setdefault("conflicts", [])
            started = time.perf_counter()
            bm25_result = evaluate_bm25(
                index,
                public_query["query"],
                "",
                {"candidates": bm25_candidates, "relationships": []},
            )
            bm25_public_smoke_seconds += time.perf_counter() - started
            bm25_by_id = {item["id"]: item for item in bm25_result["candidates"]}
            public_rows.append({
                "pair_id": f"public-smoke:{public_query['id']}:{replica}",
                "group": "public_query_smoke_unlabeled",
                "case_id": source["case_id"],
                "public_query_id": public_query["id"],
                "archetype": "",
                "query": public_query["query"],
                "diagnostics": "",
                "candidate_id": source["candidate_id"],
                "path": source["path"],
                "kind": source["kind"],
                "whole_file": source["whole_file"],
                "start_line": source["start_line"],
                "end_line": source["end_line"],
                "text": source["text"],
                "positive_weight": 0,
                "positive_fraction": 0.0,
                "explicit_negative": False,
                "judgment": "unjudged",
                "in_retrieval_pool": False,
                "retrieval_value": None,
                "bm25f_value": int(bm25_by_id[source["candidate_id"]]["value"]),
                "source_sha256": source["source_sha256"],
                "index_path": source["index_path"],
            })

    all_rows = rows + public_rows
    if len(all_rows) != PAIR_TARGET:
        raise ValueError(f"expected {PAIR_TARGET} total pairs, got {len(all_rows)}")
    # Remove internal index structures before serializing the immutable pair set.
    serializable_rows = [{key: value for key, value in row.items() if key != "index"} for row in all_rows]
    payload = {
        "schema": "contextfish.pretrained-probe.pairs.v1",
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "model_code_id": MODEL_CODE_ID,
        "model_code_revision": MODEL_CODE_REVISION,
        "dev_manifest": str(DEV_MANIFEST),
        "dev_manifest_sha256": _sha256_bytes(raw),
        "public_query_manifest": str(PUBLIC_QUERIES),
        "public_query_manifest_sha256": _sha256_bytes(public_raw),
        "dev_case_count": len(cases),
        "public_dev_query_count": len(public_queries),
        "development_pair_count": len(rows),
        "public_smoke_pair_count": len(public_rows),
        "case_labels": case_labels,
        "pairs": serializable_rows,
        "preparation_timing": {
            "index_build_seconds_total": index_seconds,
            "bm25f_full_index_seconds_total": bm25_full_index_seconds,
            "bm25f_retrieved_pool_seconds_total": bm25_retrieved_pool_seconds,
            "bm25f_public_smoke_seconds_total": bm25_public_smoke_seconds,
            "note": "source indexing is excluded from neural inference timing; BM25F control is separately timed on all indexed snippets and the actual 56-item retrieval pools",
        },
    }
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    PAIRS_FILE.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "pair_manifest": str(PAIRS_FILE),
        "development_pairs": len(rows),
        "public_smoke_pairs": len(public_rows),
        "total_pairs": len(all_rows),
        "bm25f_full_index_seconds": bm25_full_index_seconds,
        "bm25f_retrieved_pool_seconds": bm25_retrieved_pool_seconds,
        "index_build_seconds": index_seconds,
        "development_manifest_sha256": payload["dev_manifest_sha256"],
        "public_manifest_sha256": payload["public_query_manifest_sha256"],
    }, indent=2))
    return payload


def _score_pairs(max_length: int = DEFAULT_MAX_LENGTH) -> dict[str, Any]:
    import re

    import numpy as np
    import torch
    import torch.nn.functional as functional
    from transformers import AutoModel, AutoTokenizer

    if not PAIRS_FILE.is_file():
        raise FileNotFoundError(f"run the prepare subcommand first: {PAIRS_FILE}")
    pair_spec = json.loads(PAIRS_FILE.read_text(encoding="utf-8"))
    if pair_spec.get("dev_manifest") != str(DEV_MANIFEST):
        raise ValueError("pair manifest is not from the approved v3 dev handoff")
    pairs = pair_spec.get("pairs")
    if not isinstance(pairs, list) or len(pairs) != PAIR_TARGET:
        raise ValueError("pair manifest must contain exactly 128 pairs")
    model_dir = WORK_ROOT / "model-fa8baa2"
    if not (model_dir / "model.safetensors").is_file():
        raise FileNotFoundError(f"run `fetch-model` in the isolated venv first: {model_dir}")

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.set_num_interop_threads(1)
    started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    model = AutoModel.from_pretrained(
        str(model_dir),
        trust_remote_code=True,
        local_files_only=True,
        use_safetensors=True,
        torch_dtype=torch.float32,
    ).to("cpu")
    model.eval()
    load_seconds = time.perf_counter() - started

    def _encode(texts: list[str]) -> tuple[np.ndarray, list[int]]:
        all_embeddings: list[np.ndarray] = []
        original_lengths: list[int] = []
        # Small batches avoid shape-padding long file snippets against one another.
        for offset in range(0, len(texts), 8):
            batch = texts[offset : offset + 8]
            untruncated = tokenizer(batch, padding=False, truncation=False, add_special_tokens=True)
            original_lengths.extend(len(ids) for ids in untruncated["input_ids"])
            encoded = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
                add_special_tokens=True,
            )
            with torch.inference_mode():
                hidden = model(**encoded).last_hidden_state
                mask = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                pooled = functional.normalize(pooled, p=2, dim=1)
            all_embeddings.append(pooled.cpu().numpy().astype("float32", copy=False))
        if not all_embeddings:
            return np.zeros((0, 768), dtype="float32"), original_lengths
        return np.concatenate(all_embeddings, axis=0), original_lengths

    unique_queries = list(dict.fromkeys(str(row["query"]) for row in pairs))
    # Encode one document per pair so the measured 128-pair pass includes the
    # full document-embedding work; query embeddings are cached by exact text.
    query_started = time.perf_counter()
    query_vectors, query_lengths = _encode(unique_queries)
    query_seconds = time.perf_counter() - query_started
    query_by_text = {query: query_vectors[i] for i, query in enumerate(unique_queries)}

    doc_texts = [str(row["text"]) for row in pairs]
    # Warm-up one short encoding outside the reported pair timings.
    _encode(["warmup short source symbol"])
    inference_started = time.perf_counter()
    doc_vectors, doc_lengths = _encode(doc_texts)
    model_doc_seconds = time.perf_counter() - inference_started
    scoring_started = time.perf_counter()
    neural_scores = [
        float(np.dot(query_by_text[str(row["query"])], doc_vectors[position]))
        for position, row in enumerate(pairs)
    ]
    dot_seconds = time.perf_counter() - scoring_started

    retrieved_positions = [
        position for position, row in enumerate(pairs)
        if row["group"] == "development" and row["in_retrieval_pool"]
    ]
    if len(retrieved_positions) != 56:
        raise ValueError(f"expected 56 baseline retrieved candidates, saw {len(retrieved_positions)}")
    retrieved_texts = [doc_texts[position] for position in retrieved_positions]
    retrieved_query_texts = [str(pairs[position]["query"]) for position in retrieved_positions]
    retrieved_query_vectors = {text: query_by_text[text] for text in retrieved_query_texts}
    steady_runs: list[float] = []
    for _ in range(3):
        started = time.perf_counter()
        repeat_vectors, _ = _encode(retrieved_texts)
        _ = [
            float(np.dot(retrieved_query_vectors[retrieved_query_texts[i]], repeat_vectors[i]))
            for i in range(len(retrieved_positions))
        ]
        steady_runs.append(time.perf_counter() - started)

    # Realistic repeated retrieval after one-time snippet embedding: query
    # vectors are encoded online while the 56 retrieved document vectors are
    # already in an index. Include cosine ranking in this per-task latency.
    online_latencies: list[float] = []
    development_queries = list(dict.fromkeys(
        str(row["query"]) for row in pairs
        if row["group"] == "development" and row["in_retrieval_pool"]
    ))
    for query in development_queries:
        positions = [
            i for i, row in enumerate(pairs)
            if row["group"] == "development" and row["in_retrieval_pool"] and row["query"] == query
        ]
        started = time.perf_counter()
        query_vector, _ = _encode([query])
        _ = [float(np.dot(query_vector[0], doc_vectors[position])) for position in positions]
        online_latencies.append(time.perf_counter() - started)

    # Per-query latency is recorded separately to expose online work after the
    # offline document embedding/index has been built.
    per_query_seconds: list[float] = []
    for query in unique_queries:
        started = time.perf_counter()
        _encode([query])
        per_query_seconds.append(time.perf_counter() - started)

    def _separation(key: str, *, pool_only: bool = False) -> dict[str, Any]:
        grouped: dict[str, list[tuple[dict[str, Any], float]]] = defaultdict(list)
        for row, score in zip(pairs, neural_scores):
            if row["group"] == "development" and (not pool_only or row["in_retrieval_pool"]):
                if key == "neural":
                    value = score
                elif pool_only:
                    value = float(row["retrieved_bm25f_value"])
                else:
                    value = float(row["bm25f_value"])
                grouped[row["case_id"]].append((row, value))
        comparisons = 0
        wins = 0.0
        margins: list[float] = []
        for values in grouped.values():
            positives = [value for row, value in values if float(row["positive_fraction"]) > 0]
            negatives = [value for row, value in values if row["explicit_negative"]]
            for positive in positives:
                for negative in negatives:
                    comparisons += 1
                    wins += 1.0 if positive > negative else 0.5 if positive == negative else 0.0
                    margins.append(positive - negative)
        return {
            "pairwise_positive_over_explicit_negative_accuracy": wins / comparisons if comparisons else None,
            "positive_vs_explicit_negative_pairs": comparisons,
            "mean_positive_minus_negative_score": statistics.mean(margins) if margins else None,
            "judgment_policy": "only explicit negative_evidence is negative; unmatched snippets are unjudged",
        }

    def _means() -> dict[str, dict[str, float | int]]:
        result: dict[str, dict[str, float | int]] = {}
        for label in ("positive", "explicit_negative", "unjudged"):
            scores = [
                score for row, score in zip(pairs, neural_scores)
                if row["group"] == "development" and row["judgment"] == label
            ]
            bm25_scores = [
                float(row["bm25f_value"]) for row in pairs
                if row["group"] == "development" and row["judgment"] == label
            ]
            result[label] = {
                "count": len(scores),
                "neural_mean_cosine": statistics.mean(scores) if scores else 0.0,
                "bm25f_mean_value": statistics.mean(bm25_scores) if bm25_scores else 0.0,
            }
        return result

    def _requirement_matches(selected: list[dict[str, Any]], requirement: dict[str, Any]) -> bool:
        # Keep the benchmark's path-local matching semantics: path alone does
        # not count; all declared symbol/literal/span predicates must hold.
        path = requirement.get("path")
        path_rows = [row for row in selected if row.get("path") == path]
        if not path_rows:
            return False
        combined = "\n".join(str(row.get("text", "")) for row in path_rows)
        for symbol in requirement.get("symbols", []):
            if re.search(rf"(?<![A-Za-z_0-9]){re.escape(symbol)}(?![A-Za-z_0-9])", combined) is None:
                return False
        for literal in requirement.get("literals", []):
            if literal not in combined:
                return False
        span = requirement.get("span")
        if span is not None:
            start, end = span.get("start_line"), span.get("end_line")
            mode = span.get("mode", "overlap")
            matched = False
            for row in path_rows:
                lo, hi = row.get("start_line"), row.get("end_line")
                if not isinstance(lo, int) or not isinstance(hi, int):
                    continue
                if (lo <= start and hi >= end) if mode == "contains" else (lo <= end and hi >= start):
                    matched = True
                    break
            if not matched:
                return False
        return bool(requirement.get("symbols") or requirement.get("literals") or span is not None)

    def _positive_recall(*, pool_only: bool, exclude_whole_files: bool, scorer: str) -> dict[str, Any]:
        case_rows: list[dict[str, Any]] = []
        total_weight = 0.0
        hit_weight = 0.0
        for case_id, annotation in pair_spec["case_labels"].items():
            candidates = [
                row for row in pairs
                if row["group"] == "development"
                and row["case_id"] == case_id
                and (not pool_only or row["in_retrieval_pool"])
                and (not exclude_whole_files or not row["whole_file"])
            ]
            requirements = annotation["evidence"]
            weight_sum = sum(float(req.get("weight", 1)) for req in requirements)
            k = min(len(candidates), max(1, len(requirements))) if candidates else 0
            sorted_candidates = sorted(
                candidates,
                key=lambda row: (
                    -float(row["retrieved_bm25f_value"] if scorer == "bm25f_pool" else row["bm25f_value"])
                    if scorer.startswith("bm25f")
                    else -float(score_by_id[row["pair_id"]]),
                    str(row["candidate_id"]),
                ),
            )
            selected = sorted_candidates[:k]
            case_hit = sum(
                float(requirement.get("weight", 1))
                for requirement in requirements
                if _requirement_matches(selected, requirement)
            )
            recall = case_hit / weight_sum if weight_sum else 0.0
            total_weight += weight_sum
            hit_weight += case_hit
            case_rows.append({
                "case_id": case_id,
                "archetype": annotation["archetype"],
                "candidate_count": len(candidates),
                "k": k,
                "weighted_recall": recall,
                "missing_requirements": [
                    req.get("id") for req in requirements if not _requirement_matches(selected, req)
                ],
            })
        return {
            "selection_scope": "retrieval pool" if pool_only else "all indexed snippets",
            "whole_file_candidates": "excluded" if exclude_whole_files else "included",
            "ranker": scorer,
            "k_policy": "min(eligible candidate count, max(1, positive evidence requirement count)); empty pools use K=0 and recall 0",
            "task_count": len(case_rows),
            "macro_mean_task_weighted_recall": statistics.mean(row["weighted_recall"] for row in case_rows) if case_rows else 0.0,
            "micro_weighted_recall": hit_weight / total_weight if total_weight else 0.0,
            "case_results": case_rows,
        }

    score_by_id = {row["pair_id"]: score for row, score in zip(pairs, neural_scores)}
    recall_metrics: dict[str, Any] = {}
    for scope_name, pool_only in (("all_indexed", False), ("retrieved_pool", True)):
        for file_scope_name, exclude_whole_files in (("include_whole_files", False), ("exclude_whole_files", True)):
            for scorer_name in ("jina_code_embedding", "bm25f_all_index", "bm25f_pool"):
                # BM25F pool scores are not defined for candidates omitted from
                # the pool; only report them on the pool scope.
                if scorer_name == "bm25f_pool" and not pool_only:
                    continue
                recall_metrics[f"{scope_name}/{file_scope_name}/{scorer_name}"] = _positive_recall(
                    pool_only=pool_only,
                    exclude_whole_files=exclude_whole_files,
                    scorer=scorer_name,
                )
    indirect_case_ids = [
        case_id for case_id, annotation in pair_spec["case_labels"].items()
        if annotation["archetype"] == "indirect_behavior_description"
    ]
    by_recall_key = {
        key: {row["case_id"]: row for row in value["case_results"]}
        for key, value in recall_metrics.items()
    }
    indirect_missing_pool = []
    for case_id in indirect_case_ids:
        bm25_pool = by_recall_key["retrieved_pool/include_whole_files/bm25f_pool"][case_id]
        if bm25_pool["weighted_recall"] >= 1.0:
            continue
        indirect_missing_pool.append({
            "case_id": case_id,
            "baseline_pool_weighted_recall": bm25_pool["weighted_recall"],
            "baseline_pool_missing_requirements": bm25_pool["missing_requirements"],
            "all_indexed_jina_weighted_recall": by_recall_key["all_indexed/include_whole_files/jina_code_embedding"][case_id]["weighted_recall"],
            "all_indexed_bm25f_weighted_recall": by_recall_key["all_indexed/include_whole_files/bm25f_all_index"][case_id]["weighted_recall"],
            "retrieved_pool_jina_weighted_recall": by_recall_key["retrieved_pool/include_whole_files/jina_code_embedding"][case_id]["weighted_recall"],
            "retrieved_pool_bm25f_weighted_recall": bm25_pool["weighted_recall"],
        })

    all_lengths = query_lengths + doc_lengths
    result = {
        "schema": "contextfish.pretrained-probe.result.v1",
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "model_code_id": MODEL_CODE_ID,
        "model_code_revision": MODEL_CODE_REVISION,
        "weights_sha256": _sha256_file(model_dir / "model.safetensors"),
        "model_code_sha256": {
            filename: _sha256_file(model_dir / filename) for filename in MODEL_CODE_HASHES
        },
        "pair_manifest_sha256": hashlib.sha256(PAIRS_FILE.read_bytes()).hexdigest(),
        "runtime": {
            "platform": sys.platform,
            "machine": os.uname().machine,
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "transformers": __import__("transformers").__version__,
            "device": "cpu",
            "torch_threads": torch.get_num_threads(),
            "max_length_tokens": max_length,
            "model_supported_length_tokens": MODEL_SUPPORTED_LENGTH,
            "model_training_length_tokens": 512,
            "query_count_unique": len(unique_queries),
            "candidate_document_encodes": len(doc_texts),
            "pair_count": len(pairs),
            "truncated_input_count": sum(length > max_length for length in all_lengths),
            "max_original_input_tokens": max(all_lengths, default=0),
            "model_load_seconds": load_seconds,
            "unique_query_embed_seconds": query_seconds,
            "128_document_embed_seconds": model_doc_seconds,
            "128_pair_dot_product_seconds": dot_seconds,
            "total_embedding_and_pair_scoring_seconds": query_seconds + model_doc_seconds + dot_seconds,
            "cold_start_plus_embedding_and_scoring_seconds": load_seconds + query_seconds + model_doc_seconds + dot_seconds,
            "per_unique_query_encode_median_seconds": statistics.median(per_query_seconds) if per_query_seconds else 0.0,
            "per_unique_query_encode_p95_seconds": sorted(per_query_seconds)[max(0, math.ceil(0.95 * len(per_query_seconds)) - 1)] if per_query_seconds else 0.0,
            "pair_rate_including_query_and_document_embedding": len(pairs) / max(query_seconds + model_doc_seconds + dot_seconds, 1e-9),
            "retrieved_candidate_pair_count": len(retrieved_positions),
            "retrieved_candidate_steady_repeat_count": len(steady_runs),
            "retrieved_candidate_steady_seconds_per_56_pairs": steady_runs,
            "retrieved_candidate_steady_median_seconds_per_56_pairs": statistics.median(steady_runs),
            "retrieved_candidate_steady_median_seconds_per_pair": statistics.median(steady_runs) / len(retrieved_positions),
            "bm25f_control_evaluator_seconds_full_index": pair_spec["preparation_timing"]["bm25f_full_index_seconds_total"],
            "bm25f_control_evaluator_seconds_retrieved_pools": pair_spec["preparation_timing"]["bm25f_retrieved_pool_seconds_total"],
            "preindexed_retrieved56_online_query_plus_rank_median_seconds": statistics.median(online_latencies) if online_latencies else 0.0,
            "preindexed_retrieved56_online_query_plus_rank_p95_seconds": sorted(online_latencies)[max(0, math.ceil(0.95 * len(online_latencies)) - 1)] if online_latencies else 0.0,
            "preindexed_retrieved56_online_query_plus_rank_seconds_by_task": online_latencies,
            "note": "source indexing and cold model download excluded; separate model-load and measured CPU inference phases",
        },
        "scores": [
            {
                "pair_id": row["pair_id"],
                "group": row["group"],
                "case_id": row["case_id"],
                "public_query_id": row.get("public_query_id"),
                "candidate_id": row["candidate_id"],
                "path": row["path"],
                "kind": row["kind"],
                "whole_file": row["whole_file"],
                "judgment": row["judgment"],
                "neural_cosine": score,
                "bm25f_value": row["bm25f_value"],
                "in_retrieval_pool": row["in_retrieval_pool"],
            }
            for row, score in zip(pairs, neural_scores)
        ],
        "development_score_means": _means(),
        "separation": {
            "all_indexed_development_snippets": {
                "jina_code_embedding": _separation("neural"),
                "bm25f_control": _separation("bm25"),
            },
            "actual_retrieved_pool_only": {
                "jina_code_embedding": _separation("neural", pool_only=True),
                "bm25f_control": _separation("bm25", pool_only=True),
            },
        },
        "positive_only_weighted_recall_at_k": recall_metrics,
        "indirect_cases_missing_baseline_pool_evidence": indirect_missing_pool,
        "interpretation_limits": [
            "These are twelve generated development cases, not real heldout cases.",
            "Only declared explicit negative evidence is a negative; unmatched candidates remain unjudged.",
            "The twelve public-query smoke pairs are cross-corpus and are excluded from quality statistics.",
            "Embedding separation on these author-created cases is not evidence of coding-agent causal utility.",
        ],
    }
    result_path = RESULT_FILE if max_length == DEFAULT_MAX_LENGTH else WORK_ROOT / f"result-{max_length}.json"
    result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "result": str(result_path),
        "weights_sha256": result["weights_sha256"],
        "runtime": result["runtime"],
        "development_score_means": result["development_score_means"],
        "separation": result["separation"],
        "positive_only_weighted_recall_at_k": {
            key: {
                "micro_weighted_recall": value["micro_weighted_recall"],
                "macro_mean_task_weighted_recall": value["macro_mean_task_weighted_recall"],
                "candidate_count_policy": value["whole_file_candidates"],
            }
            for key, value in result["positive_only_weighted_recall_at_k"].items()
        },
        "indirect_cases_missing_baseline_pool_evidence": result[
            "indirect_cases_missing_baseline_pool_evidence"
        ],
    }, indent=2))
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("fetch-model", "prepare", "score"))
    parser.add_argument("--max-length", type=int, choices=(512, 2048), default=DEFAULT_MAX_LENGTH,
                        help="per-query/document token cap for the score command (default: 512)")
    args = parser.parse_args()
    if args.command == "fetch-model":
        _fetch_model()
    elif args.command == "prepare":
        _freeze_pair_manifest()
    else:
        _score_pairs(args.max_length)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
