"""Offline JSON-in/JSON-out scoring CLI for the isolated semantic model."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time
from typing import Any


DEFAULT_MODEL_DIR = Path("/tmp/contextfish-semantic-v3/model")
MAX_LENGTH = 384
MAX_QUERY_TOKENS = 192
BATCH_SIZE = 16


def _model_query(tokenizer: Any, task: str, diagnostics: str) -> str:
    task_ids = tokenizer.encode(task, add_special_tokens=False)
    diagnostic_ids = tokenizer.encode(diagnostics, add_special_tokens=False) if diagnostics else []
    # Keep a short diagnostic prefix and suffix so both paths and terminal
    # exception text survive a long stack trace.
    if len(diagnostic_ids) > 64:
        diagnostic_ids = diagnostic_ids[:32] + diagnostic_ids[-32:]
    marker_ids = tokenizer.encode("\nDiagnostics:\n", add_special_tokens=False)
    remaining = max(0, MAX_QUERY_TOKENS - len(diagnostic_ids) - len(marker_ids))
    query_ids = task_ids[:remaining] + marker_ids + diagnostic_ids
    return tokenizer.decode(query_ids, skip_special_tokens=True)


def _document(candidate: dict[str, Any]) -> str:
    path = candidate.get("path", "")
    kind = candidate.get("kind", "")
    symbols = candidate.get("symbols", [])
    if not isinstance(symbols, list):
        symbols = []
    symbols_text = ", ".join(str(value) for value in symbols[:24])
    source = candidate.get("text", "")
    return f"Path: {path}\nKind: {kind}\nSymbols: {symbols_text}\nCode:\n{source}"


def score(request: dict[str, Any]) -> dict[str, Any]:
    if request.get("schema") != "contextfish.semantic-score-request.v1":
        raise ValueError("unsupported score request schema")
    task = request.get("task")
    diagnostics = request.get("diagnostics", "")
    candidates = request.get("candidates")
    if not isinstance(task, str) or not isinstance(diagnostics, str):
        raise ValueError("task and diagnostics must be strings")
    if not isinstance(candidates, list) or any(not isinstance(item, dict) for item in candidates):
        raise ValueError("candidates must be a list of objects")
    if not all(isinstance(item.get("id"), str) and isinstance(item.get("text"), str) for item in candidates):
        raise ValueError("every candidate needs string id and text fields")
    if not candidates:
        return {"schema": "contextfish.semantic-score-result.v1", "scores": [], "load_seconds": 0.0,
                "inference_seconds": 0.0}

    model_dir = Path(os.environ.get("CONTEXTFISH_SEMANTIC_MODEL_DIR", str(DEFAULT_MODEL_DIR))).resolve()
    if not (model_dir / "model.safetensors").is_file():
        raise FileNotFoundError(f"local semantic model is missing from {model_dir}; run fetch_model.py first")

    load_started = time.perf_counter()
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(int(os.environ.get("CONTEXTFISH_SEMANTIC_THREADS", "4")))
    tokenizer = AutoTokenizer.from_pretrained(
        str(model_dir), local_files_only=True, trust_remote_code=False,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        str(model_dir), local_files_only=True, trust_remote_code=False, use_safetensors=True,
    ).to("cpu").eval()
    load_seconds = time.perf_counter() - load_started
    query = _model_query(tokenizer, task, diagnostics)

    inference_started = time.perf_counter()
    raw_scores: list[float] = []
    for offset in range(0, len(candidates), BATCH_SIZE):
        batch = candidates[offset:offset + BATCH_SIZE]
        inputs = tokenizer(
            [query] * len(batch),
            [_document(item) for item in batch],
            padding=True,
            truncation="only_second",
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )
        with torch.inference_mode():
            logits = model(**inputs).logits[:, 0]
        raw_scores.extend(float(value) for value in logits.tolist())
    inference_seconds = time.perf_counter() - inference_started
    if len(raw_scores) != len(candidates):
        raise RuntimeError("model returned an incomplete score vector")
    return {
        "schema": "contextfish.semantic-score-result.v1",
        "scores": [
            {"id": item["id"], "logit": raw_scores[index]}
            for index, item in enumerate(candidates)
        ],
        "load_seconds": load_seconds,
        "inference_seconds": inference_seconds,
        "model_dir": str(model_dir),
        "input": {"max_length": MAX_LENGTH, "max_query_tokens": MAX_QUERY_TOKENS,
                  "batch_size": BATCH_SIZE, "query_preserved_before_document_truncation": True},
    }


def main() -> None:
    try:
        raw = sys.stdin.read()
        if not raw:
            raise ValueError("expected one JSON request on stdin")
        request = json.loads(raw)
        if not isinstance(request, dict):
            raise ValueError("score request must be a JSON object")
        response = score(request)
    except Exception as exc:
        response = {"schema": "contextfish.semantic-score-result.v1", "error": type(exc).__name__,
                    "message": str(exc)}
        sys.stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
        raise SystemExit(1)
    sys.stdout.write(json.dumps(response, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
