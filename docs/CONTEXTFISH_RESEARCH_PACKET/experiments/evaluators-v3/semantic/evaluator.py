"""Local code cross-encoder reranker for a fixed Contextfish candidate pool.

This module is intentionally outside ``src/contextfish``. Its public API is
``evaluate(index, task, diagnostics, retrieved)`` and its neural scoring runs
through the isolated JSON CLI in this directory, so the project environment
does not need PyTorch or Transformers.
"""

from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence
from dataclasses import dataclass


EVALUATOR_VERSION = "contextfish.evaluators-v3.semantic-hybrid.0.1.0"
MODEL_ID = "NamanAgnih0tri/code-reranker-miniLM-staqc"
MODEL_REVISION = "9bcf5f1cceef4914e2fc564b2e4ee78410626702"
MODEL_LICENSE = "Apache-2.0 (as declared by the pinned model card)"
MODEL_WEIGHTS_SHA256 = "44fac56139daae40c68cd68721c226ab6260d31fcb6ccfc3c9cad89cb5fbbcff"
_MAX_COVERS = 64


@dataclass(frozen=True)
class _FusionConfig:
    evaluator_version: str
    model_id: str
    model_revision: str
    model_license: str
    weights_sha256: str
    task_claim: str
    default_model_dir: str
    neural_weight: float
    structure_weight: float
    bm25_weight: float


STAQC_DEFAULT = _FusionConfig(
    evaluator_version=EVALUATOR_VERSION,
    model_id=MODEL_ID,
    model_revision=MODEL_REVISION,
    model_license=MODEL_LICENSE,
    weights_sha256=MODEL_WEIGHTS_SHA256,
    task_claim="Python question-to-code cross-encoder reranker",
    default_model_dir="/tmp/contextfish-semantic-v3/model",
    neural_weight=0.45,
    structure_weight=0.30,
    bm25_weight=0.25,
)
STAQC_DEV_N05 = _FusionConfig(
    evaluator_version="contextfish.evaluators-v3.semantic-staqc-n05.0.1.0",
    model_id=MODEL_ID,
    model_revision=MODEL_REVISION,
    model_license=MODEL_LICENSE,
    weights_sha256=MODEL_WEIGHTS_SHA256,
    task_claim="Python question-to-code cross-encoder reranker",
    default_model_dir="/tmp/contextfish-semantic-v3/model",
    neural_weight=0.05,
    structure_weight=0.60,
    bm25_weight=0.35,
)
STAQC_DEV_N00 = _FusionConfig(
    evaluator_version="contextfish.evaluators-v3.structure-bm25-n00.0.1.0",
    model_id="none",
    model_revision="none",
    model_license="none",
    weights_sha256="none",
    task_claim="No pretrained model; non-neural structure/BM25F ablation",
    default_model_dir="",
    neural_weight=0.00,
    structure_weight=0.60,
    bm25_weight=0.40,
)
MSMARCO_DEV_N05 = _FusionConfig(
    evaluator_version="contextfish.evaluators-v3.semantic-msmarco-n05.0.1.0",
    model_id="cross-encoder/ms-marco-MiniLM-L6-v2",
    model_revision="233902d25c440f23af6f7d6e94d2946bac0bee0a",
    model_license="Apache-2.0 (as declared by the model card)",
    weights_sha256="821d1aa69520101d6e0737f78a042ae25b19e5cb9160701909d10434f4aeb0ae",
    task_claim="MS MARCO passage-ranking cross-encoder; not trained for code retrieval",
    default_model_dir="/tmp/contextfish-semantic-v3/model-msmarco",
    neural_weight=0.05,
    structure_weight=0.60,
    bm25_weight=0.35,
)


def evaluate(
    index: dict[str, Any],
    task: str,
    diagnostics: str,
    retrieved: dict[str, Any],
) -> dict[str, Any]:
    return _evaluate_with_config(index, task, diagnostics, retrieved, STAQC_DEFAULT)


def _evaluate_with_config(
    index: dict[str, Any],
    task: str,
    diagnostics: str,
    retrieved: dict[str, Any],
    config: _FusionConfig,
) -> dict[str, Any]:
    """Rerank optional members of ``retrieved`` without changing its pool.

    The raw model logits are converted to within-query midrank percentiles and
    fused with source-structure and BM25F values. Direct source-evidence
    anchors detected by the existing structure evaluator retain their score
    as a floor. This keeps an exact implementation-body hit from being
    demoted by a model trained on general Python question/code pairs.
    """

    if not isinstance(index, dict) or not isinstance(index.get("snippets"), list):
        raise ValueError("index must contain a snippets list")
    if not isinstance(task, str) or not isinstance(diagnostics, str):
        raise ValueError("task and diagnostics must be strings")
    if not isinstance(retrieved, dict) or not isinstance(retrieved.get("candidates"), list):
        raise ValueError("retrieved must contain a candidates list")
    if any(not isinstance(candidate, dict) for candidate in retrieved["candidates"]):
        raise ValueError("retrieved candidates must be objects")

    _ensure_contextfish_importable()
    from contextfish.evaluation import _validate
    from contextfish.evaluator_bm25 import evaluate as evaluate_bm25
    from contextfish.evaluator_structure import evaluate as evaluate_structure

    before = deepcopy(retrieved)
    result = deepcopy(retrieved)
    candidates = result["candidates"]
    optional = [candidate for candidate in candidates if candidate.get("mandatory") is not True]
    ids = [candidate.get("id") for candidate in optional]
    if any(not isinstance(ident, str) or not ident for ident in ids) or len(ids) != len(set(ids)):
        raise ValueError("retrieved optional candidates must have unique non-empty string IDs")

    structure = evaluate_structure(index, task, diagnostics, deepcopy(retrieved))
    bm25 = evaluate_bm25(index, task, diagnostics, deepcopy(retrieved))
    structure_by_id = {candidate["id"]: candidate for candidate in structure["candidates"]}
    bm25_by_id = {candidate["id"]: candidate for candidate in bm25["candidates"]}

    if config.neural_weight > 0:
        score_result = _cross_encoder_scores(task, diagnostics, optional, config.default_model_dir)
    else:
        score_result = {"scores": [{"id": item["id"], "logit": 0.0} for item in optional],
                        "load_seconds": 0.0, "inference_seconds": 0.0,
                        "subprocess_wall_seconds": 0.0}
    score_by_id = {item["id"]: float(item["logit"]) for item in score_result["scores"]}
    if set(score_by_id) != set(ids):
        raise ValueError("local cross-encoder score IDs do not match the fixed optional pool")
    percentiles = _midrank_percentiles(score_by_id)

    for candidate in candidates:
        if candidate.get("mandatory") is True:
            continue
        ident = candidate["id"]
        structure_candidate = structure_by_id[ident]
        bm25_candidate = bm25_by_id[ident]
        structure_value = _bounded_value(structure_candidate.get("value"))
        bm25_value = _bounded_value(bm25_candidate.get("value"))
        semantic_value = percentiles[ident]
        fused_value = round(
            config.neural_weight * semantic_value
            + config.structure_weight * structure_value
            + config.bm25_weight * bm25_value
        )
        if _has_direct_structure_anchor(structure_candidate.get("reasons", [])):
            fused_value = max(fused_value, structure_value)
        candidate["value"] = max(0, min(1000, fused_value))

        covers: list[str] = []
        for source in (candidate.get("covers", []), structure_candidate.get("covers", []),
                      bm25_candidate.get("covers", [])):
            if isinstance(source, list):
                covers.extend(item for item in source if isinstance(item, str))
        candidate["covers"] = _unique_strings(covers)[:_MAX_COVERS]

        reasons = candidate.get("reasons", [])
        if not isinstance(reasons, list):
            reasons = []
        else:
            reasons = [item for item in reasons if isinstance(item, str)]
        reasons.append(
            (f"{config.model_id} relative rank {semantic_value}/1000; fused with source structure and BM25F"
             if config.neural_weight > 0 else "Neural scoring disabled; fused source structure and BM25F")
        )
        candidate["reasons"] = _unique_strings(reasons)

    original_scorer = retrieved.get("scorer")
    baseline_version = original_scorer.get("version") if isinstance(original_scorer, dict) else None
    result["scorer"] = {
        "version": config.evaluator_version,
        "name": "local-code-cross-encoder-hybrid",
        "target": "declared source-evidence ranking utility",
        "scores_are_probabilities": False,
        "causal_claim": False,
        "stage": "stage-1-fixed-pool-source-evidence-screen",
        "model": config.model_id,
        "model_revision": config.model_revision,
        "model_license": config.model_license,
        "model_weights_sha256": config.weights_sha256,
        "model_task_claim": config.task_claim,
        "runtime": ("isolated local PyTorch CPU process; no provider calls; offline model load"
                    if config.neural_weight > 0 else "in-process structure/BM25F fusion; no model process"),
        "trust_remote_code": False if config.neural_weight > 0 else None,
        "baseline_scorer": baseline_version,
        "fusion": {
            "formula": f"{config.neural_weight:.2f} * semantic midrank + {config.structure_weight:.2f} * structure value + {config.bm25_weight:.2f} * BM25F value",
            "neural_weight": config.neural_weight,
            "structure_weight": config.structure_weight,
            "bm25_weight": config.bm25_weight,
            "direct_structure_anchor_floor": True,
            "rank_ties": "average midrank",
        },
        "candidate_document": "path, kind, symbols, then candidate text",
        "input_limit": {"max_length": 384, "max_query_tokens": 192,
                        "truncation": "query retained; document truncated on the right"},
        "uses_cost_feature": False,
        "fixed_pool": True,
        "latency_seconds": {
            "subprocess_wall": score_result["subprocess_wall_seconds"],
            "model_load": score_result["load_seconds"],
            "inference": score_result["inference_seconds"],
        },
    }
    return _validate(before, result)


def _cross_encoder_scores(
    task: str,
    diagnostics: str,
    candidates: Sequence[Mapping[str, Any]],
    default_model_dir: str,
) -> dict[str, Any]:
    if not candidates:
        return {"scores": [], "load_seconds": 0.0, "inference_seconds": 0.0,
                "subprocess_wall_seconds": 0.0}

    source_dir = Path(__file__).resolve().parent
    python = Path(os.environ.get(
        "CONTEXTFISH_SEMANTIC_PYTHON",
        "/tmp/contextfish-semantic-v3/.venv/bin/python",
    )).expanduser()
    if not python.is_absolute():
        python = Path.cwd() / python
    if not python.is_file():
        raise FileNotFoundError(
            f"isolated inference Python is missing: {python}; see {source_dir / 'README.md'}"
        )
    model_dir = Path(os.environ.get(
        "CONTEXTFISH_SEMANTIC_MODEL_DIR",
        default_model_dir,
    )).resolve()
    if not (model_dir / "model.safetensors").is_file():
        raise FileNotFoundError(
            f"local model weights are missing: {model_dir}; run fetch_model.py in the isolated environment"
        )

    request = {
        "schema": "contextfish.semantic-score-request.v1",
        "task": task,
        "diagnostics": diagnostics,
        "candidates": [
            {key: candidate.get(key) for key in ("id", "path", "kind", "symbols", "text")}
            for candidate in candidates
        ],
    }
    environment = dict(os.environ)
    environment.update({
        "CONTEXTFISH_SEMANTIC_MODEL_DIR": str(model_dir),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
    })
    started = time.perf_counter()
    completed = subprocess.run(
        [str(python), str(source_dir / "score_cli.py")],
        input=json.dumps(request, ensure_ascii=False),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=300,
        env=environment,
        check=False,
    )
    wall_seconds = time.perf_counter() - started
    try:
        response = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        detail = completed.stderr[-2000:] or completed.stdout[-2000:]
        raise RuntimeError(f"semantic scoring CLI returned invalid JSON: {detail}") from exc
    if completed.returncode != 0 or response.get("error"):
        detail = response.get("message") or completed.stderr[-2000:] or "unknown scoring error"
        raise RuntimeError(f"semantic scoring CLI failed ({response.get('error')}): {detail}")
    response["subprocess_wall_seconds"] = wall_seconds
    return response


def _midrank_percentiles(scores: Mapping[str, float]) -> dict[str, int]:
    if not scores:
        return {}
    ordered = sorted(scores, key=lambda ident: (scores[ident], ident))
    if len(ordered) == 1:
        return {ordered[0]: 500}
    result: dict[str, int] = {}
    start = 0
    while start < len(ordered):
        end = start + 1
        while end < len(ordered) and scores[ordered[end]] == scores[ordered[start]]:
            end += 1
        average_rank = (start + end - 1) / 2
        value = round(1000 * average_rank / (len(ordered) - 1))
        for ident in ordered[start:end]:
            result[ident] = value
        start = end
    return result


def _has_direct_structure_anchor(reasons: Any) -> bool:
    if not isinstance(reasons, list):
        return False
    anchors = (
        "source-aware exact identifier matches",
        "contains exact identifier(s)",
        "contains task expression in executable source",
        "contains task literal in executable source",
        "task evidence occurs in an implementation body span",
        "task evidence occurs in a complete implementation body",
        "task evidence occurs in implementation body",
    )
    return any(isinstance(reason, str) and reason.casefold().startswith(anchors) for reason in reasons)


def _bounded_value(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        return 0
    return max(0, min(1000, value))


def _unique_strings(values: Sequence[str]) -> list[str]:
    result = []
    seen = set()
    for value in values:
        if value not in seen:
            seen.add(value)
            result.append(value)
    return result


def _ensure_contextfish_importable() -> None:
    source = Path(__file__).resolve().parents[3] / "src"
    if source.is_dir() and str(source) not in sys.path:
        sys.path.insert(0, str(source))

