"""Small frozen pairwise source-evidence ranker.

This evaluator only reranks the candidates already returned by retrieval.  Its
features are derived from the task, diagnostics, indexed source, and the
retrieval score.  Training labels are development annotations for declared
source evidence; output scores are ranking utilities, not probabilities of
agent success or causal usefulness.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
import math
from pathlib import Path
import re
from typing import Any

from .retrieval import (
    _concept_terms,
    _explicit_query_identifiers,
    _extract_path_anchors,
    _is_partial,
    _matching_exact_symbols,
    _norm_rel,
    _snippet_lexical_data,
    _trusted_relationship,
)


EVALUATOR_VERSION = "contextfish.evaluator.calibrated.v1"
FEATURE_NAMES = (
    "retrieval_value",
    "task_code_overlap",
    "diagnostic_code_overlap",
    "task_path_overlap",
    "diagnostic_path_overlap",
    "task_comment_overlap",
    "diagnostic_comment_overlap",
    "task_other_text_overlap",
    "diagnostic_other_text_overlap",
    "exact_query_identifier",
    "task_path_anchor",
    "task_line_anchor",
    "diagnostic_path_anchor",
    "diagnostic_line_anchor",
    "kind_file",
    "kind_include",
    "test_path",
    "test_requested",
    "test_request_and_path",
    "graph_test_reference",
    "graph_import",
    "partial_source",
    "fallback_source",
)

# Filled from the development-only pairwise fit documented in
# docs/EVALUATOR_CALIBRATED.md.  Keep these coefficients in the installed
# module so inference does not depend on a bench artifact or model download.
_WEIGHTS = (
    -0.18238603, 1.30705346, 0.0, -0.33953058, 0.0, 0.79594794,
    0.0, -2.40984122, 0.0, 0.27861526, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.28675334, 0.0, 0.28675334, 2.24811723, 1.52302483,
    1.31663154, 0.0,
)
_PAIRWISE_TEMPERATURE = 1.0
_TRAINING_CASES = 12
_TRAINING_GROUPS = 6
_TRAINING_DATA_SHA256 = "c2dcb2ea1d354694267c034b0ad3461dd4dbb839881b814bccc882cf5bd0de63"
_VALIDATION = (
    "leave-one-archetype-out positive-only weighted evidence recall@K: "
    "0.595 learned vs 0.369 retrieval baseline; generated development cases only"
)


def evaluate(
    index: dict[str, Any],
    task: str,
    diagnostics: str,
    retrieved: dict[str, Any],
) -> dict[str, Any]:
    """Return a deep-copied retrieval result with calibrated candidate values.

    Candidate IDs, source fields, exact rendered costs, mandatory flags,
    conflicts, covers, and relationship records are retained byte-for-byte at
    the Python value level.  Only optional candidate ``value`` fields and
    ``reasons`` are changed.  No candidate is added, removed, or reordered.
    """

    if not isinstance(index, dict) or not isinstance(index.get("snippets"), list):
        raise ValueError("index must contain a snippets list")
    if not isinstance(task, str) or not isinstance(diagnostics, str):
        raise ValueError("task and diagnostics must be strings")
    if not isinstance(retrieved, dict) or not isinstance(retrieved.get("candidates"), list):
        raise ValueError("retrieved must contain a candidates list")

    result = deepcopy(retrieved)
    candidates = result["candidates"]
    seen: set[str] = set()
    by_path: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for snippet in index["snippets"]:
        if isinstance(snippet, dict):
            path = _norm_rel(snippet.get("path", ""))
            if path:
                by_path[path].append(snippet)
    anchors = _extract_path_anchors(index, task, diagnostics, by_path)
    task_terms = _concept_terms(task)
    diagnostic_terms = _concept_terms(diagnostics)
    query_names = _explicit_query_identifiers(task + "\n" + diagnostics)
    graph_features = _graph_features(result.get("relationships", []))
    test_requested = float(_mentions_test_context(task, diagnostics))

    for candidate in candidates:
        if not isinstance(candidate, dict):
            raise ValueError("retrieved candidates must be objects")
        ident = candidate.get("id")
        if not isinstance(ident, str) or not ident:
            raise ValueError("each candidate must have a non-empty string id")
        if ident in seen:
            raise ValueError(f"duplicate candidate id: {ident}")
        seen.add(ident)
        if not _valid_baseline_value(candidate.get("value")):
            raise ValueError(f"candidate {ident!r} has a value outside integer range 0..1000")

        features = _candidate_features(
            candidate,
            task_terms=task_terms,
            diagnostic_terms=diagnostic_terms,
            query_names=query_names,
            anchors=anchors,
            graph=graph_features.get(ident, {}),
            test_requested=test_requested,
        )
        # Pins are required context regardless of the learned score.  Keeping
        # their existing value avoids making the objective appear to rank a
        # mandatory inclusion.
        if candidate.get("mandatory") is True:
            new_value = candidate["value"]
        else:
            raw_score = sum(weight * features[name] for name, weight in zip(FEATURE_NAMES, _WEIGHTS))
            new_value = _utility(raw_score)
        candidate["value"] = new_value
        reasons = candidate.get("reasons")
        if not isinstance(reasons, list):
            reasons = []
        else:
            reasons = [item for item in reasons if isinstance(item, str)]
        reason = f"calibrated pairwise source-evidence score ({EVALUATOR_VERSION})"
        if reason not in reasons:
            reasons.append(reason)
        candidate["reasons"] = reasons

    metadata = result.get("scorer")
    if not isinstance(metadata, dict):
        metadata = {}
    baseline_version = metadata.get("version")
    if isinstance(baseline_version, str) and baseline_version != EVALUATOR_VERSION:
        metadata.setdefault("retrieval_version", baseline_version)
    metadata["version"] = EVALUATOR_VERSION
    metadata["evaluator"] = {
        "name": "calibrated-pairwise-linear",
        "version": EVALUATOR_VERSION,
        "target": "declared source-evidence ranking utility",
        "scores_are_probabilities": False,
        "causal_claim": False,
        "stage": "stage-1-source-evidence-screen",
        "training_method": "L2-regularized pairwise logistic linear model",
        "training_cases": _TRAINING_CASES,
        "validation_groups": _TRAINING_GROUPS,
        "training_data_sha256": _TRAINING_DATA_SHA256,
        "validation": _VALIDATION,
        "feature_names": list(FEATURE_NAMES),
        "uses_cost_feature": False,
    }
    result["scorer"] = metadata
    return result


def _candidate_features(
    candidate: dict[str, Any],
    *,
    task_terms: set[str],
    diagnostic_terms: set[str],
    query_names: set[str],
    anchors: dict[str, list[dict[str, Any]]],
    graph: dict[str, float],
    test_requested: float,
) -> dict[str, float]:
    channels, source_identifiers = _snippet_lexical_data(candidate)
    path = _norm_rel(candidate.get("path", ""))
    path_terms = channels["path"]
    kind = str(candidate.get("kind", ""))

    start = candidate.get("start_line", 1)
    end = candidate.get("end_line", start)
    start = start if isinstance(start, int) and not isinstance(start, bool) else 1
    end = end if isinstance(end, int) and not isinstance(end, bool) else start
    refs = anchors.get(path, [])
    task_path_anchor = any(ref.get("source") == "task" and ref.get("line") is None for ref in refs)
    diagnostic_path_anchor = any(
        ref.get("source") == "diagnostic" and ref.get("line") is None for ref in refs
    )
    task_line_anchor = any(
        ref.get("source") == "task"
        and isinstance(ref.get("line"), int)
        and start <= ref["line"] + 3
        and end >= ref["line"] - 3
        for ref in refs
    )
    diagnostic_line_anchor = any(
        ref.get("source") == "diagnostic"
        and isinstance(ref.get("line"), int)
        and start <= ref["line"] + 3
        and end >= ref["line"] - 3
        for ref in refs
    )
    exact = _matching_exact_symbols(query_names, source_identifiers)
    test_path = _is_test_path(path)
    task_other = channels["other"]
    task_comments = channels["comment"]
    task_code = channels["code"]

    return {
        "retrieval_value": float(candidate.get("value", 0)) / 1000.0,
        "task_code_overlap": _overlap(task_terms, task_code),
        "diagnostic_code_overlap": _overlap(diagnostic_terms, task_code),
        "task_path_overlap": _overlap(task_terms, path_terms),
        "diagnostic_path_overlap": _overlap(diagnostic_terms, path_terms),
        "task_comment_overlap": _overlap(task_terms, task_comments),
        "diagnostic_comment_overlap": _overlap(diagnostic_terms, task_comments),
        "task_other_text_overlap": _overlap(task_terms, task_other),
        "diagnostic_other_text_overlap": _overlap(diagnostic_terms, task_other),
        "exact_query_identifier": min(1.0, len(exact) / 2.0),
        "task_path_anchor": float(task_path_anchor),
        "task_line_anchor": float(task_line_anchor),
        "diagnostic_path_anchor": float(diagnostic_path_anchor),
        "diagnostic_line_anchor": float(diagnostic_line_anchor),
        "kind_file": float(kind == "file"),
        "kind_include": float(kind == "include"),
        "test_path": float(test_path),
        "test_requested": test_requested,
        "test_request_and_path": test_requested * float(test_path),
        "graph_test_reference": min(1.0, graph.get("test_reference", 0.0)),
        "graph_import": min(1.0, graph.get("imports", 0.0)),
        "partial_source": float(_is_partial(candidate)),
        "fallback_source": float(bool(candidate.get("fallback") or kind == "fallback")),
    }


def _overlap(query: set[str], source: set[str]) -> float:
    return len(query & source) / max(1, len(query))


def _is_test_path(path: str) -> bool:
    parts = [part.casefold() for part in Path(path).parts]
    name = parts[-1] if parts else ""
    return bool(
        any(part in {"test", "tests", "spec", "specs"} for part in parts)
        or name.startswith(("test_", "tests_", "spec_"))
        or "_test." in name
        or ".test." in name
        or name.endswith("_spec.py")
    )


def _mentions_test_context(task: str, diagnostics: str) -> bool:
    words = {word.casefold() for word in _concept_terms(task + "\n" + diagnostics)}
    raw = (task + "\n" + diagnostics).casefold()
    # _concept_terms deliberately filters generic words like "test"; preserve
    # those request words here without matching them inside unrelated words.
    return bool(words & {"regression", "specification", "unit"}) or bool(
        re.search(r"\b(?:test|tests|specification|regression)\b", raw)
    )


def _graph_features(relationships: Any) -> dict[str, dict[str, float]]:
    output: dict[str, Counter[str]] = defaultdict(Counter)
    if not isinstance(relationships, list):
        return {}
    for edge in relationships:
        if not isinstance(edge, dict) or not _trusted_relationship(edge):
            continue
        kind = str(edge.get("kind", ""))
        for endpoint in (edge.get("a"), edge.get("b")):
            if isinstance(endpoint, str):
                output[endpoint][kind] += 1
    return {ident: dict(counts) for ident, counts in output.items()}


def _utility(raw_score: float) -> int:
    # This monotone mapping puts pairwise margins on the selector's integer
    # scale.  It is deliberately described as a utility, not a probability.
    margin = max(-8.0, min(8.0, raw_score / _PAIRWISE_TEMPERATURE))
    return max(0, min(1000, int(round(1000.0 / (1.0 + math.exp(-margin))))))


def _valid_baseline_value(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= 1000
