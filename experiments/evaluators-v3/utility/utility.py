"""A conservative same-task trajectory signal overlay for context utilities.

This module is a research prototype. It does not estimate coding success or
causal token savings. It only uses positive, explicit read/edit/test events
from a prior attempt on the same repository, task, and context fingerprint.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import re
from typing import Any


VERSION = "contextfish.utility.trajectory-conditional.v1"
EVIDENCE_SCHEMA = "contextfish.trajectory_evidence.v1"
HISTORY_KEY = "contextfish_trajectory_evidence.v1"

# Ordinal evidence levels, not calibrated probabilities or reward estimates.
_SIGNAL_VALUES = {
    "source_read": 250,
    "test_failure_reference": 400,
    "source_edit_kept": 650,
    "test_recovered": 900,
}
_ALLOWED_MUTABLE_FIELDS = {"value", "covers", "reasons"}


def task_key(task: str) -> str:
    """Return a stable exact-task key without storing the prompt text."""
    if not isinstance(task, str):
        raise TypeError("task must be a string")
    normalized = re.sub(r"\s+", " ", task.replace("\r\n", "\n")).strip().casefold()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def context_key(candidate_ids: list[str] | tuple[str, ...]) -> str:
    """Hash a context set; order does not change the key."""
    if not isinstance(candidate_ids, (list, tuple)) or not all(
        isinstance(item, str) for item in candidate_ids
    ):
        raise TypeError("context IDs must be a list or tuple of strings")
    normalized = "\n".join(sorted(set(candidate_ids)))
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _current_context_ids(diagnostics: Any, evidence: dict, candidates: list[dict]) -> list[str]:
    if isinstance(evidence.get("current_context_ids"), list):
        return evidence["current_context_ids"]
    if isinstance(diagnostics, dict) and isinstance(diagnostics.get("current_context_ids"), list):
        return diagnostics["current_context_ids"]
    return [
        candidate["id"]
        for candidate in candidates
        if candidate.get("mandatory") is True or candidate.get("pinned") is True
    ]


def _valid_event(event: Any) -> bool:
    if not isinstance(event, dict) or event.get("kind") not in _SIGNAL_VALUES:
        return False
    kind = event["kind"]
    if kind == "source_read":
        return event.get("outcome") == "completed"
    if kind == "test_failure_reference":
        return (
            event.get("outcome") == "failed"
            and isinstance(event.get("test_id"), str)
            and event.get("failure_class") in {"assertion", "runtime"}
        )
    if kind == "source_edit_kept":
        return event.get("outcome") == "retained"
    if kind == "test_recovered":
        return (
            event.get("outcome") == "failed_to_pass"
            and isinstance(event.get("test_id"), str)
            and bool(event.get("test_id"))
            and event.get("failure_class") in {"assertion", "runtime"}
        )
    return False


def _line_match(candidate: dict, event: dict) -> bool:
    path = event.get("path")
    if not isinstance(path, str) or candidate.get("path") != path:
        return False
    start = event.get("start_line")
    end = event.get("end_line", start)
    cstart = candidate.get("start_line")
    cend = candidate.get("end_line", cstart)
    if not all(_is_int(value) for value in (start, end, cstart, cend)):
        return event.get("location_scope") == "whole_file"
    return max(start, cstart) <= min(end, cend)


def _event_matches(candidate: dict, event: dict) -> bool:
    candidate_id = candidate["id"]
    if event.get("candidate_id") == candidate_id:
        return True
    source_hash = event.get("source_sha256")
    if isinstance(source_hash, str) and source_hash and candidate.get("sha256") == source_hash:
        return True
    return _line_match(candidate, event)


def _valid_pool(retrieved: Any) -> tuple[list[dict], dict, list]:
    if not isinstance(retrieved, dict) or not isinstance(retrieved.get("candidates"), list):
        raise ValueError("retrieved must be an object with a candidates list")
    candidates = retrieved["candidates"]
    if not all(isinstance(candidate, dict) and isinstance(candidate.get("id"), str)
               for candidate in candidates):
        raise ValueError("candidate IDs must be strings")
    ids = [candidate["id"] for candidate in candidates]
    if len(ids) != len(set(ids)):
        raise ValueError("candidate IDs must be unique")
    for candidate in candidates:
        if "value" not in candidate:
            raise ValueError("each candidate must have an integer value")
        value = candidate["value"]
        if not _is_int(value) or not 0 <= value <= 1000:
            raise ValueError("candidate values must be integers from 0 to 1000")
        for key in ("covers", "reasons"):
            values = candidate.get(key, [])
            if not isinstance(values, list) or not all(isinstance(item, str) for item in values):
                raise ValueError(f"candidate {key} must be a list of strings")
        if len(candidate.get("covers", [])) > 64:
            raise ValueError("candidate coverage exceeds 64 concepts")
    relationships = retrieved.get("relationships", [])
    if not isinstance(relationships, list) or len(relationships) > 4096:
        raise ValueError("relationships must contain at most 4096 trusted source facts")
    scorer = retrieved.get("scorer", {})
    if not isinstance(scorer, dict):
        raise ValueError("scorer metadata must be an object")
    return candidates, scorer, relationships


def _evidence_from(diagnostics: Any, explicit: Any) -> dict | None:
    if explicit is not None:
        return explicit if isinstance(explicit, dict) else None
    if isinstance(diagnostics, dict):
        embedded = diagnostics.get(HISTORY_KEY)
        if isinstance(embedded, dict):
            return embedded
    return None


def evaluate(
    index: Any,
    task: str,
    diagnostics: Any,
    retrieved: dict,
    *,
    trajectory_evidence: dict | None = None,
) -> dict:
    """Return a scored copy of a fixed candidate pool.

    The four-argument API remains safe with the repository's current string
    diagnostics. Callers may pass structured evidence separately via the
    optional keyword, or embed it under ``contextfish_trajectory_evidence.v1``
    when diagnostics is already an object.

    Evidence is applied only when repository key, exact task key, and the set
    of IDs in the condition context all match. Missing or unread candidates are
    unlabeled and retain their existing value.
    """
    del index  # This prototype intentionally does not inspect or mutate an index.
    original_candidates, _, relationships = _valid_pool(retrieved)
    output = deepcopy(retrieved)
    candidates = output["candidates"]
    evidence = _evidence_from(diagnostics, trajectory_evidence)

    metadata = {
        "name": "trajectory-conditional-utility",
        "version": VERSION,
        "fixed_pool": True,
        "interpretation": "ordinal positive engagement proxy; not success probability or causal utility",
        "evidence_schema": EVIDENCE_SCHEMA,
        "matched_trials": 0,
        "matched_events": 0,
        "scored_candidates": 0,
        "abstention_reason": "no_valid_same_task_repo_context_evidence",
    }
    if evidence is not None:
        current_repo = evidence.get("repo_key")
        current_task = task_key(task) if isinstance(task, str) else None
        evidence_task = evidence.get("task_key")
        current_context = _current_context_ids(diagnostics, evidence, original_candidates)
        diagnostic_repo = diagnostics.get("repo_key") if isinstance(diagnostics, dict) else None
        diagnostic_context = (
            diagnostics.get("current_context_ids") if isinstance(diagnostics, dict) else None
        )
        valid_identity = (
            evidence.get("schema") == EVIDENCE_SCHEMA
            and isinstance(current_repo, str)
            and bool(current_repo)
            and (diagnostic_repo is None or diagnostic_repo == current_repo)
            and evidence_task == current_task
            and isinstance(current_context, list)
            and all(isinstance(item, str) for item in current_context)
            and (
                diagnostic_context is None
                or (
                    isinstance(diagnostic_context, list)
                    and all(isinstance(item, str) for item in diagnostic_context)
                    and set(diagnostic_context) == set(current_context)
                )
            )
        )
        if valid_identity and isinstance(evidence.get("trials"), list):
            context_fingerprint = context_key(current_context)
            matched_trials: set[str] = set()
            signals: dict[str, set[str]] = {candidate["id"]: set() for candidate in candidates}
            for trial in evidence["trials"]:
                if not isinstance(trial, dict):
                    continue
                trial_id = trial.get("trial_id")
                if not isinstance(trial_id, str) or not trial_id:
                    continue
                if trial.get("repo_key") != current_repo or trial.get("task_key") != current_task:
                    continue
                trial_context = trial.get("context_ids")
                if not isinstance(trial_context, list) or not all(
                    isinstance(item, str) for item in trial_context
                ):
                    continue
                if context_key(trial_context) != context_fingerprint:
                    continue
                events = trial.get("events")
                if not isinstance(events, list):
                    continue
                accepted = False
                for event in events:
                    if not _valid_event(event):
                        continue
                    for candidate in candidates:
                        if candidate.get("mandatory") is True or candidate.get("pinned") is True:
                            continue
                        if _event_matches(candidate, event):
                            signals[candidate["id"]].add(event["kind"])
                            accepted = True
                if accepted:
                    matched_trials.add(trial_id)
            metadata["matched_trials"] = len(matched_trials)
            metadata["matched_events"] = sum(len(kinds) for kinds in signals.values())
            for candidate in candidates:
                kinds = signals[candidate["id"]]
                if not kinds:
                    continue
                target = max(_SIGNAL_VALUES[kind] for kind in kinds)
                current = candidate.get("value", 0)
                candidate["value"] = max(current, target)
                candidate.setdefault("reasons", [])
                for kind in sorted(kinds, key=lambda name: _SIGNAL_VALUES[name]):
                    reason = f"trajectory:{kind}"
                    if reason not in candidate["reasons"]:
                        candidate["reasons"].append(reason)
                metadata["scored_candidates"] += 1
            if metadata["matched_trials"]:
                metadata["abstention_reason"] = None

    if len(output["relationships"]) != len(relationships):
        raise ValueError("relationships changed unexpectedly")
    output["scorer"] = {
        **output.get("scorer", {}),
        "trajectory_utility": metadata,
    }
    # Assert the prototype's narrow write contract before returning.
    for before, after in zip(original_candidates, candidates):
        for key, value in before.items():
            if key not in _ALLOWED_MUTABLE_FIELDS and (key not in after or after[key] != value):
                raise ValueError(f"protected candidate field changed: {key} ({before['id']})")
        value = after.get("value")
        if not _is_int(value) or not 0 <= value <= 1000:
            raise ValueError("candidate values must be integers from 0 to 1000")
        if len(after.get("covers", [])) > 64:
            raise ValueError("candidate coverage exceeds 64 concepts")
    if len(output.get("relationships", [])) > 4096:
        raise ValueError("relationships exceed 4096 trusted source facts")
    return output
