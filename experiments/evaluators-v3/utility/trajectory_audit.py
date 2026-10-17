"""Summarize actual behavior signals from the explicitly authorized 64 runs.

Reads only the two evaluator-loop result indexes and the exact completed
attempt logs, packs, and records named by those indexes. It never reads grader
checkouts or patch artifacts, and writes only candidate-ID event summaries.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from utility import task_key


ROOT = Path(__file__).resolve().parents[3]
RESULT_INDEXES = (
    ROOT / "runs/evaluator-loop/round1-combined-results.json",
    ROOT / "runs/evaluator-loop/round2-combined-results.json",
)


def _read_span(command: str, candidate: dict) -> bool:
    """Detect a direct sed-style source view overlapping a packed candidate."""
    path = candidate.get("path")
    if not isinstance(path, str) or path not in command:
        return False
    for match in re.finditer(r"\bsed\s+-n\s+['\"]?(\d+)(?:,(\d+))?[pP]?['\"]?", command):
        start = int(match.group(1))
        end = int(match.group(2) or start)
        if max(start, candidate.get("start_line", -1)) <= min(
            end, candidate.get("end_line", -1)
        ):
            return True
    # `cat` and explicit whole-file displays are clear positive reads. Search
    # commands alone are not reads of the complete candidate body.
    if re.search(rf"\bcat\s+[^;&|]*\b{re.escape(path)}\b", command):
        return True
    return False


def _is_pytest_invocation(command: str) -> bool:
    return bool(
        re.search(r"\bpython(?:\d(?:\.\d+)*)?\s+-m\s+pytest\b", command)
        or re.search(r"\bpytest\.main\s*\(", command)
        or re.search(r"(?<![\w.])pytest\s+-q\b", command)
    )


def _test_status(command: dict) -> tuple[str, str] | None:
    text = command.get("command", "")
    if not _is_pytest_invocation(text):
        return None
    output = command.get("aggregated_output", "")
    code = command.get("exit_code")
    case_ids = sorted(set(re.findall(r"[\w./-]+::[\w.:-]+", text)))
    test_id = " ".join(case_ids) if case_ids else "pytest invocation"
    lowered = output.lower()
    if any(marker in lowered for marker in ("error collecting", "found no collectors", "importerror")):
        return test_id, "environment_or_collection_error"
    if code == 0 and re.search(r"\b\d+\s+passed\b", lowered):
        return test_id, "passed"
    if code not in (None, 0) and any(marker in lowered for marker in ("assertionerror", "failed", "error")):
        return test_id, "test_failure"
    return test_id, "unclassified"


def _line_refs(output: str, candidates: list[dict]) -> set[str]:
    hits: set[str] = set()
    for candidate in candidates:
        path = candidate.get("path")
        if not isinstance(path, str):
            continue
        # Search results and tracebacks often report path:line. Match only
        # source locations whose line overlaps the candidate's reported span.
        for match in re.finditer(rf"(?:^|\s|/){re.escape(path)}:(\d+)(?::|\b)", output):
            line = int(match.group(1))
            if candidate.get("start_line", 1) <= line <= candidate.get("end_line", 0):
                hits.add(candidate["id"])
    return hits


def _edit_ids(candidates: list[dict], changed_paths: set[str]) -> set[str]:
    """Map a file-level edit only if exactly one selected span owns that file."""
    by_path: dict[str, list[str]] = {}
    for candidate in candidates:
        path = candidate.get("path")
        if isinstance(path, str):
            by_path.setdefault(path, []).append(candidate["id"])
    return {
        ids[0]
        for path, ids in by_path.items()
        if path in changed_paths and len(ids) == 1
    }


def audit() -> dict[str, Any]:
    summaries = []
    for result_path in RESULT_INDEXES:
        index = json.loads(result_path.read_text())
        if index.get("complete") is not True:
            raise ValueError(f"incomplete source index: {result_path}")
        for row in index["records"]:
            artifact = (
                Path(row["comparison_group"])
                / "attempts"
                / row["task_id"]
                / f"attempt-{row['attempt']:03d}"
                / row["artifact_name"]
            )
            runner_log = artifact / "runner.stdout.log"
            pack_path = artifact / "pack.json"
            request_path = artifact / "request.json"
            record_path = artifact / "record.json"
            if not all(path.exists() for path in (runner_log, request_path, record_path)):
                raise FileNotFoundError(f"indexed completed attempt artifact is missing: {artifact}")
            request = json.loads(request_path.read_text())
            record = json.loads(record_path.read_text())
            candidates = []
            if pack_path.exists():
                pack = json.loads(pack_path.read_text())
                candidates = pack.get("selected", [])
            commands = []
            changed_paths: set[str] = set()
            changed_path_events: list[tuple[int, str]] = []
            read_ids: set[str] = set()
            failure_reference_ids: set[str] = set()
            for log_sequence, raw_line in enumerate(runner_log.open()):
                event = json.loads(raw_line)
                item = event.get("item", {})
                if event.get("type") != "item.completed" or not isinstance(item, dict):
                    continue
                if item.get("type") == "command_execution":
                    command_record = {**item, "_sequence": log_sequence}
                    commands.append(command_record)
                    command = item.get("command", "")
                    if item.get("exit_code") == 0:
                        for candidate in candidates:
                            if _read_span(command, candidate):
                                read_ids.add(candidate["id"])
                    status = _test_status(item)
                    if status and status[1] == "test_failure":
                        failure_reference_ids.update(
                            _line_refs(item.get("aggregated_output", ""), candidates)
                        )
                elif item.get("type") == "file_change":
                    for changed in item.get("changes", []):
                        path = changed.get("path")
                        if isinstance(path, str):
                            marker = "/workspace/"
                            relative_path = path.split(marker, 1)[-1] if marker in path else path
                            changed_paths.add(relative_path)
                            changed_path_events.append((log_sequence, relative_path))
            test_events = [
                {"sequence": item["_sequence"], "test_id": status[0], "status": status[1]}
                for item in commands
                if (status := _test_status(item))
            ]
            edits = _edit_ids(candidates, changed_paths)
            # Test recovery is only tagged when an identical test command first
            # reports a code failure and later passes after a logged file edit
            # to a uniquely mapped candidate. Collection and environment
            # failures stay unlabelled.
            recovered_test_ids: set[str] = set()
            candidate_paths = {candidate["id"]: candidate.get("path") for candidate in candidates}
            for failed in test_events:
                if failed["status"] != "test_failure":
                    continue
                for passed in test_events:
                    if passed["status"] != "passed" or passed["test_id"] != failed["test_id"]:
                        continue
                    if passed["sequence"] <= failed["sequence"]:
                        continue
                    for candidate_id in edits:
                        source_path = candidate_paths.get(candidate_id)
                        if any(
                            source_path == changed_path
                            and failed["sequence"] < changed_sequence < passed["sequence"]
                            for changed_sequence, changed_path in changed_path_events
                        ):
                            recovered_test_ids.add(candidate_id)
            summaries.append({
                "source_index": result_path.relative_to(ROOT).as_posix(),
                "source_index_sha256": hashlib.sha256(result_path.read_bytes()).hexdigest(),
                "task_id": row["task_id"],
                "arm": row["arm"],
                "attempt": row["attempt"],
                "repo_key": Path(row["comparison_group"]).name,
                "task_key": task_key(request.get("task", "")),
                "context_ids": sorted(candidate.get("id") for candidate in candidates),
                "selected_candidate_count": len(candidates),
                "read_candidate_ids": sorted(read_ids),
                "edited_candidate_ids": sorted(edits),
                "test_failure_reference_candidate_ids": sorted(failure_reference_ids),
                "test_events": test_events,
                "test_recovered_candidate_ids": sorted(recovered_test_ids),
                "agent_solved": record.get("solved"),
                "agent_usage_present": bool(record.get("usage")),
                "explicit_file_edit_paths": sorted(changed_paths),
            })
    return {
        "schema": "contextfish.utility.trajectory-audit.v1",
        "source_indexes": [
            {
                "path": path.relative_to(ROOT).as_posix(),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            for path in RESULT_INDEXES
        ],
        "attempt_count": len(summaries),
        "attempts": summaries,
    }


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, sort_keys=True))
