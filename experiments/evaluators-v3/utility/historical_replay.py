"""Replay the prototype against typed events extracted from the 64 old traces.

This is a wiring/provenance check only. Each attempt is scored with its own
post-attempt events to verify the API; results are not heldout utility metrics.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time

from trajectory_audit import RESULT_INDEXES, ROOT
from utility import EVIDENCE_SCHEMA, evaluate


def replay() -> dict:
    summaries = {}
    audit_path = Path(__file__).with_name("trajectory_audit.json")
    audit = json.loads(audit_path.read_text())
    for item in audit["attempts"]:
        summaries[(item["task_id"], item["arm"], item["attempt"])] = item

    rows = []
    for result_path in RESULT_INDEXES:
        result = json.loads(result_path.read_text())
        for row in result["records"]:
            artifact = (
                Path(row["comparison_group"])
                / "attempts"
                / row["task_id"]
                / f"attempt-{row['attempt']:03d}"
                / row["artifact_name"]
            )
            pack_path = artifact / "pack.json"
            if not pack_path.exists():
                continue
            summary = summaries[(row["task_id"], row["arm"], row["attempt"])]
            pack = json.loads(pack_path.read_text())
            request = json.loads((artifact / "request.json").read_text())
            selected = pack.get("selected", [])
            events = []
            events.extend(
                {"kind": "source_read", "candidate_id": candidate_id, "outcome": "completed"}
                for candidate_id in summary["read_candidate_ids"]
            )
            events.extend(
                {"kind": "source_edit_kept", "candidate_id": candidate_id, "outcome": "retained"}
                for candidate_id in summary["edited_candidate_ids"]
            )
            events.extend(
                {
                    "kind": "test_failure_reference",
                    "candidate_id": candidate_id,
                    "outcome": "failed",
                    "test_id": "agent-test-diagnostic",
                    "failure_class": "runtime",
                }
                for candidate_id in summary["test_failure_reference_candidate_ids"]
            )
            events.extend(
                {
                    "kind": "test_recovered",
                    "candidate_id": candidate_id,
                    "outcome": "failed_to_pass",
                    "test_id": "agent-test-recovery",
                    "failure_class": "assertion",
                }
                for candidate_id in summary["test_recovered_candidate_ids"]
            )
            repo_key = summary["repo_key"]
            task = request.get("task", "")
            context_ids = list(summary["context_ids"])
            evidence = {
                "schema": EVIDENCE_SCHEMA,
                "repo_key": repo_key,
                "task_key": summary["task_key"],
                "current_context_ids": context_ids,
                "trials": [{
                    "trial_id": f"{row['task_id']}:{row['arm']}:{row['attempt']}",
                    "repo_key": repo_key,
                    "task_key": summary["task_key"],
                    "context_ids": context_ids,
                    "events": events,
                }],
            }
            retrieved = {
                "candidates": selected,
                "relationships": [],
                "scorer": pack.get("scorer", {}),
            }
            started = time.perf_counter()
            result_pack = evaluate(None, task, "", retrieved, trajectory_evidence=evidence)
            evaluate_seconds = time.perf_counter() - started
            changed = [
                candidate["id"]
                for before, candidate in zip(selected, result_pack["candidates"])
                if candidate["value"] != before["value"]
            ]
            rows.append({
                "task_id": row["task_id"],
                "arm": row["arm"],
                "attempt": row["attempt"],
                "pack_candidate_count": len(selected),
                "read_signal_count": len(summary["read_candidate_ids"]),
                "edit_signal_count": len(summary["edited_candidate_ids"]),
                "test_diagnostic_count": len(summary["test_failure_reference_candidate_ids"]),
                "test_recovery_count": len(summary["test_recovered_candidate_ids"]),
                "value_changed_count": len(changed),
                "evaluate_seconds": evaluate_seconds,
                "scorer": result_pack["scorer"]["trajectory_utility"],
            })
    return {
        "schema": "contextfish.utility.historical-replay.v1",
        "purpose": "same-attempt wiring check only; post-attempt replay is not a utility outcome",
        "trajectory_audit_sha256": hashlib.sha256(audit_path.read_bytes()).hexdigest(),
        "result_indexes": [
            {
                "path": path.relative_to(ROOT).as_posix(),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            for path in RESULT_INDEXES
        ],
        "attempt_count": len(rows),
        "attempts": rows,
    }


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2, sort_keys=True))
