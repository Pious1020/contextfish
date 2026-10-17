"""Create a checksum manifest for this isolated prototype and its permitted inputs."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
RESULT_INDEXES = (
    ROOT / "runs/evaluator-loop/round1-combined-results.json",
    ROOT / "runs/evaluator-loop/round2-combined-results.json",
)
DEV_SPECS = (
    ROOT / "docs/evidence/evaluator-loop/fresh-specs/development.cases.json",
    ROOT / "docs/evidence/evaluator-loop/round2-specs/development.cases.json",
)
PROTOTYPE_FILES = (
    "utility.py",
    "test_utility.py",
    "trajectory_audit.py",
    "trajectory_audit.json",
    "historical_replay.py",
    "historical_replay.json",
    "dev_screen.py",
    "dev_screen.json",
    "research.md",
    "build_manifest.py",
)


def digest(path: Path) -> dict:
    data = path.read_bytes()
    return {
        "path": path.relative_to(ROOT).as_posix(),
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def build() -> dict:
    inputs = []
    attempts = []
    for source_index in RESULT_INDEXES:
        source_records = json.loads(source_index.read_text())
        inputs.append(digest(source_index))
        for row in source_records["records"]:
            artifact = (
                Path(row["comparison_group"])
                / "attempts"
                / row["task_id"]
                / f"attempt-{row['attempt']:03d}"
                / row["artifact_name"]
            )
            for name, role in (
                ("runner.stdout.log", "completed_agent_tool_trajectory"),
                ("request.json", "completed_attempt_request"),
                ("record.json", "completed_attempt_record"),
                ("pack.json", "completed_attempt_pack_if_present"),
            ):
                path = artifact / name
                if path.exists():
                    item = digest(path)
                    item.update({
                        "role": role,
                        "task_id": row["task_id"],
                        "arm": row["arm"],
                        "attempt": row["attempt"],
                    })
                    attempts.append(item)
    dev_inputs = [digest(path) for path in DEV_SPECS]
    prototype = [digest(HERE / name) for name in PROTOTYPE_FILES]
    return {
        "schema": "contextfish.utility.experiment-manifest.v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "experiments/evaluators-v3/utility",
        "prototype_files": prototype,
        "authorized_result_indexes": inputs,
        "authorized_development_specs": dev_inputs,
        "exact_referenced_completed_attempt_artifacts": attempts,
        "artifact_count": len(attempts),
        "notes": [
            "Hashes cover only the two authorized result indexes, their exact referenced attempt artifacts, and two generated development spec files.",
            "No confirmation or broad-heldout case file is used by this prototype or its screens.",
            "File-level edits map to a candidate only when the pack contains a single selected candidate from that file.",
        ],
    }


if __name__ == "__main__":
    print(json.dumps(build(), indent=2, sort_keys=True))
