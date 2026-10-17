#!/usr/bin/env python3
"""Check benchmark inputs and local prerequisites without running agent/tests."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from contextfish.benchmark import (  # noqa: E402
    _prepare_source,
    _read_json,
    _validate_inputs,
)


def preflight(manifest_path: str | Path, config_path: str | Path) -> dict:
    manifest_file = Path(manifest_path).expanduser().resolve()
    config_file = Path(config_path).expanduser().resolve()
    manifest, _ = _read_json(manifest_file, "benchmark manifest")
    config, _ = _read_json(config_file, "runner config")
    tasks, arms, attempts, normalized = _validate_inputs(manifest, config, manifest_file.parent)

    git = shutil.which("git")
    docker = shutil.which("docker")
    docker_ready = False
    docker_error = "Docker executable not found"
    if docker:
        try:
            check = subprocess.run(
                [docker, "info", "--format", "{{.ServerVersion}}"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=10,
                check=False,
            )
            docker_ready = check.returncode == 0 and bool(check.stdout.strip())
            docker_error = "" if docker_ready else (check.stderr.strip() or "Docker daemon unavailable")
        except (OSError, subprocess.TimeoutExpired) as exc:
            docker_error = str(exc)

    if normalized["adapter"] == "external":
        command = normalized.get("command") or []
        runner_executable = shutil.which(command[0]) if command else None
        if command and (Path(command[0]).is_absolute() or "/" in command[0]) and Path(command[0]).is_file():
            runner_executable = str(Path(command[0]).resolve())
    else:
        binary = normalized.get("codex_binary", normalized.get("binary", "codex"))
        runner_executable = shutil.which(binary)
        if runner_executable is None and Path(binary).is_file():
            runner_executable = str(Path(binary).resolve())

    source_results = []
    with tempfile.TemporaryDirectory(prefix="contextfish-preflight-") as temp_dir:
        for index, task in enumerate(tasks):
            try:
                source = _prepare_source(
                    task["source_locator"],
                    Path(temp_dir),
                    f"{index}-{task['id']}",
                    task["base_commit"],
                )
                source_results.append(
                    {
                        "task_id": task["id"],
                        "base_commit_verified": source["source_commit"],
                        "test_command_present": task["test_command"] is not None,
                        "status": "ready",
                    }
                )
            except Exception as exc:  # report each frozen-task failure explicitly
                source_results.append(
                    {"task_id": task["id"], "base_commit_verified": None, "status": "failed", "error": str(exc)}
                )

    source_ready = bool(source_results) and all(item["status"] == "ready" for item in source_results)
    tests_ready = bool(source_results) and all(item.get("test_command_present", False) for item in source_results)
    image_digest = manifest.get("container_image_digest")
    fullpilot_ready = bool(docker_ready and source_ready and tests_ready and image_digest and runner_executable)
    reasons = []
    if not docker_ready:
        reasons.append(docker_error)
    if not source_ready:
        reasons.append("one or more frozen base commits could not be verified")
    if not tests_ready:
        reasons.append("one or more tasks lack an independent test_command")
    if not image_digest:
        reasons.append("manifest does not pin a container_image_digest")
    if not runner_executable:
        reasons.append("configured runner executable was not found")
    return {
        "status": "ready" if source_ready and runner_executable else "not_ready",
        "manifest": str(manifest_file),
        "runner_config": str(config_file),
        "task_count": len(tasks),
        "arms": arms,
        "attempts_per_task": attempts,
        "git_available": git is not None,
        "docker": {"available": docker_ready, "executable": docker, "error": docker_error or None},
        "runner_executable": runner_executable,
        "sources": source_results,
        "container_image_digest": image_digest,
        "ready_for_local_runner": bool(source_ready and runner_executable),
        "ready_for_containerized_fullpilot": fullpilot_ready,
        "fullpilot_blockers": reasons,
        "agent_or_tests_started": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--runner-config", required=True)
    args = parser.parse_args()
    try:
        report = preflight(args.manifest, args.runner_config)
    except Exception as exc:
        print(json.dumps({"status": "invalid_inputs", "error": str(exc)}, indent=2))
        return 2
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["ready_for_local_runner"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

