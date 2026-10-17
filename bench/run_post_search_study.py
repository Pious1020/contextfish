"""Frozen eight-task development feasibility study; sequential, fail closed."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from contextfish.benchmark import _init_snapshot, _protect_tests_from_patch
from contextfish.runner import collect_patch, run_tests
from opencode_probe import ROOT, records, run, write_json
from audit_post_search_study import audit_attempt


ROSTER = [
    ("bench/manifests/more-itertools-1304.json", "/tmp/contextfish-real-task-more-itertools"),
    ("bench/manifests/requests-1963.native.json", "/tmp/contextfish-requests-native-eval"),
    ("bench/manifests/requests-2148.native.json", "/tmp/contextfish-requests-native-eval"),
    ("bench/manifests/requests-2317.native.json", "/tmp/contextfish-requests-native-eval"),
    ("bench/manifests/pytest-11143.native.json", "/tmp/contextfish-pytest-11143-base-git"),
    ("bench/broad_eval/frozen-inputs/django__django-11001/4b5cb995f4877477/manifest.json", "/tmp/contextfish-broad-sources/django.git"),
    ("bench/broad_eval/frozen-inputs/django__django-11133/271cd47d219456a4/manifest.json", "/tmp/contextfish-broad-sources/django.git"),
    ("bench/broad_eval/frozen-inputs/django__django-11179/9ec9d6eb69eac2e4/manifest.json", "/tmp/contextfish-broad-sources/django.git"),
]


def freeze(destination):
    if Path(destination).exists():
        raise FileExistsError("Refusing to overwrite a frozen study plan")
    tasks = []
    for manifest, cache in ROSTER:
        raw = (ROOT / manifest).read_bytes()
        task = json.loads(raw)["tasks"][0]
        task["source_manifest"] = manifest
        task["source_manifest_sha256"] = sha256(raw).hexdigest()
        task["study_split"] = "reused-development-feasibility"
        task["local_cache"] = cache
        task["test_command"] = [v.replace("{bench_dir}", str(ROOT / "bench")) for v in task["test_command"]]
        exists = subprocess.run(["git", "-C", cache, "cat-file", "-e", task["base_commit"] + "^{commit}"], capture_output=True)
        if exists.returncode:
            raise RuntimeError(f"Frozen source missing: {task['id']}")
        if not Path(task["test_command"][0]).is_file() and shutil.which(task["test_command"][0]) is None:
            raise RuntimeError(f"Grader runtime missing: {task['id']}")
        tasks.append(task)
    write_json(destination, {"schema": "contextfish.post-search-feasibility.v1", "policy": "python-lexical-spans-v1", "selector_sha256": sha256((ROOT / "bench/opencode_probe_selector.py").read_bytes()).hexdigest(), "arms": ["control", "augment"], "wall_seconds": 240, "tasks": tasks})


def source(task):
    return {"cache_path": Path(task["local_cache"]), "source_commit": task["base_commit"]}


def core_integrity(summary):
    # Task timeouts are censored outcomes, not an excuse to drop the task.
    return all(summary.get(k) for k in ("export_prompt_exact", "export_session_exact", "wire_prompt_exact", "payload_changes_exact", "model_verified", "plugin_loaded", "usage_relations_valid"))


def provider_healthy(summary, evidence):
    errors = summary.get("http_errors", [])
    if not errors:
        return True
    # One recovered upstream read timeout is retained as censored cost. HTTP
    # errors, repeated transport failures, and unrecovered failures halt.
    if len(errors) != 1 or errors[0].get("type") != "transport_error" or errors[0].get("error") != "The read operation timed out":
        return False
    rows = records(Path(evidence) / "wire.jsonl")
    recovered = {r["requestID"] for r in rows if r["type"] == "response_end" and r["requestID"] > errors[0]["requestID"]}
    return bool(recovered)


def grade(task, patch, work, evidence):
    _init_snapshot(source(task), work)
    if patch and Path(patch).stat().st_size:
        applied = subprocess.run(["git", "apply", "--whitespace=nowarn", str(Path(patch).resolve())], cwd=work, capture_output=True, text=True)
        (evidence / "apply.stderr").write_text(applied.stderr)
        if applied.returncode:
            return {"status": "apply_failed", "exit_code": None}
    protected = _protect_tests_from_patch(work, task["test_command"], task.get("protected_test_paths", []))
    environment = dict(os.environ, PWD=str(work))
    environment.update(task.get("environment", {}))
    result = run_tests(task["test_command"], cwd=work, artifact_dir=evidence, timeout_seconds=task.get("test_timeout_seconds", 90), process_environment=environment)
    result["protected_paths"] = protected
    write_json(evidence / "grade.json", result)
    return result


def execute(plan, output, *, count=8):
    # Snapshot commits can otherwise start detached Git maintenance which races
    # disposable-directory cleanup. Apply only to this study process/children.
    git_config_count = int(os.environ.get("GIT_CONFIG_COUNT", "0"))
    for offset, (key, value) in enumerate((("gc.auto", "0"), ("maintenance.auto", "false"))):
        os.environ[f"GIT_CONFIG_KEY_{git_config_count + offset}"] = key
        os.environ[f"GIT_CONFIG_VALUE_{git_config_count + offset}"] = value
    os.environ["GIT_CONFIG_COUNT"] = str(git_config_count + 2)
    plan_bytes = Path(plan).read_bytes()
    config = json.loads(plan_bytes)
    if sha256((ROOT / "bench/opencode_probe_selector.py").read_bytes()).hexdigest() != config["selector_sha256"]:
        raise RuntimeError("Selector changed after plan freeze")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "execution.json", {"plan_sha256": sha256(plan_bytes).hexdigest(), "tasks_requested": count, "method": "paired full-task policies; not identical checkpoint forks"})
    for index, task in enumerate(config["tasks"][:count]):
        task_dir = output / task["id"]
        task_dir.mkdir(exist_ok=True)
        # Existing results are immutable. Resume skips only fully completed arms.
        with tempfile.TemporaryDirectory(prefix="contextfish-post-search-real-") as temporary:
            temporary = Path(temporary)
            baseline_dir = task_dir / "baseline"
            if not (baseline_dir / "grade.json").exists():
                baseline_dir.mkdir(exist_ok=True)
                baseline = grade(task, None, temporary / "baseline", baseline_dir)
                print(json.dumps({"task": task["id"], "baseline": baseline["status"]}), flush=True)
                if baseline["status"] != "failed":
                    raise RuntimeError("Unpatched regression must fail before model trials")
                shutil.rmtree(temporary / "baseline")
            order = ("control", "augment") if index % 2 == 0 else ("augment", "control")
            for arm in order:
                evidence = task_dir / arm
                if (evidence / "outcome.json").exists():
                    old = json.loads((evidence / "outcome.json").read_text())
                    old_summary = json.loads((evidence / "summary.json").read_text())
                    audit = audit_attempt(evidence)
                    write_json(evidence / "audit.json", audit)
                    if audit["status"] == "audit_failure":
                        raise RuntimeError("Cannot resume past independent audit failure")
                    if not old["integrity_pass"] and not (old["timed_out"] and core_integrity(old_summary) and provider_healthy(old_summary, evidence)):
                        raise RuntimeError("Cannot resume past a failed integrity audit")
                    if not old_summary["usage_complete"] and old.get("tokens"):
                        old["tokens_observed_partial"] = old.pop("tokens")
                        old["tokens"] = None
                        old["censoring_note"] = "Wall timeout; incomplete final-call usage. Observed partial usage is not a complete attempt cost. Retained under protocol amendment 1."
                        write_json(evidence / "outcome.json", old)
                    continue
                workspace = temporary / "agent"
                snapshot = _init_snapshot(source(task), workspace)
                runtime = task["test_command"][0]
                prompt = task["task"] + "\n\nExecution environment: work only in the current repository. Do not install packages, use network tools, fetch Git history, or commit changes. Use " + runtime + " for Python checks in this historical checkout. Preserve existing behavior beyond the requested fix."
                result = run(workspace, evidence, prompt, arm=arm, timeout=config["wall_seconds"], environment_overrides=task.get("environment"))
                # Experiment config is harness-owned and excluded from patches.
                (workspace / ".opencode/opencode.json").unlink(missing_ok=True)
                patch = evidence / "agent.patch"
                patch_result = collect_patch(workspace, snapshot["snapshot_commit"], patch)
                if patch_result["status"] != "captured":
                    raise RuntimeError("Could not preserve agent patch")
                grading_dir = evidence / "grading"
                grading_dir.mkdir()
                grading = grade(task, patch, temporary / "grader", grading_dir)
                wire = records(evidence / "wire.jsonl") if (evidence / "wire.jsonl").exists() else []
                events = records(evidence / "agent.jsonl")
                selection = next((r for r in wire if r["type"] == "selection"), None)
                outcome = {"task": task["id"], "arm": arm, "grade": grading["status"], "agent_exit": result["exit_code"], "timed_out": result["timed_out"], "integrity_pass": result["integrity_pass"], "core_integrity_pass": core_integrity(result), "requests": result["provider_requests"], "seconds": result["seconds"], "tokens": result.get("tokens"), "tokens_observed_partial": result.get("tokens_observed_partial"), "supported_search": selection is not None, "attached": bool(selection and selection["delivered"]), "attachment_tokens": selection["selection"]["tokens"] if selection and selection["delivered"] else 0, "selector_seconds": selection["selection"]["seconds"] if selection else None, "reads": sum(e.get("type") == "tool_use" and e.get("part", {}).get("tool") == "read" for e in events), "patch_bytes": patch_result["bytes"], "base_commit": task["base_commit"], "snapshot": snapshot}
                write_json(evidence / "outcome.json", outcome)
                audit = audit_attempt(evidence)
                write_json(evidence / "audit.json", audit)
                print(json.dumps(outcome), flush=True)
                shutil.rmtree(workspace)
                shutil.rmtree(temporary / "grader")
                if audit["status"] == "audit_failure" or not core_integrity(result) or not provider_healthy(result, evidence) or (result["exit_code"] != 0 and not result["timed_out"]):
                    raise RuntimeError("Queue halted: incomplete run, model error, or integrity failure; inspect retained evidence")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["freeze", "run"])
    parser.add_argument("plan", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/post-search-probe/study")
    parser.add_argument("--count", type=int, default=8)
    args = parser.parse_args()
    if args.command == "freeze":
        freeze(args.plan)
    else:
        execute(args.plan, args.output, count=args.count)
