"""Bounded, persistent Slurm campaign: CPU diagnostics + isolated real agents.

Eight reused tasks, three frozen policies, four replications (96 attempts).
Full-task policy comparisons, NOT identical checkpoint forks or fresh evidence.
No automatic model deployment, prompt mutation, provider fallback or retries.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from opencode_probe import run, write_json, records
from opencode_probe_structural import select as structural_select
from audit_post_search_study import audit_attempt
from run_post_search_study import core_integrity, provider_healthy
from contextfish.benchmark import _init_snapshot, _protect_tests_from_patch
from contextfish.runner import collect_patch, run_tests


def unpack(archive, destination):
    destination.mkdir(parents=True, exist_ok=False)
    with tarfile.open(archive) as bundle:
        bundle.extractall(destination, filter="data")


def init_tree(path):
    environment = dict(os.environ, GIT_AUTHOR_NAME="Contextfish Snapshot", GIT_COMMITTER_NAME="Contextfish Snapshot", GIT_AUTHOR_EMAIL="snapshot@example.invalid", GIT_COMMITTER_EMAIL="snapshot@example.invalid")
    for args in (["init", "--quiet"], ["add", "--all", "--force"], ["-c", "core.hooksPath=/dev/null", "-c", "commit.gpgSign=false", "commit", "--quiet", "-m", "Source snapshot only"]):
        subprocess.run(["git", *args], cwd=path, env=environment, capture_output=True, check=True)


def source(task):
    return {"cache_path": Path(task["base_path"]), "source_commit": "HEAD"}


def infrastructure_error(text):
    # Collection failure is the intended regression in pytest #11143. Only
    # missing dependencies or unsupported source syntax are infrastructure.
    return any(term in text for term in ("ModuleNotFoundError:", "ImportError:", "SyntaxError:"))


def grade(task, patch, workspace, evidence, python, graders, baseline=False):
    evidence.mkdir(parents=True, exist_ok=False)
    _init_snapshot(source(task), workspace)
    if patch and patch.stat().st_size:
        applied = subprocess.run(["git", "apply", "--whitespace=nowarn", str(patch)], cwd=workspace, capture_output=True, text=True)
        (evidence / "apply.stderr").write_text(applied.stderr)
        if applied.returncode:
            return {"status": "apply_failed", "exit_code": None}
    python = Path(task.get("runtime", python))
    command = [str(python), str(graders / task["grader"]), *task["grader_args"]]
    django = task["id"].startswith("django")
    if baseline and django:
        command.extend(["--phase", "baseline"])
    protected = _protect_tests_from_patch(workspace, command, task["protected_test_paths"])
    environment = dict(os.environ, PWD=str(workspace), PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", PYTHONNOUSERSITE="1")
    result = run_tests(command, cwd=workspace, artifact_dir=evidence, timeout_seconds=task["test_timeout_seconds"], process_environment=environment)
    result["protected_paths"] = protected
    stdout = (evidence / "test.stdout.log").read_text()
    stderr = (evidence / "test.stderr.log").read_text()
    result["infrastructure_error"] = infrastructure_error(stdout + stderr)
    if baseline:
        result["baseline_valid"] = (result["status"] == "passed" if django else result["status"] == "failed") and not result["infrastructure_error"]
    write_json(evidence / "grade.json", result)
    return result


def attempt(item, root, output, python, graders):
    task, policy, replicate = item
    python = Path(task.get("runtime", python))
    identifier = f"{task['id']}--{policy}--r{replicate}"
    worker = root / "workers" / identifier
    worker.mkdir(parents=True, exist_ok=False)
    workspace = worker / "agent"
    started = time.monotonic()
    evidence = output / "attempts" / identifier
    state = worker / "state"
    environment = {f"XDG_{name}_HOME": str(state / name.lower()) for name in ("CONFIG", "CACHE", "DATA", "STATE")}
    (worker / "tmp").mkdir()
    environment.update(TMPDIR=str(worker / "tmp"), PATH=str(python.parent) + os.pathsep + os.environ["PATH"], PYTHONNOUSERSITE="1", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
    snapshot = _init_snapshot(source(task), workspace)
    prompt = task["task"] + "\n\nExecution environment: work only in the current repository. Do not install packages, use network tools, fetch Git history, or commit changes. Use " + str(python) + " for Python checks. Preserve existing behavior beyond the requested fix."
    try:
        result = run(workspace, evidence, prompt, arm="control" if policy == "control" else "augment", timeout=300,
                     environment_overrides=environment, selector=structural_select if policy == "structural" else None)
        (workspace / ".opencode/opencode.json").unlink(missing_ok=True)
        patch = evidence / "agent.patch"
        captured = collect_patch(workspace, snapshot["snapshot_commit"], patch)
        if captured["status"] != "captured":
            raise RuntimeError("Could not preserve patch")
        grading = grade(task, patch, worker / "grader", evidence / "grading", python, graders)
        audit = audit_attempt(evidence) if (evidence / "session-export.json").exists() and (result.get("tokens") or result.get("tokens_observed_partial")) else {"status": "audit_failure", "reason": "No exported session or usage"}
        write_json(evidence / "audit.json", audit)
        healthy = core_integrity(result) and provider_healthy(result, evidence) and audit["status"] != "audit_failure" and (result["exit_code"] == 0 or result["timed_out"]) and not grading["infrastructure_error"]
        outcome = {"task": task["id"], "policy": policy, "replicate": replicate, "split": task["split"],
                   "grade": grading["status"], "agent_exit": result["exit_code"], "timed_out": result["timed_out"],
                   "audit": audit["status"], "queue_healthy": healthy, "requests": result["provider_requests"],
                   "seconds": result["seconds"], "total_seconds": time.monotonic()-started, "tokens": result.get("tokens"),
                   "tokens_observed_partial": result.get("tokens_observed_partial"), "usage_complete": result["usage_complete"],
                   "attached": any(s["delivered"] for s in result["selection"]), "base_commit": task["base_commit"],
                   "selector": "structural" if policy == "structural" else "lexical", "http_errors": result["http_errors"]}
        write_json(evidence / "outcome.json", outcome)
        print(json.dumps(outcome), flush=True)
        return outcome
    finally:
        # Evidence is outside disposable worker trees and survives every failure.
        shutil.rmtree(worker)


def roster(tasks):
    pending = []
    policies = ["control", "lexical", "structural"]
    for replicate in range(1, 5):
        for index, task in enumerate(tasks):
            offset = (index + replicate - 1) % 3
            pending.extend((task, policy, replicate) for policy in policies[offset:] + policies[:offset])
    return pending


def campaign_summary(outcomes):
    policies = {}
    for policy in ("control", "lexical", "structural"):
        rows = [r for r in outcomes if r["policy"] == policy]
        complete = [r for r in rows if r["tokens"]]
        policies[policy] = {"attempts": len(rows), "graded_pass": sum(r["grade"] == "passed" for r in rows),
                            "timeouts": sum(r["timed_out"] for r in rows), "requests": sum(r["requests"] for r in rows),
                            "seconds": sum(r["seconds"] for r in rows), "usage_complete": len(complete),
                            "complete_case_tokens": sum(r["tokens"]["total_tokens"] for r in complete)}
    return {"policies": policies, "limitation": "Descriptive development-only aggregates; repetitions are not independent tasks. Complete-case costs can be biased by censoring. No correctness parity or deployment claim."}


def monitor(output, stop):
    with (output / "resources.jsonl").open("w") as stream:
        while not stop.is_set():
            memory = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
            stream.write(json.dumps({"time": time.time(), "load": os.getloadavg(), "mem_available": memory.get("MemAvailable"), "cpu": Path("/proc/stat").read_text().splitlines()[0]}) + "\n")
            stream.flush()
            stop.wait(10)


def main(project):
    if not os.environ.get("SLURM_JOB_ID") or platform.machine() != "aarch64":
        raise RuntimeError("Requires an allocated Linux ARM compute node")
    project = project.resolve()
    output = project / "results" / ("campaign-" + os.environ["SLURM_JOB_ID"])
    output.mkdir(parents=True, exist_ok=False)
    summary = {"job": os.environ["SLURM_JOB_ID"], "status": "preparing", "host": platform.node(), "cpus": os.cpu_count(), "started": time.time()}
    outcomes = []
    stop = threading.Event()
    threading.Thread(target=monitor, args=(output, stop), daemon=True).start()
    offline = None
    try:
        with tempfile.TemporaryDirectory(prefix="contextfish-campaign-", dir="/tmp") as temporary:
            root = Path(temporary)
            source_dir = root / "source"
            shutil.copytree(project / "campaign-source", source_dir)
            os.environ.update(TMPDIR=str(root), TIKTOKEN_CACHE_DIR=str(root / "token-cache"), PIP_CACHE_DIR=str(root / "pip-cache"),
                              XDG_CACHE_HOME=str(root / "cache"), PYTHONNOUSERSITE="1", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
            os.environ.update(GIT_CONFIG_COUNT="2", GIT_CONFIG_KEY_0="gc.auto", GIT_CONFIG_VALUE_0="0", GIT_CONFIG_KEY_1="maintenance.auto", GIT_CONFIG_VALUE_1="false")
            inputs = root / "inputs"
            unpack(project / "campaign-inputs.tgz", inputs)
            tasks = json.loads((inputs / "tasks.json").read_text())["tasks"]
            # No upstream Git history or solution patch is staged.
            for task in tasks:
                archive = inputs / task["snapshot"]
                if sha256(archive.read_bytes()).hexdigest() != task["snapshot_sha256"]:
                    raise RuntimeError("Source snapshot integrity failure")
                base = root / "bases" / task["id"]
                unpack(archive, base)
                init_tree(base)
                task["base_path"] = str(base)
            write_json(output / "plan.json", {"schema": "contextfish.vista.campaign.v1", "tasks": tasks,
                       "replicates": 4, "policies": ["control", "lexical", "structural"], "max_agent_concurrency": 16,
                       "cpu_workers": 112, "agent_wall_seconds": 300, "comparison": "paired full-task policies, not exact checkpoint forks",
                       "source_manifest": json.loads((source_dir / "SOURCE_MANIFEST.json").read_text())})
            # Install only portable task dependencies; keep historical Python 3.9
            # separate from the Python 3.11 experiment runtime.
            task_venv = root / "task-venv"
            subprocess.run([sys.executable, "-m", "virtualenv", "--python", "/usr/bin/python3", str(task_venv)], check=True)
            python = task_venv / "bin/python"
            subprocess.run([str(python), "-m", "pip", "install", "pytest==7.4.4", "attrs", "py==1.11.0", "pytz", "sqlparse==0.3.1", "asgiref==3.2.10"], check=True)
            for task in tasks:
                # This contemporary more-itertools tree uses match/case;
                # historical Requests/Django/pytest use the 3.9 task runtime.
                task["runtime"] = sys.executable if task["id"].startswith("more-itertools") else str(python)
            with ThreadPoolExecutor(max_workers=8) as pool:
                futures = {pool.submit(grade, task, None, root / "preflight" / task["id"], output / "preflight" / task["id"], python, inputs / "graders", True): task for task in tasks}
                for future in as_completed(futures):
                    result = future.result()
                    if not result["baseline_valid"]:
                        raise RuntimeError("Native preflight failed: " + futures[future]["id"])
            summary["status"] = "running"
            write_json(output / "summary.json", summary)
            env = dict(os.environ, CONTEXTFISH_OPENCODE=str(project / "tools/opencode-2.0.29-linux-arm64/opencode"))
            # This process imported the runner before setting env; set its
            # existing module constant explicitly, never mutate global arm state.
            import opencode_probe
            opencode_probe.OPENCODE = Path(env["CONTEXTFISH_OPENCODE"])
            offline_log = (output / "offline.log").open("w")
            offline = subprocess.Popen([sys.executable, str(source_dir / "bench/vista/offline.py"), "--root", str(root), "--output", str(output / "offline"), "--workers", "112"], env=env, stdout=offline_log, stderr=subprocess.STDOUT, start_new_session=True)
            jobs = roster(tasks)
            position = 0
            # Health-gated ramp; no hidden retries or discarded failed attempts.
            for concurrency in (2, 4, 8, 16, 16, 16, 16, 16, 16):
                if position >= len(jobs):
                    break
                batch = jobs[position:position+concurrency]
                position += len(batch)
                if shutil.disk_usage(root).free < 25 * 1024**3:
                    raise RuntimeError("Node-local free space below 25 GiB")
                if sum(p.stat().st_size for p in output.rglob("*") if p.is_file()) > 8 * 1024**3:
                    raise RuntimeError("Evidence retention limit (8 GiB) reached")
                start = time.monotonic()
                failed = []
                with ThreadPoolExecutor(max_workers=concurrency) as pool:
                    futures = [pool.submit(attempt, item, root, output, python, inputs / "graders") for item in batch]
                    for future in as_completed(futures):
                        try:
                            result = future.result()
                            outcomes.append(result)
                            if not result["queue_healthy"]:
                                failed.append(result)
                        except Exception as error:
                            failed.append({"error": repr(error)})
                wave = {"concurrency": concurrency, "attempts": len(batch), "seconds": time.monotonic()-start, "failures": failed}
                with (output / "waves.jsonl").open("a") as writer:
                    writer.write(json.dumps(wave) + "\n")
                summary.update(completed=len(outcomes), queued=len(jobs)-position, results=campaign_summary(outcomes), last_wave=wave)
                write_json(output / "summary.json", summary)
                if failed:
                    raise RuntimeError("Queue halted on integrity/provider/environment error; retained all in-flight outcomes")
            if position != len(jobs):
                raise RuntimeError("Not all planned jobs were scheduled")
            offline.wait(timeout=1800)
            offline_log.close()
            if offline.returncode:
                raise RuntimeError("Offline source/training diagnostics failed; see offline.log")
            summary["status"] = "completed"
    except Exception as error:
        summary.update(status="halted", error=str(error))
        if offline is not None and offline.poll() is None:
            os.killpg(offline.pid, signal.SIGTERM)
            offline.wait(timeout=30)
        raise
    finally:
        stop.set()
        summary.update(completed=len(outcomes), results=campaign_summary(outcomes), ended=time.time())
        write_json(output / "summary.json", summary)
        print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--project-root", type=Path, required=True)
    main(p.parse_args().project_root)
