"""Qualify native development environments with protected benchmark tests.

Reference/test patches are read ONLY by this grader process, outside the agent
checkout and source corpora. Native qualification is not official Docker scoring.
An environment is admitted only after base failures and reference success agree
with the benchmark's fail/pass lists, with no errors or skipped test cases.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import xml.etree.ElementTree as ET

import pyarrow.parquet as pq

from bench.neural.checkpoints import own_workspace
from bench.neural.live_checkpoint import prepare_source, json_write

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "runs/neural/data/swe-bench-extra-11dcbfb3.parquet"
DATASET_SHA256 = "c8633563d41c1a2fde0361650f96b5103b11f74d7feac5c9abf33f58e486d946"
RECIPES = {
    "asottile/pyupgrade": ["tokenize-rt==5.2.0", "mock==5.1.0", "six==1.16.0"],
    "hynek/structlog": ["pretend==1.0.9", "simplejson==3.19.2", "freezegun==1.4.0"],
    "joke2k/faker": ["python-dateutil==2.8.2", "text-unidecode==1.3"],
    "marshmallow-code/apispec": ["marshmallow==3.20.2", "PyYAML==6.0.2", "webargs==8.4.0",
                               "prance==23.6.21.0", "openapi-spec-validator==0.6.0"],
    "pre-commit/pre-commit-hooks": ["pre-commit==3.5.0", "re-assert==1.1.0", "ruamel.yaml==0.17.35"],
    "pycqa/flake8-bugbear": ["flake8==3.9.2", "attrs==23.2.0", "hypothesis==6.98.2"],
    "pycqa/pyflakes": [],
    "tobymao/sqlglot": [],
    "mahmoud/boltons": [],
    "m-lundberg/simple-pid": [],
    "andialbrecht/sqlparse": [],
}


def roster():
    """Prespecify issue priority from public IDs, before any agent outcomes."""
    if sha256(DATASET.read_bytes()).hexdigest() != DATASET_SHA256:
        raise ValueError("Protected grading dataset checksum mismatch")
    rows = pq.read_table(DATASET, columns=["instance_id", "repo", "base_commit", "problem_statement", "FAIL_TO_PASS", "PASS_TO_PASS", "meta"]).to_pylist()
    result = {}
    for repo in sorted(RECIPES):
        eligible = [r for r in rows if r["repo"].lower() == repo and r["FAIL_TO_PASS"] and r["PASS_TO_PASS"] and r["meta"]["has_test_patch"]]
        result[repo] = sorted(eligible, key=lambda r: sha256(("pilot-environment-131:" + r["instance_id"]).encode()).hexdigest())
    return result


def command(args, cwd, output, name, *, env=None, timeout=180):
    started = time.monotonic()
    completed = subprocess.run(args, cwd=cwd, env=env, capture_output=True, timeout=timeout)
    (output / (name + ".stdout.txt")).write_bytes(completed.stdout)
    (output / (name + ".stderr.txt")).write_bytes(completed.stderr)
    return {"argv": list(map(str, args)), "exit_code": completed.returncode, "seconds": time.monotonic() - started}


def pytest_grade(python, workspace, identifiers, output, name):
    if not identifiers or len(identifiers) > 5000 or any(not isinstance(s, str) or not s or s.startswith("-") or ".." in s.split("::")[0].split("/") or Path(s.split("::")[0]).is_absolute() for s in identifiers):
        raise ValueError("Unsupported benchmark test identifiers")
    xml = (output / (name + ".xml")).resolve()
    env = {**os.environ, "PYTHONPATH": str(workspace / "src") + os.pathsep + str(workspace),
           "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    run = command([str(python), "-m", "pytest", "-q", "-o", "addopts=", "--junitxml=" + str(xml), *identifiers],
                  workspace, output, name, env=env, timeout=120)
    if not xml.is_file():
        return {**run, "valid_results": False}
    suites = ET.parse(xml).getroot()
    cases = list(suites.iter("testcase"))
    counts = {kind: sum(c.find(kind) is not None for c in cases) for kind in ("failure", "error", "skipped")}
    return {**run, "cases": len(cases), **counts, "valid_results": bool(cases) and not counts["error"] and not counts["skipped"]}


def qualify(repository, output, *, priority=0, python="3.11"):
    repository = repository.lower()
    if repository not in RECIPES:
        raise ValueError("Repository has no recorded native dependency recipe")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    row = roster()[repository][priority]
    public = {"id": row["instance_id"], "git_url": f"https://github.com/{row['repo']}.git", "base_commit": row["base_commit"],
              "task": row["problem_statement"], "split": "development-pilot-environment", "protected_test_paths": []}
    json_write(output / "public-task.json", public)
    report = {"schema": "contextfish.native-environment-qualification.v1", "task_id": row["instance_id"], "repository": repository,
              "dataset_revision": "11dcbfb30e19552df2a2f8030bd764adc95c92a5", "dataset_sha256": DATASET_SHA256,
              "priority_seed": 131, "priority": priority, "implementation_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
              "grading_surface": "native pytest benchmark-provided test IDs/patch; not official SWE-bench Docker scoring",
              "provider_calls": 0, "agent_outcomes_observed": 0, "status": "qualification failed"}
    try:
        workspace = own_workspace(output / "agent-workspace")
        source = prepare_source(public, workspace)
        json_write(output / "source.json", source)
        private = output / "grader-private"
        private.mkdir(mode=0o700)
        selected = pq.read_table(DATASET, columns=["instance_id", "test_patch", "patch"], filters=[("instance_id", "=", row["instance_id"])]).to_pylist()
        if len(selected) != 1:
            raise ValueError("Ambiguous protected grading row")
        for name, column in (("tests.patch", "test_patch"), ("reference.patch", "patch")):
            (private / name).write_text(selected[0][column])
            (private / name).chmod(0o600)
        report["protected_patch_sha256"] = {name: sha256((private / name).read_bytes()).hexdigest() for name in ("tests.patch", "reference.patch")}
        baseline, reference = private / "baseline", private / "reference"
        for directory in (baseline, reference):
            shutil.copytree(workspace, directory, ignore=shutil.ignore_patterns(".git", ".contextfish-owned-workspace"))
            subprocess.run(["git", "init", "--quiet", str(directory)], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(directory), "apply", "--check", str(private / "tests.patch")], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(directory), "apply", str(private / "tests.patch")], check=True, capture_output=True)
        subprocess.run(["git", "-C", str(reference), "apply", "--check", str(private / "reference.patch")], check=True, capture_output=True)
        subprocess.run(["git", "-C", str(reference), "apply", str(private / "reference.patch")], check=True, capture_output=True)
        environment = output / "venv"
        created = command(["uv", "venv", "--python", python, str(environment)], output, output, "create-env")
        if created["exit_code"]:
            raise ValueError("Pinned Python environment unavailable")
        executable = environment / "bin/python"
        installed = command(["uv", "pip", "install", "--python", str(executable), "pytest==7.4.4", "setuptools==70.3.0", "wheel==0.44.0",
                             *RECIPES[repository], "-e", str(workspace)], output, output, "install-env", timeout=240)
        if installed["exit_code"]:
            raise ValueError("Native dependencies could not be installed")
        frozen = subprocess.check_output(["uv", "pip", "freeze", "--python", str(executable)], text=True)
        (output / "requirements.lock.txt").write_text(frozen)
        report["environment"] = {"python": subprocess.check_output([str(executable), "--version"], text=True).strip(),
                                 "requirements_sha256": sha256(frozen.encode()).hexdigest(), "recipe": RECIPES[repository]}
        results = {}
        for name, directory, ids in (("base-fail-to-pass", baseline, row["FAIL_TO_PASS"]), ("base-pass-to-pass", baseline, row["PASS_TO_PASS"]),
                                     ("reference-all", reference, [*row["FAIL_TO_PASS"], *row["PASS_TO_PASS"]])):
            results[name] = pytest_grade(executable, directory, ids, output, name)
        report["grades"] = results
        fail, passed, oracle = results.values()
        qualified = all(r["valid_results"] for r in results.values()) and fail["exit_code"] == 1 and fail["failure"] == fail["cases"] and passed["exit_code"] == oracle["exit_code"] == 0
        report["status"] = "qualified" if qualified else "qualification failed: base/reference tests disagree or environment unsupported"
        report["test_counts"] = {"fail_to_pass_ids": len(row["FAIL_TO_PASS"]), "pass_to_pass_ids": len(row["PASS_TO_PASS"])}
    except Exception as error:
        report["error"] = type(error).__name__ + ": " + str(error)[:800]
    report["seconds"] = time.monotonic() - started
    json_write(output / "qualification.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repository", required=True, choices=tuple(RECIPES))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--priority", type=int, default=0)
    args = parser.parse_args()
    print(json.dumps(qualify(args.repository, args.output, priority=args.priority)))
