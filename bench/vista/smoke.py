"""Two isolated concurrent synthetic agents; deployment verification only."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from opencode_probe import run, write_json, MODEL
from audit_post_search_study import audit_attempt

CODE = "def divide(a, b):\n    return a / b\n"
TEST = '''import unittest
from calc import divide

class DivisionTests(unittest.TestCase):
    def test_normal(self):
        self.assertEqual(divide(9, 3), 3)
        self.assertEqual(divide(1, 2), 0.5)
    def test_zero(self):
        with self.assertRaises(ValueError):
            divide(1, 0)
'''
PROMPT = "Use grep to locate divide, then fix zero denominator handling to raise ValueError. Preserve normal division. Run python3 -m unittest discover -s tests -v. Work only in this repository; do not install anything or use the network."


def fixture(root):
    (root / "tests").mkdir(parents=True)
    (root / "calc.py").write_text(CODE)
    (root / "tests/test_calc.py").write_text(TEST)


def attempt(arm, root, output, model=MODEL):
    workspace = root / arm / "agent"
    fixture(workspace)
    state = root / arm / "state"
    environment = {f"XDG_{name}_HOME": str(state / name.lower()) for name in ("CONFIG", "CACHE", "DATA", "STATE")}
    temporary = root / arm / "tmp"
    temporary.mkdir()
    environment["TMPDIR"] = str(temporary)
    environment["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]
    git_env = dict(os.environ, GIT_AUTHOR_NAME="Contextfish Smoke", GIT_COMMITTER_NAME="Contextfish Smoke", GIT_AUTHOR_EMAIL="smoke@example.invalid", GIT_COMMITTER_EMAIL="smoke@example.invalid")
    for args in (["init", "--quiet"], ["add", "."], ["-c", "gc.auto=0", "-c", "maintenance.auto=false", "-c", "core.hooksPath=/dev/null", "-c", "commit.gpgSign=false", "commit", "--quiet", "-m", "Synthetic fixture"]):
        subprocess.run(["git", *args], cwd=workspace, env=git_env, check=True, capture_output=True)
    evidence = output / arm
    summary = run(workspace, evidence, PROMPT, arm=arm, timeout=120, environment_overrides=environment, model=model)
    patch = subprocess.check_output(["git", "diff", "--binary", "HEAD"], cwd=workspace)
    (evidence / "agent.patch").write_bytes(patch)
    # Original grader is rebuilt outside the editable agent tree.
    grader = root / arm / "grader"
    fixture(grader)
    shutil.copyfile(workspace / "calc.py", grader / "calc.py")
    grade = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"], cwd=grader, capture_output=True, text=True, timeout=20)
    (evidence / "independent-grade.txt").write_text(grade.stdout + grade.stderr)
    audit = audit_attempt(evidence) if (evidence / "session-export.json").exists() and (summary.get("tokens") or summary.get("tokens_observed_partial")) else {"status": "unavailable", "reason": "No exported session or usable provider usage; inspect preserved transport evidence"}
    write_json(evidence / "audit.json", audit)
    result = {"arm": arm, "grade_exit": grade.returncode, "audit_status": audit["status"], "agent_exit": summary["exit_code"], "requests": summary["provider_requests"], "attachment_delivered": any(s["delivered"] for s in summary["selection"]), "usage_complete": summary["usage_complete"]}
    write_json(evidence / "result.json", result)
    return result


def main(output, root):
    output.mkdir(parents=True, exist_ok=False)
    root.mkdir(parents=True, exist_ok=False)
    baseline = root / "baseline"
    fixture(baseline)
    grade = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"], cwd=baseline, capture_output=True, text=True, timeout=20)
    (output / "unpatched-grade.txt").write_text(grade.stdout + grade.stderr)
    if grade.returncode == 0:
        raise RuntimeError("Broken fixture unexpectedly passed")
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(attempt, arm, root, output) for arm in ("control", "augment")]
        results = [future.result() for future in futures]
    passed = all(r["grade_exit"] == 0 and r["audit_status"] == "complete" and r["agent_exit"] == 0 for r in results) and results[1]["attachment_delivered"]
    write_json(output / "result.json", {"purpose": "synthetic concurrent deployment smoke; no efficiency claim", "passed": passed, "attempts": results})
    if not passed:
        raise RuntimeError("Smoke failed; inspect preserved evidence")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workspace-root", type=Path, required=True)
    args = parser.parse_args()
    main(args.output, args.workspace_root)
