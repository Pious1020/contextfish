"""Freeze and execute the independent grading surface of qualified native tasks.

Candidate implementations are overlaid on a checksum-verified base/test tree.
Candidate test edits, pytest configuration and conftest edits do not redefine
the grader. This is native benchmark-test scoring, not official Docker scoring
or an adversarial-code sandbox. Hidden test/reference patches stay outside the
agent checkout and provider-visible material.
"""
from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import xml.etree.ElementTree as ET

from contextfish.neural.contract import digest

ROOT = Path(__file__).resolve().parents[2]
SKIP = {".git", ".opencode", ".pytest_cache", "__pycache__", ".contextfish-owned-workspace", ".contextfish-owned", ".coverage"}


def file_tree(directory):
    """Record all ordinary files; never follow source-tree symlinks."""
    directory = Path(directory).resolve()
    result = {}
    for path in sorted(directory.rglob("*")):
        relative = path.relative_to(directory)
        if any(p in SKIP or p.endswith((".egg-info", ".dist-info")) for p in relative.parts):
            continue
        if path.is_symlink():
            raise ValueError("Independent grading refuses unrecorded symlink semantics")
        if path.is_file():
            result[relative.as_posix()] = sha256(path.read_bytes()).hexdigest()
    return result


def protected_path(name):
    path = Path(name)
    return (any(p in {"test", "tests", "testing"} for p in path.parts)
            or path.name.startswith("test_") or path.name.endswith("_test.py")
            or path.name in {"conftest.py", "pytest.ini", ".pytest.ini", "sitecustomize.py", "usercustomize.py"})


def patch_paths(path):
    result = subprocess.run(["git", "apply", "--numstat", "-z", str(path)],capture_output=True,check=True)
    paths=set()
    for row in result.stdout.split(b"\0"):
        if not row:continue
        columns=row.split(b"\t",2)
        if len(columns)!=3 or not columns[2]:
            raise ValueError("Unsupported renamed/ambiguous protected patch path")
        name=columns[2].decode("utf-8")
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError("Unsafe protected patch path")
        paths.add(name)
    if not paths:raise ValueError("Protected test patch contains no paths")
    return paths


def freeze_grader(qualification, destination):
    qualification, destination = Path(qualification).resolve(), Path(destination).resolve()
    report = json.loads(qualification.read_text())
    if report["status"] != "qualified":
        raise ValueError("Independent grader requires a qualified base/reference environment")
    origin = qualification.parent
    baseline, original = origin / "grader-private/baseline", origin / "agent-workspace"
    if baseline.is_relative_to(original):
        raise ValueError("Independent tests cannot reside in the agent checkout")
    for name, expected in report["protected_patch_sha256"].items():
        if sha256((origin / "grader-private" / name).read_bytes()).hexdigest() != expected:
            raise ValueError("Protected grader patch changed after qualification")
    requirements = origin / "requirements.lock.txt"
    if sha256(requirements.read_bytes()).hexdigest() != report["environment"]["requirements_sha256"]:
        raise ValueError("Qualified dependency lock changed")
    trees = {"baseline":file_tree(baseline), "original":file_tree(original)}
    # Every file introduced/changed by the benchmark test patch is protected,
    # including fixtures that do not live in a conventional tests directory.
    test_patch_paths = patch_paths(origin / "grader-private/tests.patch")
    protected = sorted({name for name in trees["baseline"] if protected_path(name)} | test_patch_paths)
    grades = report["grades"]
    identifiers = {"fail_to_pass":grades["base-fail-to-pass"]["argv"][7:],
                   "pass_to_pass":grades["base-pass-to-pass"]["argv"][7:]}
    # Qualification currently records: python -m pytest -q -o addopts= --junitxml=... IDS.
    # Refuse an altered command shape rather than interpreting arbitrary flags.
    for key, phase in (("fail_to_pass", "base-fail-to-pass"), ("pass_to_pass", "base-pass-to-pass")):
        argv = grades[phase]["argv"]
        if argv[1:6] != ["-m", "pytest", "-q", "-o", "addopts="] or not argv[6].startswith("--junitxml="):
            raise ValueError("Unknown qualified test command shape")
        if not identifiers[key] or any(s.startswith("-") for s in identifiers[key]):
            raise ValueError("Missing or invalid independent test identifiers")
    spec = {"schema":"contextfish.independent-native-grader.v1", "task_id":report["task_id"],
            "qualification_sha256":sha256(qualification.read_bytes()).hexdigest(),
            "baseline":str(baseline), "baseline_files":trees["baseline"], "original_files":trees["original"],
            "protected_paths":protected, "identifiers":identifiers,
            "expected_cases":{k:grades[p]["cases"] for k,p in (("fail_to_pass","base-fail-to-pass"),("pass_to_pass","base-pass-to-pass"))},
            "python":str(origin / "venv/bin/python"), "requirements":str(requirements),
            "requirements_sha256":report["environment"]["requirements_sha256"],
            "worker_sha256":sha256((ROOT / "bench/neural/grader_worker.py").read_bytes()).hexdigest(),
            "grading_surface":report["grading_surface"], "candidate_tests":"ignored; independent protected tests are restored"}
    spec["grader_sha256"] = digest(spec)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if json.loads(destination.read_text()) != spec:
            raise ValueError("Frozen grader identity already exists with different contents")
    else:
        destination.write_text(json.dumps(spec,indent=2)+"\n")
        destination.chmod(0o600)
    return spec


def grade(specification, candidate, output, *, timeout=120):
    specification, candidate, output = Path(specification), Path(candidate).resolve(), Path(output).resolve()
    spec = json.loads(specification.read_text())
    if spec["schema"] != "contextfish.independent-native-grader.v1" or digest({k:v for k,v in spec.items() if k!="grader_sha256"}) != spec["grader_sha256"]:
        raise ValueError("Independent grader identity mismatch")
    baseline = Path(spec["baseline"])
    if candidate == baseline or candidate.is_relative_to(baseline) or baseline.is_relative_to(candidate):
        raise ValueError("Candidate and independent test tree must be disjoint")
    if file_tree(baseline) != spec["baseline_files"]:
        raise ValueError("Protected baseline/test tree changed")
    if sha256(Path(spec["requirements"]).read_bytes()).hexdigest()!=spec["requirements_sha256"]:
        raise ValueError("Independent dependency lock changed")
    worker = ROOT / "bench/neural/grader_worker.py"
    if sha256(worker.read_bytes()).hexdigest()!=spec["worker_sha256"]:
        raise ValueError("Independent worker version changed")
    files = file_tree(candidate)
    if sum((candidate/name).stat().st_size for name in files)>128<<20:
        raise ValueError("Candidate grading byte ceiling exceeded")
    output.mkdir(parents=True,exist_ok=False)
    output.chmod(0o700)
    (output/"pytest.ini").write_text("[pytest]\n")
    started = time.monotonic()
    phases = {}
    protected = set(spec["protected_paths"])
    with tempfile.TemporaryDirectory(prefix="contextfish-independent-grade-") as temporary:
        workspace = Path(temporary)/"source";workspace.mkdir()
        # Reconstruct using hashes, not ambient ignored files/dependency caches.
        for name, expected in spec["baseline_files"].items():
            if name not in protected and (name not in files or protected_path(name)):
                continue
            origin = baseline/name if name in protected or protected_path(name) else candidate/name
            target=workspace/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(origin,target)
        for name in files:
            if name in protected or protected_path(name) or name in spec["baseline_files"]:
                continue
            target=workspace/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(candidate/name,target)
        (output/"executed-source-hashes.json").write_text(json.dumps(file_tree(workspace),indent=2)+"\n")
        for phase, identifiers in spec["identifiers"].items():
            ids=output/(phase+".identifiers.json");ids.write_text(json.dumps(identifiers)+"\n")
            xml=output/(phase+".xml")
            command=[spec["python"],"-I",str(worker),"--workspace",str(workspace),"--identifiers",str(ids),
                     "--junit",str(xml),"--config",str(output/"pytest.ini")]
            before=time.monotonic()
            try:
                result=subprocess.run(command,cwd=workspace,capture_output=True,timeout=timeout,
                    env={k:v for k,v in os.environ.items() if k not in {"PYTHONPATH","PYTHONSTARTUP","PYTEST_ADDOPTS","PYTEST_PLUGINS"}})
                for kind,body in (("stdout",result.stdout),("stderr",result.stderr)):
                    path=output/(phase+"."+kind+".txt");path.write_bytes(body);path.chmod(0o600)
                cases=list(ET.parse(xml).getroot().iter("testcase")) if xml.is_file() else []
                counts={kind:sum(c.find(kind)is not None for c in cases) for kind in ("failure","error","skipped")}
                valid=len(cases)==spec["expected_cases"][phase] and not counts["error"] and not counts["skipped"]
                phases[phase]={"exit_code":result.returncode,"cases":len(cases),**counts,"valid_results":valid,
                               "success":valid and result.returncode==0 and not counts["failure"],"seconds":time.monotonic()-before}
            except subprocess.TimeoutExpired as error:
                phases[phase]={"valid_results":False,"success":False,"status":"grader timeout","seconds":time.monotonic()-before}
                for kind,body in (("stdout",error.stdout or b""),("stderr",error.stderr or b"")):
                    (output/(phase+"."+kind+".txt")).write_bytes(body)
        report={"schema":"contextfish.independent-native-grade.v1","task_id":spec["task_id"],"grader_sha256":spec["grader_sha256"],
                "candidate_source_sha256":digest(files),"protected_baseline_sha256":digest(spec["baseline_files"]),
                "success":all(p["success"] for p in phases.values()),"valid_results":all(p["valid_results"] for p in phases.values()),
                "phases":phases,"seconds":time.monotonic()-started,"grading_surface":spec["grading_surface"],
                "candidate_test_edits_ignored":[name for name in files.keys()|spec["original_files"].keys()
                    if (name in protected or protected_path(name)) and files.get(name)!=spec["original_files"].get(name)]}
    (output/"grade.json").write_text(json.dumps(report,indent=2)+"\n")
    return report
