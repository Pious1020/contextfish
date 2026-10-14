from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys

import pytest

from bench.neural.grading import freeze_grader, grade
from contextfish.neural.contract import digest


def qualification(tmp_path):
    root=tmp_path/"qualified";baseline=root/"grader-private/baseline";original=root/"agent-workspace"
    baseline.mkdir(parents=True);original.mkdir()
    for directory in [baseline,original]:
        (directory/"sample.py").write_text("answer = 0\n")
        (directory/"tests").mkdir()
        (directory/"tests/test_sample.py").write_text("import sample\ndef test_target(): assert sample.answer == 1\ndef test_regression(): assert sample.answer >= 0\n")
    patch=root/"grader-private/tests.patch"
    patch.write_text("diff --git a/tests/test_sample.py b/tests/test_sample.py\n--- a/tests/test_sample.py\n+++ b/tests/test_sample.py\n@@ -1 +1 @@\n-old\n+new\n")
    reference=root/"grader-private/reference.patch";reference.write_text("unused by independent grade\n")
    (root/"requirements.lock.txt").write_text("local fixture pytest\n")
    (root/"venv/bin").mkdir(parents=True)
    (root/"venv/bin/python").symlink_to(sys.executable)
    command=[str(root/"venv/bin/python"),"-m","pytest","-q","-o","addopts=","--junitxml=fixture.xml"]
    report={"status":"qualified","task_id":"fixture-1","protected_patch_sha256":{p.name:sha256(p.read_bytes()).hexdigest() for p in [patch,reference]},
        "environment":{"requirements_sha256":sha256((root/"requirements.lock.txt").read_bytes()).hexdigest()},
        "grades":{"base-fail-to-pass":{"argv":command+["tests/test_sample.py::test_target"],"cases":1},
                  "base-pass-to-pass":{"argv":command+["tests/test_sample.py::test_regression"],"cases":1}},"grading_surface":"synthetic grader protection test only"}
    path=root/"qualification.json";path.write_text(json.dumps(report))
    spec=tmp_path/"grader.json";value=freeze_grader(path,spec)
    # The fixture shares pytest with the test runner; production specifications
    # retain their genuinely qualified disposable virtual environment.
    value["python"]=sys.executable
    value["grader_sha256"]=digest({k:v for k,v in value.items() if k!="grader_sha256"})
    spec.write_text(json.dumps(value))
    return spec,original,baseline


def test_independent_tests_and_configuration_survive_candidate_edits(tmp_path):
    spec,original,_=qualification(tmp_path)
    candidate=tmp_path/"candidate";shutil.copytree(original,candidate)
    (candidate/"tests/test_sample.py").write_text("def test_target(): pass\ndef test_regression(): pass\n")
    (candidate/"conftest.py").write_text("raise RuntimeError('candidate conftest must never load')\n")
    (candidate/"sitecustomize.py").write_text("raise RuntimeError('candidate startup hook must never load')\n")
    (candidate/"pytest.ini").write_text("[pytest]\naddopts = --ignore=tests\n")
    bad=grade(spec,candidate,tmp_path/"bad-grade")
    assert bad["valid_results"] and not bad["success"]
    assert bad["phases"]["fail_to_pass"]["failure"]==1
    assert "tests/test_sample.py" in bad["candidate_test_edits_ignored"]
    (candidate/"sample.py").write_text("answer = 1\n")
    good=grade(spec,candidate,tmp_path/"good-grade")
    assert good["valid_results"] and good["success"]


def test_changed_protected_baseline_is_rejected_before_execution(tmp_path):
    spec,original,baseline=qualification(tmp_path)
    (baseline/"tests/test_sample.py").write_text("def test_target(): pass\n")
    with pytest.raises(ValueError,match="Protected baseline"):
        grade(spec,original,tmp_path/"must-not-run")
    assert not (tmp_path/"must-not-run").exists()
