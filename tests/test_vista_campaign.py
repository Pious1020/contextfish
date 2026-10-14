"""Isolation, support and stop gates for the compute-node campaign."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
from opencode_probe_structural import select
from vista.campaign import infrastructure_error, roster


def test_attaches_exact_anchor_and_local_callee_within_budget(tmp_path):
    (tmp_path / "a.py").write_text("def helper(x):\n    return x + 1\n\ndef target(x):\n    return helper(x)\n")
    result = select(tmp_path, "fix target", "target", "a.py:4:def target(x):")
    assert len(result["selected"]) == 2
    assert result["selected"][1]["relation"]
    assert result["tokens"] <= 1500
    assert not select(tmp_path, "fix target", "target", "a.py:4:def target(x):", budget=1)["selected"]


def test_abstains_without_exact_name_and_excludes_exposed_neighbor(tmp_path):
    (tmp_path / "a.py").write_text("def helper(x):\n    return x + 1\n\ndef target(x):\n    return helper(x)\n")
    assert not select(tmp_path, "fix target", "return", "a.py:5: return helper(x)")["selected"]
    result = select(tmp_path, "fix target", "target", "a.py:4:def target(x):", ["def helper(x):\n    return x + 1"])
    assert len(result["selected"]) == 1


def test_imports_cannot_escape_workspace(tmp_path):
    (tmp_path / "a.py").write_text("from ...outside import helper\n\ndef target(x):\n    return helper(x)\n")
    result = select(tmp_path, "fix target", "target", "a.py:3:def target(x):")
    assert len(result["selected"]) == 1


def test_resolves_explicit_import_and_rejects_symlink(tmp_path):
    (tmp_path / "a.py").write_text("from helper import increment\n\ndef target(x):\n    return increment(x)\n")
    helper = tmp_path / "helper.py"
    helper.write_text("def increment(x):\n    return x + 1\n")
    assert len(select(tmp_path, "fix target", "target", "a.py:3:def target(x):")["selected"]) == 2
    helper.unlink()
    helper.symlink_to(tmp_path / "a.py")
    assert len(select(tmp_path, "fix target", "target", "a.py:3:def target(x):")["selected"]) == 1


def test_intended_collection_regression_is_not_environment_failure():
    assert not infrastructure_error("ERROR collecting test_numeric_prefix.py\nTypeError: argument of type 'int' is not iterable")
    assert infrastructure_error("SyntaxError: invalid syntax")
    assert infrastructure_error("ModuleNotFoundError: No module named 'attrs'")


def test_roster_balances_every_policy_and_replication():
    tasks = [{"id": str(i)} for i in range(8)]
    jobs = roster(tasks)
    assert len(jobs) == 96
    assert len({(task["id"], policy, rep) for task, policy, rep in jobs}) == 96
    for task in tasks:
        for rep in range(1, 5):
            assert {p for t, p, r in jobs if t == task and r == rep} == {"control", "lexical", "structural"}
