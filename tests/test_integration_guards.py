import json

import pytest

from bench.synthetic_fixture import create_fixture
from contextfish.benchmark import _prepare_source, run_benchmark


def test_source_clone_reused_across_tasks(tmp_path):
    fixture = create_fixture(tmp_path / "fixture")
    first = _prepare_source(str(fixture["repo"]), tmp_path / "cache", "first", fixture["base_commit"])
    second = _prepare_source(str(fixture["repo"]), tmp_path / "cache", "second", fixture["base_commit"])
    assert first["cache_path"] == second["cache_path"]
    assert first["source_tree"] == second["source_tree"]


def test_issue_only_pilot_cannot_launch_ungraded_agents(tmp_path):
    fixture = create_fixture(tmp_path / "fixture")
    manifest = {"schema": "contextfish.bench.v1", "grading": {"type": "official_swebench_harness_required"},
                "tasks": [{"id": "issue-only", "repo": str(fixture["repo"]), "base_commit": fixture["base_commit"], "task": "Fix division"}]}
    config = {"schema": "contextfish.runner.v1", "adapter": "external", "command": ["this-agent-must-not-launch"]}
    m = tmp_path / "manifest.json"; m.write_text(json.dumps(manifest))
    c = tmp_path / "config.json"; c.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="before any coding agents"):
        run_benchmark(m, c, tmp_path / "results")
    assert not (tmp_path / "results").exists()
