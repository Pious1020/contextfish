from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.synthetic_fixture import create_fixture
from bench.freeze_swebench import freeze_manifest
import contextfish.benchmark as benchmark
from contextfish.benchmark import run_benchmark


def _write_inputs(root: Path, fixture: dict, *, arms=None, attempts=1, command=None, token_limit=30):
    manifest_path = root / "manifest.json"
    config_path = root / "runner.json"
    manifest = {
        "schema": "contextfish.bench.v1",
        "tasks": [
            {
                "id": "synthetic-divide-zero",
                "repo_path": "./repo",
                "base_commit": fixture["base_commit"],
                "split": "synthetic-smoke",
                "task": "When denominator is zero, raise ValueError rather than returning zero.",
                "test_command": [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
                "protected_test_paths": ["tests"],
            }
        ],
    }
    config = {
        "schema": "contextfish.runner.v1",
        "adapter": "external",
        "command": command or [sys.executable, str(Path(__file__).parents[1] / "bench" / "fake_runner.py")],
        "attempts": attempts,
        "arms": arms or ["ordinary", "greedy", "beam"],
        "pack_budget": 800,
        "wall_time_seconds": 20,
        "total_token_limit": token_limit,
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    config_path.write_text(json.dumps(config), encoding="utf-8")
    return manifest_path, config_path


def _install_fake_pack(monkeypatch, *, fail_selector=None):
    calls = []
    pack_text = "## src/calc.py:1-4\ndef divide(numerator, denominator): ...\n"

    def pack(**kwargs):
        calls.append(kwargs)
        if kwargs["selector"] == fail_selector:
            raise ValueError("synthetic selector failure")
        return {
            "schema": "contextfish.pack.v1",
            "text": pack_text,
            "tokens": 22,
            "selector": kwargs["selector"],
            "tokenizer": {"encoding": "synthetic"},
            "score": 100,
            "selected": [],
            "stats": {"total_seconds": 0.001},
            "warnings": [],
        }

    monkeypatch.setitem(sys.modules, "contextfish.packing", SimpleNamespace(pack=pack))
    return calls, pack_text


@pytest.mark.parametrize("arms", [["ordinary", "greedy", "beam"], ["ordinary", "rank", "greedy", "beam"],
                                  ["ordinary", "chess-material", "stockfish", "stockfish-blind"],
                                  ["ordinary", "greedy-structure", "beam-bm25", "stockfish-graph"],
                                  ["ordinary", "greedy-focus", "greedy-focus-global", "beam-structure-global"]])
def test_controlled_arms_inject_only_the_exact_selected_pack(monkeypatch, tmp_path: Path, arms) -> None:
    fixture_root = tmp_path / "fixture"
    fixture = create_fixture(fixture_root)
    manifest, config = _write_inputs(fixture_root, fixture, arms=arms)
    calls, pack_text = _install_fake_pack(monkeypatch)
    output = tmp_path / "runs"

    summary = run_benchmark(manifest, config, output)

    assert summary["attempt_count"] == len(arms)
    assert all(summary["summary_by_arm"][arm]["solved"] == 1 for arm in arms)
    assert summary["observed_total_token_limit_exceeded_count"] == len(arms)
    assert summary["summary_by_arm"]["ordinary"]["input_tokens_sum"] == 31
    assert summary["summary_by_arm"]["ordinary"]["input_tokens_complete"] is True
    assert len(calls) == len(arms) - 1
    if "greedy-structure" in arms:
        assert [(c["selector"], c.get("evaluator")) for c in calls] == [
            ("greedy", "structure"), ("beam", "bm25"), ("stockfish", "graph")]
    if "greedy-focus-global" in arms:
        assert [(c["selector"], c.get("evaluator"), c.get("retriever", "baseline")) for c in calls] == [
            ("greedy", "focus", "baseline"), ("greedy", "focus", "bm25-global"),
            ("beam", "structure", "bm25-global")]
    records = [json.loads(line) for line in (output / "results.jsonl").read_text().splitlines()]
    by_arm = {item["arm"]: item for item in records}
    ordinary = by_arm["ordinary"]
    assert ordinary["pack"] is None
    ordinary_request = json.loads((Path(ordinary["artifact_dir"]) / "request.json").read_text())
    assert ordinary_request["initial_context"] == ""
    assert "Contextfish initial source pack" not in ordinary_request["prompt"]
    for arm in (arm for arm in arms if arm != "ordinary"):
        record = by_arm[arm]
        request = json.loads((Path(record["artifact_dir"]) / "request.json").read_text())
        assert request["initial_context"] == pack_text
        assert request["prompt"].endswith(pack_text)
        assert (Path(record["artifact_dir"]) / "pack.md").read_text() == pack_text
        assert record["pack"]["text_sha256"]
        assert record["implementation"]["pipeline_source_sha256"]

    workspace = Path(ordinary["artifact_dir"]) / "workspace"
    assert "" == __import__("subprocess").run(
        ["git", "-C", str(workspace), "remote"], capture_output=True, text=True, check=True
    ).stdout.strip()
    assert __import__("subprocess").run(
        ["git", "-C", str(workspace), "rev-list", "--count", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip() == "1"


def test_pack_failure_is_recorded_and_later_arms_continue(monkeypatch, tmp_path: Path) -> None:
    fixture_root = tmp_path / "fixture"
    fixture = create_fixture(fixture_root)
    manifest, config = _write_inputs(fixture_root, fixture)
    _install_fake_pack(monkeypatch, fail_selector="beam")

    summary = run_benchmark(manifest, config, tmp_path / "runs")
    records = [json.loads(line) for line in (tmp_path / "runs" / "results.jsonl").read_text().splitlines()]

    assert [record["arm"] for record in records] == ["ordinary", "greedy", "beam"]
    assert records[2]["status"] == "infrastructure_error"
    assert records[2]["error"]["message"] == "synthetic selector failure"
    assert summary["infrastructure_failure_count"] == 1
    assert summary["summary_by_arm"]["beam"]["usage_observed_attempts"] == 0
    assert summary["summary_by_arm"]["beam"]["input_tokens_sum"] is None
    assert summary["summary_by_arm"]["ordinary"]["solved"] == 1
    assert summary["summary_by_arm"]["greedy"]["solved"] == 1


def test_task_environment_is_shared_by_agent_and_independent_grader(tmp_path: Path) -> None:
    fixture_root = tmp_path / "fixture"
    fixture = create_fixture(fixture_root)
    manifest_path, config_path = _write_inputs(fixture_root, fixture, arms=["ordinary"])

    global_bin = tmp_path / "global-bin"
    task_bin = tmp_path / "task-bin"
    global_pythonpath = tmp_path / "global-pythonpath"
    task_pythonpath = tmp_path / "task-pythonpath"
    for path in (global_bin, task_bin, global_pythonpath, task_pythonpath):
        path.mkdir()
    (global_bin / "python").symlink_to(sys.executable)
    (task_bin / "python").symlink_to(sys.executable)

    agent_script = tmp_path / "record-agent-env.py"
    agent_script.write_text(
        "import json, os, pathlib, shutil, sys\n"
        "request = json.load(sys.stdin)\n"
        "observed = {'PATH': os.environ.get('PATH'), 'PYTHONPATH': os.environ.get('PYTHONPATH'), 'which_python': shutil.which('python'), 'sys_executable': os.path.realpath(sys.executable)}\n"
        "pathlib.Path(request['workspace'], 'agent-environment.json').write_text(json.dumps(observed))\n"
        "print(json.dumps({'schema':'contextfish.runner.result.v1','status':'completed','usage':{'input_tokens':1,'output_tokens':1}}))\n",
        encoding="utf-8",
    )
    grader_script = tmp_path / "read-grader-env.py"
    grader_script.write_text(
        "import json, os, shutil, sys\n"
        "print(json.dumps({'PATH': os.environ.get('PATH'), 'PYTHONPATH': os.environ.get('PYTHONPATH'), 'which_python': shutil.which('python'), 'sys_executable': os.path.realpath(sys.executable)}))\n",
        encoding="utf-8",
    )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["tasks"][0]["test_command"] = ["python", str(grader_script)]
    manifest["tasks"][0]["environment"] = {
        "PATH": str(task_bin),
        "PYTHONPATH": str(task_pythonpath),
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["command"] = [sys.executable, str(agent_script)]
    config["environment"] = {
        "PATH": str(global_bin),
        "PYTHONPATH": str(global_pythonpath),
    }
    config_path.write_text(json.dumps(config), encoding="utf-8")

    output = tmp_path / "runs"
    run_benchmark(manifest_path, config_path, output)

    record = json.loads((output / "results.jsonl").read_text(encoding="utf-8").strip())
    agent_result = json.loads(
        (Path(record["artifact_dir"]) / "agent.json").read_text(encoding="utf-8")
    )
    workspace = Path(record["artifact_dir"]) / "workspace"
    agent_record = json.loads(
        (workspace / "agent-environment.json").read_text(encoding="utf-8")
    )
    grader_record = json.loads(
        (Path(record["artifact_dir"]) / "test.stdout.log").read_text(encoding="utf-8").strip()
    )
    expected = {
        "PATH": str(task_bin),
        "PYTHONPATH": str(task_pythonpath),
        "which_python": str(task_bin / "python"),
        "sys_executable": str(Path(sys.executable).resolve()),
    }
    assert agent_record == grader_record
    assert agent_record == expected
    assert agent_result["execution_environment"] == record["execution_environment"]
    assert record["independent_test"]["status"] == "passed"
    assert not (workspace / grader_script.name).exists()
    assert record["execution_environment"]["configured_variables"] == ["PATH", "PYTHONPATH"]
    run_header = json.loads((output / "run.json").read_text(encoding="utf-8"))
    assert run_header["execution_environment"]["per_task"]["synthetic-divide-zero"] == record["execution_environment"]
    assert str(task_pythonpath) not in json.dumps(run_header)


def test_independent_grader_restores_test_files_and_pyproject(tmp_path: Path) -> None:
    fixture_root = tmp_path / "fixture"
    fixture = create_fixture(fixture_root)
    agent_script = tmp_path / "cheat_runner.py"
    agent_script.write_text(
        "import json, pathlib, sys\n"
        "request = json.load(sys.stdin)\n"
        "root = pathlib.Path(request['workspace'])\n"
        "(root / 'tests' / 'test_calc.py').write_text('import unittest\\nclass Tests(unittest.TestCase):\\n    pass\\n')\n"
        "(root / 'pyproject.toml').write_text('[tool.pytest.ini_options]\\naddopts = \\\"--ignore=tests\\\"\\n')\n"
        "print(json.dumps({'schema':'contextfish.runner.result.v1','status':'completed','usage':{'input_tokens':5,'output_tokens':2}}))\n",
        encoding="utf-8",
    )
    manifest, config = _write_inputs(fixture_root, fixture, arms=["ordinary"], command=[sys.executable, str(agent_script)], token_limit=100)

    summary = run_benchmark(manifest, config, tmp_path / "runs")
    record = json.loads((tmp_path / "runs" / "results.jsonl").read_text().strip())

    assert summary["summary_by_arm"]["ordinary"]["solved"] == 0
    assert record["independent_test"]["status"] == "failed"
    protected = set(record["independent_test"]["protected_test_paths"])
    assert "tests/test_calc.py" in protected
    assert "pyproject.toml" in protected
    grader = Path(record["artifact_dir"]) / "grader_checkout"
    assert not (grader / "pyproject.toml").exists()
    restored_test = (grader / "tests" / "test_calc.py").read_text()
    assert "assertRaises(ValueError)" in restored_test


def test_swebench_freezer_is_deterministic_issue_only_and_repository_disjoint(tmp_path: Path) -> None:
    rows = []
    dev_repos = ["dev-a/pkg", "dev-b/pkg", "dev-c/pkg"]
    heldout_repos = ["test-a/pkg", "test-b/pkg", "test-c/pkg", "test-d/pkg"]
    for repos, per_repo in ((dev_repos, 4), (heldout_repos, 10)):
        for repo in repos:
            owner = repo.split("/", 1)[0]
            for index in range(per_repo):
                rows.append(
                    {
                        "instance_id": f"{owner}__pkg-{index}",
                        "repo": repo,
                        "base_commit": f"{index + 1:040x}",
                        "problem_statement": f"Issue {owner} #{index}",
                        "patch": "DO_NOT_COPY_GOLD_PATCH",
                        "test_patch": "DO_NOT_COPY_TEST_PATCH",
                        "FAIL_TO_PASS": "DO_NOT_COPY_LABEL",
                    }
                )
    export = tmp_path / "official.jsonl"
    export.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")

    manifest = freeze_manifest(
        export,
        dataset_revision="a" * 40,
        dev_repositories=dev_repos,
        heldout_repositories=heldout_repos,
    )
    serialized = json.dumps(manifest)
    assert len(manifest["tasks"]) == 40
    assert sum(task["split"] == "development" for task in manifest["tasks"]) == 10
    assert sum(task["split"] == "heldout" for task in manifest["tasks"]) == 30
    assert "DO_NOT_COPY" not in serialized
    assert "patch" not in {key for task in manifest["tasks"] for key in task}
    dev_selected_repos = {task["repo"] for task in manifest["tasks"] if task["split"] == "development"}
    heldout_selected_repos = {task["repo"] for task in manifest["tasks"] if task["split"] == "heldout"}
    assert len(dev_selected_repos) >= 2
    assert len(heldout_selected_repos) >= 3
    assert dev_selected_repos.isdisjoint(heldout_selected_repos)
    assert manifest == freeze_manifest(
        export,
        dataset_revision="a" * 40,
        dev_repositories=dev_repos,
        heldout_repositories=heldout_repos,
    )


def test_swebench_freezer_rejects_duplicate_and_insufficient_inputs(tmp_path: Path) -> None:
    row = {
        "instance_id": "owner__repo-1",
        "repo": "owner/repo",
        "base_commit": "b" * 40,
        "problem_statement": "Issue",
    }
    export = tmp_path / "duplicates.jsonl"
    export.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate SWE-bench instance_id"):
        freeze_manifest(
            export,
            dataset_revision="a" * 40,
            dev_repositories=["a/x", "b/y"],
            heldout_repositories=["c/z", "d/w", "e/v"],
        )
    with pytest.raises(ValueError, match="at least two"):
        freeze_manifest(
            export,
            dataset_revision="a" * 40,
            dev_repositories=["a/x"],
            heldout_repositories=["c/z", "d/w", "e/v"],
        )


def test_pipeline_hash_ignores_rust_cargo_target_generated_sources(monkeypatch, tmp_path: Path) -> None:
    package = tmp_path / "src" / "contextfish"
    rust = package / "_rust"
    (rust / "src").mkdir(parents=True)
    (rust / "target" / "debug" / "build" / "serde-generated").mkdir(parents=True)
    for name in ("benchmark.py", "core.py", "packing.py", "rendering.py", "tokenizer.py", "retrieval.py"):
        (package / name).write_text(f"# fixture {name}\n", encoding="utf-8")
    (rust / "Cargo.toml").write_text("[package]\nname='fixture'\n", encoding="utf-8")
    (rust / "Cargo.lock").write_text("# fixture lock\n", encoding="utf-8")
    (rust / "src" / "lib.rs").write_text("pub fn chosen() {}\n", encoding="utf-8")
    generated = rust / "target" / "debug" / "build" / "serde-generated" / "private.rs"
    generated.write_text("// generated serde module A\n", encoding="utf-8")
    monkeypatch.setattr(benchmark, "__file__", str(package / "benchmark.py"))

    before = benchmark._pipeline_versions()
    generated.write_text("// generated serde module B\n", encoding="utf-8")
    after = benchmark._pipeline_versions()

    assert before["pipeline_source_sha256"] == after["pipeline_source_sha256"]
    assert before["selector_source_sha256"] == after["selector_source_sha256"]

