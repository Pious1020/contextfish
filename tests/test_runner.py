from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

import contextfish.runner as runner_module
from contextfish.runner import (
    environment_provenance,
    merge_environments,
    normalize_environment,
    validate_allow_login_shell,
    _codex_command,
    collect_patch,
    normalize_usage,
    parse_codex_jsonl,
    run_agent,
    run_tests,
)


def test_runner_environment_is_allowlisted_and_requires_absolute_path_lists(tmp_path: Path) -> None:
    config_environment = {"PATH": str(tmp_path), "PYTHONPATH": str(tmp_path)}
    task_environment = {"PYTHONPATH": str(tmp_path / "task-specific")}
    (tmp_path / "task-specific").mkdir()

    assert normalize_environment(config_environment) == config_environment
    assert merge_environments(config_environment, task_environment) == {
        "PATH": str(tmp_path),
        "PYTHONPATH": str(tmp_path / "task-specific"),
    }
    assert environment_provenance(config_environment)["configured_variables"] == ["PATH", "PYTHONPATH"]

    for invalid in (
        {"HOME": str(tmp_path)},
        {"PATH": "relative/bin"},
        {"PATH": "~/toolchain/bin"},
        {"PATH": f"{tmp_path}{os.pathsep}"},
    ):
        with pytest.raises(ValueError):
            normalize_environment(invalid)


def test_codex_login_shell_override_is_validated_and_added_without_launching(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner_module.shutil, "which", lambda binary: "/usr/bin/codex")

    assert validate_allow_login_shell({}) is None
    assert validate_allow_login_shell({"allow_login_shell": False}) is False
    argv = _codex_command(
        {"codex_binary": "codex", "allow_login_shell": False}, tmp_path
    )
    assert argv[argv.index("--config") + 1] == "allow_login_shell=false"

    for invalid in (None, "false", 0):
        with pytest.raises(ValueError, match="allow_login_shell must be a boolean"):
            validate_allow_login_shell({"allow_login_shell": invalid})


def test_parse_codex_usage_sums_every_completed_turn_including_cache() -> None:
    stream = "\n".join(
        [
            json.dumps({"type": "thread.started", "thread_id": "t1"}),
            json.dumps(
                {
                    "type": "turn.completed",
                    "usage": {"input_tokens": 120, "cached_input_tokens": 80, "output_tokens": 12},
                }
            ),
            json.dumps(
                {
                    "type": "turn.completed",
                    "usage": {"input_tokens": 40, "cached_input_tokens": 5, "output_tokens": 9, "reasoning_tokens": 4},
                }
            ),
        ]
    )

    parsed = parse_codex_jsonl(stream)
    assert parsed["turn_completed_count"] == 2
    assert parsed["totals"] == {
        "input_tokens": 160,
        "cached_input_tokens": 85,
        "output_tokens": 21,
        "reasoning_tokens": 4,
        "uncached_input_tokens_if_input_includes_cache": 75,
    }
    normalized = normalize_usage(parsed)
    assert normalized["input_tokens"] == 160
    assert normalized["cached_input_tokens"] == 85
    assert normalized["output_tokens"] == 21
    assert normalized["total_tokens"] == 181


def test_usage_cost_uses_cached_rate_without_double_counting() -> None:
    usage = normalize_usage(
        {"input_tokens": 100, "cached_input_tokens": 60, "output_tokens": 20},
        {"input_per_1m_tokens": 2, "cached_input_per_1m_tokens": 0.5, "output_per_1m_tokens": 8},
    )
    assert usage["total_tokens"] == 120
    assert usage["estimated_cost_usd"] == 0.00027


def test_external_adapter_passes_one_json_request_and_preserves_result(tmp_path: Path) -> None:
    script = tmp_path / "write result.py"
    script.write_text(
        "import json, pathlib, sys\n"
        "request = json.load(sys.stdin)\n"
        "pathlib.Path(request['workspace'], 'observed.json').write_text(json.dumps(request))\n"
        "print(json.dumps({'schema':'contextfish.runner.result.v1','status':'completed','usage':{'input_tokens':7,'cached_input_tokens':2,'output_tokens':3}}))\n",
        encoding="utf-8",
    )
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    artifact = tmp_path / "artifacts"
    pack_text = "## src/example.py:1-2\nvalue = 1\n"
    request = {
        "schema": "contextfish.runner.request.v1",
        "prompt": "Task text\n\n" + pack_text,
        "initial_context": pack_text,
        "workspace": str(workspace),
    }
    config = {
        "adapter": "external",
        "command": [sys.executable, str(script)],
        "wall_time_seconds": 10,
        "total_token_limit": 50,
        "max_turns": 2,
    }

    result = run_agent(request, config, workspace, artifact)

    assert result["status"] == "completed"
    assert result["limit_enforcement"]["total_tokens"]["enforced"] is False
    assert result["limit_enforcement"]["turns"]["enforced"] is False
    assert result["raw_result"]["usage"]["cached_input_tokens"] == 2
    observed = json.loads((workspace / "observed.json").read_text(encoding="utf-8"))
    assert observed["initial_context"] == pack_text
    assert (artifact / "runner.stdout.log").exists()
    assert (artifact / "runner.stderr.log").exists()


def test_independent_test_argv_and_patch_capture_include_untracked(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    import subprocess

    subprocess.run(["git", "init", "--quiet", str(repo)], check=True)
    (repo / "tracked.py").write_text("before = True\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "--all"], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "--quiet", "-m", "base"],
        check=True,
    )
    base = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    (repo / "tracked.py").write_text("after = True\n", encoding="utf-8")
    (repo / "new.py").write_text("new_value = 2\n", encoding="utf-8")

    patch_path = tmp_path / "patch.diff"
    result = collect_patch(repo, base, patch_path)
    test_dir = tmp_path / "test-artifacts"
    test_result = run_tests([sys.executable, "-c", "print('independent')"], cwd=repo, artifact_dir=test_dir, timeout_seconds=5)

    patch = patch_path.read_text(encoding="utf-8")
    assert result["changed"] is True
    assert "tracked.py" in patch and "new.py" in patch
    assert test_result["status"] == "passed"
    assert (test_dir / "test.stdout.log").read_text(encoding="utf-8").strip() == "independent"
