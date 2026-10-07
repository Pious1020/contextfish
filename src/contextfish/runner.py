"""Coding-agent adapters and independent test execution for Contextfish runs.

The external adapter is intentionally a small JSON-over-stdin protocol.  It
keeps commands as argv arrays and never asks a shell to interpret configuration
strings.  The Codex adapter uses ``codex exec --json`` and retains the raw JSONL
stream while also summing every completed-turn usage record.
"""

from __future__ import annotations

import json
import hashlib
import os
import signal
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Mapping, Sequence


RUNNER_RESULT_SCHEMA = "contextfish.runner.result.v1"
_USAGE_COUNTERS = (
    "input_tokens",
    "cached_input_tokens",
    "output_tokens",
    "reasoning_tokens",
    "total_tokens",
)
_ALLOWED_ENVIRONMENT_KEYS = {"PATH", "PYTHONPATH"}


def validate_allow_login_shell(config: Mapping[str, Any], *, label: str = "runner") -> bool | None:
    """Validate the optional Codex login-shell policy in a runner config."""

    if "allow_login_shell" not in config:
        return None
    value = config["allow_login_shell"]
    if not isinstance(value, bool):
        raise ValueError(f"{label} allow_login_shell must be a boolean")
    return value


def normalize_environment(value: Any, *, label: str = "environment") -> dict[str, str]:
    """Validate an allowlisted PATH/PYTHONPATH override object.

    Values use the platform path-list separator. Every component must be an
    absolute, non-empty path so the same pinned toolchain can be applied to
    both the coding agent and independent grader without shell expansion.
    """

    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object containing only PATH and PYTHONPATH")
    normalized: dict[str, str] = {}
    for name, raw in value.items():
        if name not in _ALLOWED_ENVIRONMENT_KEYS:
            raise ValueError(f"{label} may only override PATH and PYTHONPATH")
        if not isinstance(raw, str) or not raw or "\x00" in raw:
            raise ValueError(f"{label}.{name} must be a non-empty path-list string")
        entries = raw.split(os.pathsep)
        if any(not entry for entry in entries):
            raise ValueError(f"{label}.{name} cannot contain empty path components")
        if any(not Path(entry).is_absolute() for entry in entries):
            raise ValueError(f"{label}.{name} path components must be absolute")
        normalized[name] = raw
    return normalized


def merge_environments(*values: Any) -> dict[str, str]:
    """Combine validated environment layers, with later layers overriding."""

    merged: dict[str, str] = {}
    for index, value in enumerate(values):
        merged.update(normalize_environment(value, label=f"environment layer {index + 1}"))
    return merged


def child_environment(overrides: Mapping[str, str] | None = None) -> dict[str, str]:
    """Snapshot the parent environment and apply validated pinned overrides."""

    normalized = normalize_environment(overrides)
    environment = os.environ.copy()
    environment.update(normalized)
    return environment


def environment_provenance(overrides: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Describe configured overrides without persisting their raw values."""

    normalized = normalize_environment(overrides)
    serialized = json.dumps(normalized, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {
        "configured_variables": sorted(normalized),
        "overrides_sha256": hashlib.sha256(serialized).hexdigest(),
    }


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _as_text(value: str | bytes | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def _int_counter(value: Any) -> int | None:
    # bool is an int subclass, but is not a meaningful token count.
    if isinstance(value, bool):
        return None
    if isinstance(value, int) and value >= 0:
        return value
    return None


def parse_codex_jsonl(stdout: str) -> dict[str, Any]:
    """Extract all completed-turn usage from a Codex ``--json`` stream.

    Raw event lines are kept in the adjacent runner log.  ``input_tokens`` is
    aggregated as reported by Codex; cached input is retained as a subset and
    is not added to input a second time.
    """

    completed: list[dict[str, Any]] = []
    malformed_lines = 0
    event_count = 0
    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            malformed_lines += 1
            continue
        if not isinstance(event, Mapping):
            malformed_lines += 1
            continue
        event_count += 1
        if event.get("type") != "turn.completed":
            continue
        usage = event.get("usage")
        if not isinstance(usage, Mapping):
            turn = event.get("turn")
            usage = turn.get("usage") if isinstance(turn, Mapping) else None
        if not isinstance(usage, Mapping):
            usage = {}
        row: dict[str, Any] = {"raw": dict(usage)}
        for key in _USAGE_COUNTERS:
            parsed = _int_counter(usage.get(key))
            if parsed is not None:
                row[key] = parsed
        completed.append(row)

    totals: dict[str, int] = {}
    for key in _USAGE_COUNTERS:
        values = [row[key] for row in completed if key in row]
        if values:
            totals[key] = sum(values)
    if "input_tokens" in totals and "cached_input_tokens" in totals:
        # This is an informational derived field.  Providers may report input
        # as uncached-only; raw per-turn values are kept so that ambiguity is
        # visible instead of silently changing the provider's accounting.
        totals["uncached_input_tokens_if_input_includes_cache"] = max(
            0, totals["input_tokens"] - totals["cached_input_tokens"]
        )
    return {
        "source": "codex_jsonl",
        "event_count": event_count,
        "malformed_line_count": malformed_lines,
        "turn_completed_count": len(completed),
        "completed_turns": completed,
        "totals": totals,
    }


def _requested_limits(config: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "wall_time_seconds": config.get("wall_time_seconds"),
        "total_token_limit": config.get("total_token_limit"),
        "max_turns": config.get("max_turns"),
    }


def _codex_command(config: Mapping[str, Any], workspace: Path) -> list[str]:
    allow_login_shell = validate_allow_login_shell(config)
    binary = config.get("codex_binary", config.get("binary", "codex"))
    if not isinstance(binary, str) or not binary:
        raise ValueError("Codex runner requires a non-empty codex_binary")
    resolved = shutil.which(binary)
    if resolved is None and (Path(binary).is_absolute() or os.sep in binary):
        if Path(binary).is_file():
            resolved = str(Path(binary).resolve())
    if resolved is None:
        raise FileNotFoundError(f"Codex executable not found: {binary}")

    argv = [
        resolved,
        "--ask-for-approval",
        str(config.get("ask_for_approval", "never")),
        "--sandbox",
        str(config.get("sandbox", "workspace-write")),
        "exec",
        "--json",
        "--ephemeral",
        "--ignore-user-config",
        "--ignore-rules",
        "--cd",
        str(workspace),
    ]
    model = config.get("model")
    if model:
        argv.extend(["--model", str(model)])
    effort = config.get("reasoning_effort")
    if effort:
        # Codex currently exposes reasoning effort as a config override.
        argv.extend(["--config", f'model_reasoning_effort="{effort}"'])
    if allow_login_shell is not None:
        argv.extend(["--config", f"allow_login_shell={str(allow_login_shell).lower()}"])
    argv.append("-")
    return argv


def _run_subprocess(
    argv: Sequence[str],
    *,
    cwd: Path,
    input_text: str,
    timeout_seconds: float,
    process_environment: Mapping[str, str] | None = None,
) -> tuple[int | None, str, str, bool, float]:
    started = time.monotonic()
    process: subprocess.Popen[str] | None = None
    try:
        process = subprocess.Popen(
            list(argv),
            cwd=cwd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            start_new_session=(os.name == "posix"),
            env=None if process_environment is None else dict(process_environment),
        )
        try:
            stdout, stderr = process.communicate(
                input=input_text,
                timeout=timeout_seconds if timeout_seconds > 0 else None,
            )
            completed_code = process.returncode
            timed_out = False
        except subprocess.TimeoutExpired:
            # Kill descendants as well as the configured process; agents can
            # leave test/build children behind when the wall clock expires.
            try:
                if os.name == "posix":
                    os.killpg(process.pid, signal.SIGKILL)
                else:
                    process.kill()
            except ProcessLookupError:
                pass
            stdout, stderr = process.communicate()
            completed_code = process.returncode
            timed_out = True
        return (
            completed_code,
            stdout,
            stderr,
            timed_out,
            time.monotonic() - started,
        )
    except FileNotFoundError as exc:
        return (127, "", str(exc), False, time.monotonic() - started)
    except OSError as exc:
        return (126, "", str(exc), False, time.monotonic() - started)


def run_agent(
    request: Mapping[str, Any],
    config: Mapping[str, Any],
    workspace: str | Path,
    artifact_dir: str | Path,
    *,
    process_environment: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Run one configured agent and preserve its raw streams and usage.

    ``request`` is the exact JSON supplied to the external adapter.  For
    Codex, ``request['prompt']`` is sent as stdin using Codex's documented ``-``
    prompt form, so large context packs do not enter the process argument list.
    """

    validate_allow_login_shell(config)
    workspace_path = Path(workspace).resolve()
    artifact_path = Path(artifact_dir).resolve()
    artifact_path.mkdir(parents=True, exist_ok=True)
    environment_overrides = normalize_environment(config.get("environment"))
    child_env = (
        child_environment(environment_overrides)
        if process_environment is None
        else dict(process_environment)
    )
    adapter = config.get("adapter")
    timeout_value = config.get("wall_time_seconds", 1800)
    try:
        timeout_seconds = float(timeout_value)
    except (TypeError, ValueError) as exc:
        raise ValueError("wall_time_seconds must be a number") from exc
    if timeout_seconds <= 0:
        raise ValueError("wall_time_seconds must be greater than zero")

    if adapter == "external":
        argv = config.get("command")
        if not isinstance(argv, list) or not argv or not all(
            isinstance(arg, str) and arg for arg in argv
        ):
            raise ValueError("external runner requires command as a non-empty argv array")
        command = list(argv)
        payload = json.dumps(dict(request), ensure_ascii=False, sort_keys=True) + "\n"
        enforcement = {
            "wall_time": {
                "requested_seconds": timeout_seconds,
                "enforced": True,
                "method": "subprocess timeout",
            },
            "total_tokens": {
                "requested": config.get("total_token_limit"),
                "enforced": False,
                "reason": "external JSON command has no live provider-usage event contract",
            },
            "turns": {
                "requested": config.get("max_turns"),
                "enforced": False,
                "reason": "external JSON command has no live turn-event contract",
            },
        }
    elif adapter in ("codex", "codex_cli"):
        command = _codex_command(config, workspace_path)
        prompt = request.get("prompt")
        if not isinstance(prompt, str):
            raise ValueError("Codex request must contain prompt as a string")
        payload = prompt
        enforcement = {
            "wall_time": {
                "requested_seconds": timeout_seconds,
                "enforced": True,
                "method": "subprocess timeout",
            },
            "total_tokens": {
                "requested": config.get("total_token_limit"),
                "enforced": False,
                "reason": "Codex CLI exposes completed-turn usage but no hard total-token cap",
            },
            "turns": {
                "requested": config.get("max_turns"),
                "enforced": False,
                "reason": "installed Codex CLI exposes no hard max-turn option",
            },
        }
    else:
        raise ValueError("runner adapter must be 'external' or 'codex'")

    returncode, stdout, stderr, timed_out, elapsed = _run_subprocess(
        command,
        cwd=workspace_path,
        input_text=payload,
        timeout_seconds=timeout_seconds,
        process_environment=child_env,
    )
    _write_text(artifact_path / "runner.stdout.log", stdout)
    _write_text(artifact_path / "runner.stderr.log", stderr)

    result: dict[str, Any] = {
        "adapter": "codex" if adapter in ("codex", "codex_cli") else "external",
        "argv": command,
        "exit_code": returncode,
        "timed_out": timed_out,
        "duration_seconds": round(elapsed, 6),
        "requested_limits": _requested_limits(config),
        "limit_enforcement": enforcement,
        "execution_environment": environment_provenance(environment_overrides),
    }

    if adapter in ("codex", "codex_cli"):
        usage = parse_codex_jsonl(stdout)
        result["usage"] = usage
        result["status"] = "timeout" if timed_out else ("completed" if returncode == 0 else "failed")
        result["raw_event_log"] = "runner.stdout.log"
        result["usage_source"] = "Codex turn.completed JSONL events"
        return result

    result["usage"] = None
    result["raw_result"] = None
    if timed_out:
        result["status"] = "timeout"
        return result
    if returncode != 0:
        result["status"] = "failed"
        return result
    try:
        parsed = json.loads(stdout)
    except json.JSONDecodeError as exc:
        result["status"] = "invalid_output"
        result["parse_error"] = str(exc)
        return result
    if not isinstance(parsed, dict):
        result["status"] = "invalid_output"
        result["parse_error"] = "external command stdout must be one JSON object"
        return result
    result["raw_result"] = parsed
    if parsed.get("schema") not in (None, RUNNER_RESULT_SCHEMA):
        result["status"] = "invalid_output"
        result["parse_error"] = f"unsupported result schema: {parsed.get('schema')}"
        return result
    result["usage"] = parsed.get("usage")
    supplied_status = parsed.get("status")
    if isinstance(supplied_status, str) and supplied_status:
        result["status"] = supplied_status
    else:
        result["status"] = "completed"
    result["usage_source"] = "external runner JSON result"
    return result


def run_tests(
    argv: Sequence[str] | None,
    *,
    cwd: str | Path,
    artifact_dir: str | Path,
    timeout_seconds: float = 600,
    process_environment: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Run independent manifest tests using the exact argv and child env."""

    if argv is None:
        return {"status": "not_configured", "command": None, "exit_code": None}
    if not argv or not all(isinstance(item, str) and item for item in argv):
        raise ValueError("test_command must be a non-empty argv array")
    code, stdout, stderr, timed_out, elapsed = _run_subprocess(
        argv,
        cwd=Path(cwd),
        input_text="",
        timeout_seconds=float(timeout_seconds),
        process_environment=process_environment,
    )
    artifact_path = Path(artifact_dir)
    _write_text(artifact_path / "test.stdout.log", stdout)
    _write_text(artifact_path / "test.stderr.log", stderr)
    return {
        "status": "timeout" if timed_out else ("passed" if code == 0 else "failed"),
        "command": list(argv),
        "exit_code": code,
        "timed_out": timed_out,
        "timeout_seconds": float(timeout_seconds),
        "duration_seconds": round(elapsed, 6),
        "stdout_log": "test.stdout.log",
        "stderr_log": "test.stderr.log",
    }


def collect_patch(
    workspace: str | Path,
    base_commit: str,
    output_path: str | Path,
) -> dict[str, Any]:
    """Capture the complete working-tree patch against the frozen base.

    Intent-to-add makes untracked non-ignored files appear in the diff.  The
    operation takes place only after the agent exits and before tests run.
    """

    root = Path(workspace)
    add = subprocess.run(
        ["git", "add", "-N", "--", "."],
        cwd=root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if add.returncode != 0:
        return {"status": "error", "error": add.stderr.strip(), "path": None}
    diff = subprocess.run(
        ["git", "diff", "--binary", "--no-ext-diff", base_commit, "--"],
        cwd=root,
        capture_output=True,
        check=False,
    )
    if diff.returncode != 0:
        return {
            "status": "error",
            "error": diff.stderr.decode("utf-8", errors="replace").strip(),
            "path": None,
        }
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(diff.stdout)
    return {
        "status": "captured",
        "path": str(path),
        "bytes": len(diff.stdout),
        "changed": bool(diff.stdout),
    }


def normalize_usage(raw_usage: Any, prices: Any = None) -> dict[str, Any]:
    """Return common non-overlapping usage totals while preserving raw data."""

    if not isinstance(raw_usage, Mapping):
        return {"raw": raw_usage, "input_tokens": None, "output_tokens": None, "total_tokens": None}

    if raw_usage.get("source") == "codex_jsonl":
        totals = raw_usage.get("totals", {})
        if not isinstance(totals, Mapping):
            totals = {}
        input_tokens = _int_counter(totals.get("input_tokens"))
        output_tokens = _int_counter(totals.get("output_tokens"))
        total = input_tokens + output_tokens if input_tokens is not None and output_tokens is not None else None
        normalized = {
            "raw": dict(raw_usage),
            "input_tokens": input_tokens,
            "cached_input_tokens": _int_counter(totals.get("cached_input_tokens")),
            "output_tokens": output_tokens,
            "total_tokens": total,
        }
    else:
        input_tokens = _int_counter(raw_usage.get("input_tokens"))
        output_tokens = _int_counter(raw_usage.get("output_tokens"))
        reported_total = _int_counter(raw_usage.get("total_tokens"))
        total = reported_total
        if total is None and input_tokens is not None and output_tokens is not None:
            total = input_tokens + output_tokens
        normalized = {
            "raw": dict(raw_usage),
            "input_tokens": input_tokens,
            "cached_input_tokens": _int_counter(raw_usage.get("cached_input_tokens")),
            "output_tokens": output_tokens,
            "total_tokens": total,
        }

    if isinstance(prices, Mapping):
        input_rate = prices.get("input_per_1m_tokens", prices.get("input_per_million_tokens"))
        cached_rate = prices.get("cached_input_per_1m_tokens", prices.get("cached_input_per_million_tokens"))
        output_rate = prices.get("output_per_1m_tokens", prices.get("output_per_million_tokens"))
        if (
            isinstance(input_rate, (int, float))
            and not isinstance(input_rate, bool)
            and isinstance(output_rate, (int, float))
            and not isinstance(output_rate, bool)
            and normalized["input_tokens"] is not None
            and normalized["output_tokens"] is not None
        ):
            cached = normalized["cached_input_tokens"] or 0
            if isinstance(cached_rate, (int, float)) and not isinstance(cached_rate, bool):
                uncached = max(0, normalized["input_tokens"] - cached)
                cost = (uncached * float(input_rate) + cached * float(cached_rate)) / 1_000_000
            else:
                cost = (normalized["input_tokens"] * float(input_rate)) / 1_000_000
            cost += (normalized["output_tokens"] * float(output_rate)) / 1_000_000
            normalized["estimated_cost_usd"] = round(cost, 10)
            normalized["price_basis"] = "runner_config.prices"
    return normalized


def observe_limits(
    agent_result: Mapping[str, Any], normalized_usage: Mapping[str, Any], config: Mapping[str, Any]
) -> dict[str, Any]:
    """Compare observed usage with requested ceilings without implying enforcement."""

    observations: dict[str, Any] = {}
    token_limit = config.get("total_token_limit")
    observed_tokens = normalized_usage.get("total_tokens")
    if isinstance(token_limit, int) and not isinstance(token_limit, bool):
        observations["total_tokens"] = {
            "requested": token_limit,
            "observed": observed_tokens,
            "exceeded": observed_tokens > token_limit if isinstance(observed_tokens, int) else None,
            "enforced": bool(
                agent_result.get("limit_enforcement", {}).get("total_tokens", {}).get("enforced")
            ),
        }

    turn_limit = config.get("max_turns")
    usage = agent_result.get("usage")
    turn_count = usage.get("turn_completed_count") if isinstance(usage, Mapping) else None
    if isinstance(turn_limit, int) and not isinstance(turn_limit, bool):
        observations["turns"] = {
            "requested": turn_limit,
            "observed_completed_turns": turn_count if isinstance(turn_count, int) else None,
            "exceeded": turn_count > turn_limit if isinstance(turn_count, int) else None,
            "enforced": bool(agent_result.get("limit_enforcement", {}).get("turns", {}).get("enforced")),
        }

    wall_limit = config.get("wall_time_seconds")
    duration = agent_result.get("duration_seconds")
    if isinstance(wall_limit, (int, float)) and not isinstance(wall_limit, bool):
        observations["wall_time"] = {
            "requested_seconds": float(wall_limit),
            "observed_seconds": duration if isinstance(duration, (int, float)) else None,
            "exceeded": bool(agent_result.get("timed_out"))
            or (duration > wall_limit if isinstance(duration, (int, float)) else None),
            "enforced": bool(agent_result.get("limit_enforcement", {}).get("wall_time", {}).get("enforced")),
        }
    return observations

