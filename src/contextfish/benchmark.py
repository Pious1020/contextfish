"""Frozen coding-task benchmark orchestration.

Every arm starts from a fresh archive of the manifest's exact source commit.
The agent sees a new one-commit repository with no upstream refs or history.
Patches are then applied to another fresh snapshot for independent testing.
"""

from __future__ import annotations

import hashlib
from importlib.metadata import PackageNotFoundError, version
import io
import json
import os
import re
import statistics
import shutil
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, Sequence

from . import __version__, runner
from .evaluation import EVALUATORS


MANIFEST_SCHEMA = "contextfish.bench.v1"
CONFIG_SCHEMA = "contextfish.runner.v1"
RUN_SCHEMA = "contextfish.bench.run.v1"
_ARM_ALIASES = {"A": "ordinary", "B": "greedy", "C": "beam"}
_ALLOWED_ARMS = {"ordinary", "rank", "greedy", "beam", "stockfish", "chess-material", "stockfish-blind"}
_SELECTORS = _ALLOWED_ARMS - {"ordinary"}
_EVALUATOR_ARMS = {f"{selector}-{evaluator}": (selector, evaluator)
                   for selector in _SELECTORS
                   for evaluator in EVALUATORS if evaluator != "baseline"}
_GLOBAL_ARMS = {f"{selector}-{evaluator}-global": (selector, evaluator)
                for selector in _SELECTORS for evaluator in EVALUATORS}
_ALLOWED_ARMS.update(_EVALUATOR_ARMS)
_ALLOWED_ARMS.update(_GLOBAL_ARMS)
_TEST_PATH_PARTS = {"test", "tests", "spec", "specs"}
_TEST_CONFIG_NAMES = {
    "conftest.py",
    "pytest.ini",
    "tox.ini",
    "noxfile.py",
    "unittest.cfg",
    "pyproject.toml",
    "setup.cfg",
    "setup.py",
    "pytest_plugins.py",
}


def _read_json(path: Path, what: str) -> tuple[dict[str, Any], bytes]:
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise ValueError(f"cannot read {what} at {path}: {exc}") from exc
    try:
        decoded = json.loads(data)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{what} is not valid UTF-8 JSON: {path}") from exc
    if not isinstance(decoded, dict):
        raise ValueError(f"{what} must be a JSON object")
    return decoded, data


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _slug(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "-", value).strip("-.")
    return cleaned[:80] or "task"


def _git(repo: Path, args: Sequence[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    try:
        completed = subprocess.run(
            ["git", "-C", str(repo), *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except FileNotFoundError as exc:
        raise RuntimeError("Git is required to prepare benchmark checkouts") from exc
    if check and completed.returncode != 0:
        raise ValueError(completed.stderr.strip() or f"git {' '.join(args)} failed")
    return completed


def _git_output(repo: Path, args: Sequence[str]) -> str:
    return _git(repo, args).stdout.strip()


def _normalize_argv(value: Any, label: str, *, optional: bool = False) -> list[str] | None:
    if value is None and optional:
        return None
    if not isinstance(value, list) or not value or not all(
        isinstance(part, str) and part for part in value
    ):
        raise ValueError(f"{label} must be a non-empty array of strings")
    return list(value)


def _expand_task_test_argv(argv: Sequence[str] | None, manifest_dir: Path) -> list[str] | None:
    if argv is None:
        return None
    replacements = {
        "{bench_dir}": str(Path(__file__).resolve().parents[2] / "bench"),
        "{manifest_dir}": str(manifest_dir.resolve()),
    }
    return [
        next((part.replace(placeholder, path) for placeholder, path in replacements.items() if placeholder in part), part)
        for part in argv
    ]


def _resolve_repo_locator(task: Mapping[str, Any], manifest_dir: Path) -> str:
    locator = task.get("repo_path", task.get("repo", task.get("git_url")))
    if not isinstance(locator, str) or not locator:
        raise ValueError(f"task {task.get('id')} requires repo_path, repo, or git_url")
    # Existing paths are local repositories.  Relative paths are relative to
    # the frozen manifest, not to the user's current working directory.
    candidate = Path(locator).expanduser()
    if not candidate.is_absolute():
        candidate = (manifest_dir / candidate).resolve()
    if candidate.exists():
        if not candidate.is_dir():
            raise ValueError(f"task {task.get('id')} repo path is not a directory: {candidate}")
        return str(candidate)
    # A non-existing local path is usually a typo.  URLs and scp-style Git
    # remotes are passed to Git as one argv item, never through a shell.
    if "://" in locator or re.match(r"^[^/@:]+@[^:]+:.+$", locator):
        return locator
    raise ValueError(f"task {task.get('id')} repository does not exist: {candidate}")


def _read_task_text(task: Mapping[str, Any], manifest_dir: Path) -> tuple[str, str | None]:
    task_value = task.get("task")
    task_file = task.get("task_file")
    if isinstance(task_value, str) and task_value.strip():
        if task_file is not None:
            raise ValueError(f"task {task.get('id')} must set task or task_file, not both")
        return task_value, None
    if isinstance(task_file, str) and task_file:
        path = Path(task_file).expanduser()
        if not path.is_absolute():
            path = (manifest_dir / path).resolve()
        try:
            return path.read_text(encoding="utf-8"), _sha256(path.read_bytes())
        except OSError as exc:
            raise ValueError(f"cannot read task_file for {task.get('id')}: {exc}") from exc
    raise ValueError(f"task {task.get('id')} requires non-empty task or task_file")


def _read_diagnostics(task: Mapping[str, Any], manifest_dir: Path) -> str:
    diagnostic = task.get("diagnostics", "")
    diagnostic_file = task.get("diagnostics_file")
    if diagnostic_file is not None:
        if diagnostic:
            raise ValueError(f"task {task.get('id')} cannot set diagnostics and diagnostics_file")
        if not isinstance(diagnostic_file, str) or not diagnostic_file:
            raise ValueError(f"task {task.get('id')} diagnostics_file must be a path")
        path = Path(diagnostic_file).expanduser()
        if not path.is_absolute():
            path = (manifest_dir / path).resolve()
        try:
            diagnostic = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise ValueError(f"cannot read diagnostics for {task.get('id')}: {exc}") from exc
    if not isinstance(diagnostic, str):
        raise ValueError(f"task {task.get('id')} diagnostics must be text")
    return diagnostic


def _validate_inputs(
    manifest: Mapping[str, Any], config: Mapping[str, Any], manifest_dir: Path
) -> tuple[list[dict[str, Any]], list[str], int, dict[str, Any]]:
    if manifest.get("schema") != MANIFEST_SCHEMA:
        raise ValueError(f"manifest schema must be {MANIFEST_SCHEMA!r}")
    if config.get("schema") != CONFIG_SCHEMA:
        raise ValueError(f"runner config schema must be {CONFIG_SCHEMA!r}")
    tasks = manifest.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        raise ValueError("manifest tasks must be a non-empty array")

    normalized_tasks: list[dict[str, Any]] = []
    seen: set[str] = set()
    for task in tasks:
        if not isinstance(task, dict):
            raise ValueError("each manifest task must be an object")
        task_id = task.get("id")
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError("every task requires a non-empty string id")
        if task_id in seen:
            raise ValueError(f"duplicate task id: {task_id}")
        seen.add(task_id)
        base_commit = task.get("base_commit")
        if not isinstance(base_commit, str) or not re.fullmatch(r"[0-9a-fA-F]{40}|[0-9a-fA-F]{64}", base_commit):
            raise ValueError(f"task {task_id} base_commit must be a full 40- or 64-character Git ID")
        task_text, task_file_sha = _read_task_text(task, manifest_dir)
        diagnostics = _read_diagnostics(task, manifest_dir)
        test_argv = _expand_task_test_argv(
            _normalize_argv(task.get("test_command"), f"task {task_id} test_command", optional=True),
            manifest_dir,
        )
        split = task.get("split", "unspecified")
        if not isinstance(split, str):
            raise ValueError(f"task {task_id} split must be a string")
        protected = task.get("protected_test_paths", [])
        if not isinstance(protected, list) or not all(isinstance(item, str) for item in protected):
            raise ValueError(f"task {task_id} protected_test_paths must be an array of strings")
        environment = runner.normalize_environment(
            task.get("environment"), label=f"task {task_id} environment"
        )
        normalized_tasks.append(
            {
                "id": task_id,
                "source_locator": _resolve_repo_locator(task, manifest_dir),
                "base_commit": base_commit.lower(),
                "task": task_text,
                "task_file_sha256": task_file_sha,
                "diagnostics": diagnostics,
                "split": split,
                "test_command": test_argv,
                "protected_test_paths": list(protected),
                "test_timeout_seconds": task.get("test_timeout_seconds"),
                "environment": environment,
                "pins": task.get("pins", []),
            }
        )

    arms_value = config.get("arms", ["ordinary", "greedy", "beam"])
    if not isinstance(arms_value, list) or not arms_value:
        raise ValueError("runner arms must be a non-empty array")
    arms: list[str] = []
    for arm in arms_value:
        if not isinstance(arm, str):
            raise ValueError("each runner arm must be a string")
        resolved = _ARM_ALIASES.get(arm, arm.lower())
        if resolved not in _ALLOWED_ARMS:
            raise ValueError(f"unsupported benchmark arm {arm!r}; use one of {', '.join(sorted(_ALLOWED_ARMS))}")
        if resolved in arms:
            raise ValueError(f"duplicate benchmark arm {resolved!r}")
        arms.append(resolved)
    attempts = config.get("attempts", 1)
    if isinstance(attempts, bool) or not isinstance(attempts, int) or attempts < 1:
        raise ValueError("runner attempts must be a positive integer")
    adapter = config.get("adapter")
    if adapter not in ("external", "codex", "codex_cli"):
        raise ValueError("runner adapter must be 'external' or 'codex'")
    runner.validate_allow_login_shell(config, label="runner")
    if adapter == "external":
        _normalize_argv(config.get("command"), "external runner command")
    if not isinstance(config.get("wall_time_seconds", 1800), (int, float)):
        raise ValueError("wall_time_seconds must be numeric")
    if float(config.get("wall_time_seconds", 1800)) <= 0:
        raise ValueError("wall_time_seconds must be greater than zero")
    pack_budget = config.get("pack_budget", 8000)
    if isinstance(pack_budget, bool) or not isinstance(pack_budget, int) or pack_budget < 1:
        raise ValueError("pack_budget must be a positive integer")
    if config.get("evaluator", "baseline") not in EVALUATORS:
        raise ValueError("runner evaluator is unknown")
    if config.get("retriever", "baseline") not in {"baseline", "bm25-global"}:
        raise ValueError("runner retriever is unknown")
    for key in ("total_token_limit", "max_turns"):
        value = config.get(key)
        if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
            raise ValueError(f"runner {key} must be a positive integer when configured")
    environment = runner.normalize_environment(config.get("environment"), label="runner environment")
    return normalized_tasks, arms, attempts, {
        **dict(config),
        "pack_budget": pack_budget,
        "environment": environment,
    }


def _safe_source_label(locator: str) -> str:
    if "://" in locator:
        # Avoid embedding possible username/password credentials in reports.
        locator = re.sub(r"(?<=://)[^/@]+@", "", locator)
        locator = locator.split("?", 1)[0]
    return locator


def _prepare_source(locator: str, cache_dir: Path, task_id: str, base_commit: str) -> dict[str, Any]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    clone_path = cache_dir / hashlib.sha256(locator.encode()).hexdigest()[:24]
    if not clone_path.is_dir():
        command = ["git", "clone", "--quiet", "--no-checkout", "--", locator, str(clone_path)]
        completed = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if completed.returncode != 0:
            raise ValueError(f"cannot clone task {task_id} repository: {completed.stderr.strip()}")

    # The full source clone is only a temporary preparation cache.  Agents
    # receive git-archive snapshots below, which contain no upstream refs or
    # history and cannot reveal later fixes through Git commands.
    exists = _git(clone_path, ["cat-file", "-e", f"{base_commit}^{{commit}}"], check=False)
    if exists.returncode != 0 and _git(clone_path, ["remote", "get-url", "origin"], check=False).returncode == 0:
        _git(clone_path, ["fetch", "--quiet", "origin", base_commit], check=False)
        exists = _git(clone_path, ["cat-file", "-e", f"{base_commit}^{{commit}}"], check=False)
    if exists.returncode != 0:
        raise ValueError(f"task {task_id} base commit is not available in its repository")
    resolved = _git_output(clone_path, ["rev-parse", "--verify", f"{base_commit}^{{commit}}"])
    if resolved.lower() != base_commit.lower():
        raise ValueError(f"task {task_id} base_commit did not resolve to the exact frozen Git ID")
    tree = _git_output(clone_path, ["rev-parse", f"{base_commit}^{{tree}}"])
    return {
        "cache_path": clone_path,
        "source_commit": resolved,
        "source_tree": tree,
        "source_label": _safe_source_label(locator),
    }


def _archive_members(base_repo: Path, base_commit: str) -> list[tuple[tarfile.TarInfo, bytes | None]]:
    completed = subprocess.run(
        ["git", "-C", str(base_repo), "archive", "--format=tar", base_commit],
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        raise ValueError(f"cannot archive frozen base commit: {completed.stderr.decode(errors='replace').strip()}")
    with tarfile.open(fileobj=io.BytesIO(completed.stdout), mode="r:") as archive:
        # Copy member metadata and contents to memory before the archive closes.
        members: list[tuple[tarfile.TarInfo, bytes | None]] = []
        for member in archive.getmembers():
            buffer = None
            if member.isfile():
                source = archive.extractfile(member)
                if source is None:
                    raise ValueError(f"cannot read archived file {member.name}")
                buffer = source.read()
            members.append((member, buffer))
    # The tuple representation keeps this helper's archive payload detached
    # from tarfile's closed reader.
    return members


def _safe_archive_path(root: Path, name: str) -> Path:
    if "\x00" in name or name.startswith("/"):
        raise ValueError(f"unsafe path in source archive: {name!r}")
    parts = [part for part in PurePosixPath(name).parts if part not in ("", ".")]
    if any(part == ".." for part in parts):
        raise ValueError(f"unsafe path in source archive: {name!r}")
    destination = root.joinpath(*parts)
    try:
        destination.resolve(strict=False).relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(f"source archive path escapes checkout: {name!r}") from exc
    return destination


def _extract_archive(base_repo: Path, base_commit: str, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=False)
    members = _archive_members(base_repo, base_commit)
    root_resolved = destination.resolve()
    for member, content in members:
        path = _safe_archive_path(destination, member.name)
        parent = path.parent
        parent.mkdir(parents=True, exist_ok=True)
        # Git archives may contain legitimate symlinks, but no later file may
        # be extracted through one.  That also prevents archive path escapes.
        current = parent
        while current != destination and current != current.parent:
            if current.is_symlink():
                raise ValueError(f"source archive descends through symlink: {member.name!r}")
            current = current.parent
        if member.isdir():
            if path.is_symlink():
                raise ValueError(f"duplicate or unsafe source archive entry: {member.name!r}")
            path.mkdir(parents=True, exist_ok=True)
            os.chmod(path, member.mode & 0o777)
        elif member.isfile():
            if content is None:
                raise ValueError(f"missing file content in archive: {member.name!r}")
            if path.exists() or path.is_symlink():
                raise ValueError(f"duplicate or unsafe source archive entry: {member.name!r}")
            path.write_bytes(content)
            os.chmod(path, member.mode & 0o777)
        elif member.issym():
            link = member.linkname
            if os.path.isabs(link):
                raise ValueError(f"absolute symlink in source archive: {member.name!r}")
            if path.exists() or path.is_symlink():
                raise ValueError(f"duplicate or unsafe source archive entry: {member.name!r}")
            resolved_link = Path(os.path.normpath(str(path.parent / link)))
            try:
                resolved_link.resolve(strict=False).relative_to(root_resolved)
            except ValueError as exc:
                raise ValueError(f"symlink escapes source archive: {member.name!r}") from exc
            os.symlink(link, path)
        else:
            raise ValueError(f"unsupported archive entry type for {member.name!r}")


def _init_snapshot(source: Mapping[str, Any], destination: Path) -> dict[str, str]:
    _extract_archive(Path(source["cache_path"]), source["source_commit"], destination)
    _git(destination, ["init", "--quiet"])
    _git(destination, ["add", "--all", "--force"])
    env = os.environ.copy()
    fixed_date = "2000-01-01T00:00:00+00:00"
    env.update(
        {
            "GIT_AUTHOR_NAME": "Contextfish Runner",
            "GIT_AUTHOR_EMAIL": "contextfish-runner@example.invalid",
            "GIT_COMMITTER_NAME": "Contextfish Runner",
            "GIT_COMMITTER_EMAIL": "contextfish-runner@example.invalid",
            "GIT_AUTHOR_DATE": fixed_date,
            "GIT_COMMITTER_DATE": fixed_date,
        }
    )
    commit = subprocess.run(
        [
            "git",
            "-C",
            str(destination),
            "-c",
            "core.hooksPath=/dev/null",
            "-c",
            "commit.gpgSign=false",
            "commit",
            "--quiet",
            "--no-gpg-sign",
            "--allow-empty",
            "-m",
            "Contextfish isolated source snapshot",
        ],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if commit.returncode != 0:
        raise ValueError(f"cannot create isolated Git snapshot: {commit.stderr.strip()}")
    snapshot_commit = _git_output(destination, ["rev-parse", "HEAD"])
    snapshot_tree = _git_output(destination, ["rev-parse", "HEAD^{tree}"])
    if _git_output(destination, ["remote"]):
        raise RuntimeError("isolated snapshot unexpectedly has a Git remote")
    if _git_output(destination, ["status", "--porcelain"]):
        raise RuntimeError("isolated snapshot was not clean after initialization")
    return {"snapshot_commit": snapshot_commit, "snapshot_tree": snapshot_tree}


def _compose_prompt(task_text: str, diagnostics: str, arm: str, pack_text: str | None) -> str:
    sections = [
        "Implement the requested change in the current repository checkout. Inspect and edit the source as needed. Do not commit changes.",
        "Task:\n" + task_text.strip(),
    ]
    if diagnostics.strip():
        sections.append("Observed diagnostics:\n" + diagnostics.strip())
    if pack_text is not None:
        # The renderer's output is inserted byte-for-byte (after UTF-8 text
        # encoding), so the actual selected source block is the initial input.
        sections.append("Contextfish initial source pack:\n\n" + pack_text)
    return "\n\n".join(sections)


def _call_pack(
    workspace: Path,
    task: Mapping[str, Any],
    config: Mapping[str, Any],
    arm: str,
) -> dict[str, Any]:
    from .packing import pack  # lazy: ordinary baseline does not require packing

    pins = task.get("pins", [])
    if not isinstance(pins, list) or not all(isinstance(item, str) for item in pins):
        raise ValueError(f"task {task['id']} pins must be an array of paths")
    selector, evaluator = _GLOBAL_ARMS.get(arm, _EVALUATOR_ARMS.get(arm, (arm, config.get("evaluator", "baseline"))))
    retriever = "bm25-global" if arm in _GLOBAL_ARMS else config.get("retriever", "baseline")
    args: dict[str, Any] = {
        "repo": str(workspace),
        "task": str(task["task"]),
        "budget": int(config["pack_budget"]),
        "selector": selector,
        "diagnostics": str(task.get("diagnostics", "")),
        "tokenizer_profile": config.get("tokenizer_profile"),
    }
    if evaluator != "baseline":
        args["evaluator"] = evaluator
    if retriever != "baseline":
        args["retriever"] = retriever
    if pins:
        args["pins"] = list(pins)
    if "selector_limits" in config:
        if not isinstance(config["selector_limits"], dict):
            raise ValueError("runner selector_limits must be a JSON object")
        args["limits"] = config["selector_limits"]
    output = pack(**args)
    if not isinstance(output, dict) or not isinstance(output.get("text"), str):
        raise ValueError("packing.pack must return an object with a text field")
    if isinstance(output.get("tokens"), bool) or not isinstance(output.get("tokens"), int):
        raise ValueError("packing.pack must return an integer tokens field")
    return output


def _is_test_path(path: str) -> bool:
    pure = PurePosixPath(path)
    if pure.name in _TEST_CONFIG_NAMES:
        return True
    if any(part.lower() in _TEST_PATH_PARTS for part in pure.parts):
        return True
    name = pure.name.lower()
    return name.startswith("test_") or name.endswith("_test.py") or name.endswith("_tests.py")


def _command_referenced_paths(argv: Sequence[str] | None, root: Path) -> set[str]:
    protected: set[str] = set()
    if not argv:
        return protected
    for arg in argv:
        value = arg.split("::", 1)[0]
        if not value or value.startswith("-") or "=" in value:
            continue
        candidate = Path(value)
        if candidate.is_absolute():
            continue
        normalized = PurePosixPath(value.replace("\\", "/"))
        if ".." in normalized.parts:
            continue
        if (root / Path(*normalized.parts)).exists() and ("/" in value or value.endswith(".py")):
            protected.add(normalized.as_posix())
    return protected


def _changed_paths(repo: Path) -> tuple[set[str], set[str]]:
    tracked = _git(repo, ["diff", "--name-only", "-z", "HEAD", "--"]).stdout
    untracked = _git(repo, ["ls-files", "--others", "--exclude-standard", "-z"]).stdout
    return ({item for item in tracked.split("\x00") if item}, {item for item in untracked.split("\x00") if item})


def _protect_tests_from_patch(
    grader: Path,
    test_command: Sequence[str] | None,
    explicitly_protected: Sequence[str],
) -> list[str]:
    changed_tracked, changed_untracked = _changed_paths(grader)
    baseline_tracked = set(_git(grader, ["ls-tree", "-r", "--name-only", "HEAD"]).stdout.splitlines())
    protected_exact: set[str] = set()
    protected_dirs: set[str] = set()
    explicit_paths = set(explicitly_protected) | _command_referenced_paths(test_command, grader)
    for path in explicit_paths:
        normalized = PurePosixPath(path.replace("\\", "/")).as_posix().strip("/")
        if normalized in baseline_tracked:
            protected_exact.add(normalized)
        elif any(item.startswith(normalized + "/") for item in baseline_tracked) or (grader / normalized).is_dir():
            protected_dirs.add(normalized)
        else:
            protected_exact.add(normalized)
    protected_exact.update(
        path for path in changed_tracked | changed_untracked if _is_test_path(path)
    )
    restore = sorted(path for path in protected_exact if path in baseline_tracked)
    for directory in protected_dirs:
        restore.extend(
            path for path in baseline_tracked if path.startswith(directory + "/")
        )
    restore = sorted(set(restore))
    if restore:
        _git(grader, ["restore", "--source=HEAD", "--worktree", "--", *restore])
    changed_paths = changed_tracked | changed_untracked
    remove = sorted(
        path
        for path in changed_paths
        if path not in baseline_tracked
        and (path in protected_exact or any(path.startswith(directory + "/") for directory in protected_dirs))
    )
    for rel in remove:
        path = grader / rel
        if path.is_symlink() or path.is_file():
            path.unlink(missing_ok=True)
    return sorted(protected_exact | protected_dirs | set(restore) | set(remove))


def _apply_and_test(
    source: Mapping[str, Any],
    task: Mapping[str, Any],
    patch_path: Path,
    artifact_dir: Path,
    process_environment: Mapping[str, str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    test_command = task.get("test_command")
    if not test_command:
        return (
            {"status": "not_run", "reason": "task has no test_command", "checkout": None},
            runner.run_tests(None, cwd=artifact_dir, artifact_dir=artifact_dir),
        )
    grader = artifact_dir / "grader_checkout"
    snapshot = _init_snapshot(source, grader)
    patch_bytes = patch_path.read_bytes() if patch_path.exists() else b""
    if patch_bytes:
        check = subprocess.run(
            ["git", "-C", str(grader), "apply", "--check", "--whitespace=nowarn", str(patch_path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if check.returncode != 0:
            apply_result = {
                "status": "apply_failed",
                "error": check.stderr.strip(),
                "checkout": snapshot,
            }
            test_result = {
                "status": "not_run",
                "reason": "agent patch did not apply to a fresh frozen-base checkout",
                "command": list(test_command),
                "exit_code": None,
            }
            return apply_result, test_result
        applied = subprocess.run(
            ["git", "-C", str(grader), "apply", "--whitespace=nowarn", str(patch_path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if applied.returncode != 0:
            return (
                {"status": "apply_failed", "error": applied.stderr.strip(), "checkout": snapshot},
                {"status": "not_run", "reason": "patch application failed", "command": list(test_command), "exit_code": None},
            )
    protected_paths = _protect_tests_from_patch(
        grader,
        test_command,
        task.get("protected_test_paths", []),
    )
    timeout = task.get("test_timeout_seconds")
    if timeout is None:
        timeout = 600
    test_result = runner.run_tests(
        test_command,
        cwd=grader,
        artifact_dir=artifact_dir,
        timeout_seconds=float(timeout),
        process_environment=process_environment,
    )
    test_result["checkout"] = snapshot
    test_result["protected_test_paths"] = protected_paths
    test_result["patch_applied"] = bool(patch_bytes)
    return ({"status": "applied", "checkout": snapshot}, test_result)


def _expanded_config(config: Mapping[str, Any], config_path: Path) -> dict[str, Any]:
    expanded = dict(config)
    command = expanded.get("command")
    if isinstance(command, list):
        bench_dir = Path(__file__).resolve().parents[2] / "bench"
        replacements = {
            "{bench_dir}": str(bench_dir),
            "{config_dir}": str(config_path.parent.resolve()),
        }
        expanded["command"] = [
            next((arg.replace(key, value) for key, value in replacements.items() if key in arg), arg)
            for arg in command
        ]
    return expanded


def _save_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


def _component_hash(paths: Sequence[Path]) -> str:
    digest = hashlib.sha256()
    root = Path(__file__).resolve().parent
    for path in sorted(paths, key=lambda item: item.as_posix()):
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _pipeline_versions() -> dict[str, Any]:
    package = Path(__file__).resolve().parent
    rust_dir = package / "_rust"
    rust_sources = sorted(
        path for path in rust_dir.rglob("*.rs")
        if "target" not in path.relative_to(rust_dir).parts
    )
    pipeline = [
        *sorted(package.glob("*.py")),
        rust_dir / "Cargo.toml",
        rust_dir / "Cargo.lock",
        *rust_sources,
    ]
    parser_packages = {}
    for name in ("tree-sitter", "tree-sitter-c", "tree-sitter-cpp"):
        try:
            parser_packages[name] = version(name)
        except PackageNotFoundError:
            parser_packages[name] = None
    return {
        "contextfish_version": __version__,
        "pack_api_schema": "contextfish.pack.v1",
        "scorer_name": "transparent lexical and bundle objective",
        "parser_packages": parser_packages,
        "pipeline_source_sha256": _component_hash(pipeline),
        "retrieval_scorer_source_sha256": _component_hash([package / "retrieval.py"]),
        "selector_source_sha256": _component_hash(
            [package / "core.py", rust_dir / "Cargo.toml", rust_dir / "Cargo.lock", *rust_sources]
        ),
        "packer_source_sha256": _component_hash(
            [package / "packing.py", package / "rendering.py", package / "tokenizer.py"]
        ),
    }


def _codex_version(config: Mapping[str, Any]) -> str | None:
    binary = config.get("codex_binary", config.get("binary", "codex"))
    if not isinstance(binary, str) or not binary:
        return None
    executable = shutil.which(binary)
    if executable is None and Path(binary).is_file():
        executable = str(Path(binary).resolve())
    if executable is None:
        return None
    try:
        result = subprocess.run(
            [executable, "--version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    return (result.stdout or result.stderr).strip() or None


def _attempt(
    *,
    task: Mapping[str, Any],
    source: Mapping[str, Any],
    arm: str,
    attempt_number: int,
    arm_order: int,
    config: Mapping[str, Any],
    pipeline_versions: Mapping[str, Any],
    output_root: Path,
) -> dict[str, Any]:
    attempt_started = time.monotonic()
    task_dir = output_root / "attempts" / _slug(str(task["id"])) / f"attempt-{attempt_number:03d}"
    artifact_dir = task_dir / f"{arm_order:02d}-{arm}"
    artifact_dir.mkdir(parents=True, exist_ok=False)
    workspace = artifact_dir / "workspace"
    snapshot = _init_snapshot(source, workspace)
    if snapshot["snapshot_tree"] != source["source_tree"]:
        raise RuntimeError("isolated checkout tree differs from the frozen manifest base commit")

    pack_value: dict[str, Any] | None = None
    pack_text: str | None = None
    if arm != "ordinary":
        pack_value = _call_pack(workspace, task, config, arm)
        pack_text = pack_value["text"]
        (artifact_dir / "pack.md").write_text(pack_text, encoding="utf-8")
        _save_json(artifact_dir / "pack.json", pack_value)

    prompt = _compose_prompt(str(task["task"]), str(task.get("diagnostics", "")), arm, pack_text)
    (artifact_dir / "prompt.md").write_text(prompt, encoding="utf-8")
    request = {
        "schema": "contextfish.runner.request.v1",
        "task_id": task["id"],
        "base_commit": task["base_commit"],
        "attempt": attempt_number,
        "arm": arm,
        "task": task["task"],
        "diagnostics": task.get("diagnostics", ""),
        "workspace": str(workspace),
        "prompt": prompt,
        "initial_context": pack_text or "",
        "pack": (
            {
                "schema": pack_value.get("schema"),
                "tokens": pack_value.get("tokens"),
                "tokenizer": pack_value.get("tokenizer"),
                "stats": pack_value.get("stats"),
                "warnings": pack_value.get("warnings", []),
            }
            if pack_value is not None
            else None
        ),
        "requested_limits": {
            "wall_time_seconds": config.get("wall_time_seconds", 1800),
            "total_token_limit": config.get("total_token_limit"),
            "max_turns": config.get("max_turns"),
        },
    }
    _save_json(artifact_dir / "request.json", request)
    environment_overrides = runner.merge_environments(
        config.get("environment"), task.get("environment")
    )
    process_environment = runner.child_environment(environment_overrides)
    agent_config = {**dict(config), "environment": environment_overrides}
    agent_result = runner.run_agent(
        request,
        agent_config,
        workspace,
        artifact_dir,
        process_environment=process_environment,
    )
    _save_json(artifact_dir / "agent.json", agent_result)
    patch_path = artifact_dir / "patch.diff"
    patch_result = runner.collect_patch(workspace, snapshot["snapshot_commit"], patch_path)
    apply_result, test_result = _apply_and_test(
        source,
        task,
        patch_path,
        artifact_dir,
        process_environment=process_environment,
    )
    normalized_usage = runner.normalize_usage(agent_result.get("usage"), config.get("prices"))
    record = {
        "task_id": task["id"],
        "split": task["split"],
        "base_commit": source["source_commit"],
        "base_tree": source["source_tree"],
        "arm": arm,
        "attempt": attempt_number,
        "arm_order": arm_order,
        "execution_environment": runner.environment_provenance(environment_overrides),
        "workspace_snapshot": snapshot,
        "agent": agent_result,
        "usage": normalized_usage,
        "implementation": dict(pipeline_versions),
        "limit_observations": runner.observe_limits(agent_result, normalized_usage, config),
        "pack": (
            {
                "path": "pack.md",
                "json_path": "pack.json",
                "text_sha256": _sha256(pack_text.encode("utf-8")),
                "tokens": pack_value.get("tokens"),
                "selector": arm,
                "implementation": dict(pipeline_versions),
                "metadata": {
                    key: pack_value.get(key)
                    for key in ("schema", "tokenizer", "stats", "score", "warnings", "candidate_problem_sha256", "candidate_pool_sha256", "evaluator", "scorer", "retrieval_policy")
                    if key in pack_value
                },
            }
            if pack_value is not None
            else None
        ),
        "patch": patch_result,
        "independent_apply": apply_result,
        "independent_test": test_result,
        "solved": bool(patch_result.get("changed"))
        and apply_result.get("status") == "applied"
        and test_result.get("status") == "passed",
        "artifact_dir": str(artifact_dir),
        "elapsed_seconds": round(time.monotonic() - attempt_started, 6),
    }
    _save_json(artifact_dir / "record.json", record)
    return record


def _failed_attempt(
    *,
    task: Mapping[str, Any],
    source: Mapping[str, Any],
    arm: str,
    attempt_number: int,
    arm_order: int,
    config: Mapping[str, Any],
    pipeline_versions: Mapping[str, Any],
    output_root: Path,
    error: Exception,
) -> dict[str, Any]:
    """Persist an orchestration failure as an attempt and continue the sweep."""

    artifact_dir = (
        output_root
        / "attempts"
        / _slug(str(task["id"]))
        / f"attempt-{attempt_number:03d}"
        / f"{arm_order:02d}-{arm}"
    )
    artifact_dir.mkdir(parents=True, exist_ok=True)
    agent_path = artifact_dir / "agent.json"
    if agent_path.is_file():
        try:
            agent_result = json.loads(agent_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            agent_result = None
    else:
        agent_result = None
    if not isinstance(agent_result, dict):
        agent_result = {"status": "not_started", "adapter": config.get("adapter")}
    normalized_usage = runner.normalize_usage(agent_result.get("usage"), config.get("prices"))
    pack_path = artifact_dir / "pack.md"
    pack_meta = None
    if pack_path.is_file():
        raw_pack = pack_path.read_bytes()
        pack_meta = {
            "path": "pack.md",
            "text_sha256": _sha256(raw_pack),
            "selector": arm,
            "implementation": dict(pipeline_versions),
        }
    patch_path = artifact_dir / "patch.diff"
    patch_bytes = patch_path.read_bytes() if patch_path.is_file() else b""
    record = {
        "task_id": task["id"],
        "split": task["split"],
        "base_commit": source["source_commit"],
        "base_tree": source["source_tree"],
        "arm": arm,
        "attempt": attempt_number,
        "arm_order": arm_order,
        "implementation": dict(pipeline_versions),
        "status": "infrastructure_error",
        "error": {"type": type(error).__name__, "message": str(error)},
        "agent": agent_result,
        "usage": normalized_usage,
        "limit_observations": runner.observe_limits(agent_result, normalized_usage, config),
        "pack": pack_meta,
        "patch": {
            "status": "captured" if patch_path.is_file() else "not_captured",
            "path": "patch.diff" if patch_path.is_file() else None,
            "bytes": len(patch_bytes),
            "changed": bool(patch_bytes),
        },
        "independent_apply": {"status": "not_run", "reason": "attempt infrastructure failed"},
        "independent_test": {"status": "not_run", "reason": "attempt infrastructure failed"},
        "solved": False,
        "artifact_dir": str(artifact_dir),
    }
    _save_json(artifact_dir / "infrastructure_error.json", record["error"])
    _save_json(artifact_dir / "record.json", record)
    return record


def _summarize(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for record in records:
        groups.setdefault(str(record["arm"]), []).append(record)
    summary: dict[str, Any] = {}
    for arm, rows in sorted(groups.items()):
        usage_rows = [row.get("usage", {}) for row in rows]
        inputs = [row.get("input_tokens") for row in usage_rows if isinstance(row.get("input_tokens"), int)]
        cached_inputs = [row.get("cached_input_tokens") for row in usage_rows if isinstance(row.get("cached_input_tokens"), int)]
        outputs = [row.get("output_tokens") for row in usage_rows if isinstance(row.get("output_tokens"), int)]
        totals = [row.get("total_tokens") for row in usage_rows if isinstance(row.get("total_tokens"), int)]
        costs = [row.get("estimated_cost_usd") for row in usage_rows if isinstance(row.get("estimated_cost_usd"), (int, float))]
        elapsed = [row.get("elapsed_seconds") for row in rows if isinstance(row.get("elapsed_seconds"), (int, float))]
        input_complete = len(inputs) == len(rows)
        output_complete = len(outputs) == len(rows)
        total_complete = len(totals) == len(rows)
        cost_complete = len(costs) == len(rows)
        limit_records = [row.get("limit_observations", {}) for row in rows]
        summary[arm] = {
            "attempts": len(rows),
            "solved": sum(1 for row in rows if row.get("solved")),
            "test_failures": sum(1 for row in rows if row.get("independent_test", {}).get("status") == "failed"),
            "timeouts": sum(1 for row in rows if row.get("agent", {}).get("timed_out")),
            "input_tokens_sum": sum(inputs) if input_complete else None,
            "input_tokens_sum_observed": sum(inputs) if inputs else None,
            "input_tokens_complete": input_complete,
            "cached_input_tokens_sum_observed": sum(cached_inputs) if cached_inputs else None,
            "output_tokens_sum": sum(outputs) if output_complete else None,
            "output_tokens_sum_observed": sum(outputs) if outputs else None,
            "output_tokens_complete": output_complete,
            "total_tokens_sum": sum(totals) if total_complete else None,
            "total_tokens_sum_observed": sum(totals) if totals else None,
            "total_tokens_complete": total_complete,
            "estimated_cost_usd_sum": round(sum(costs), 10) if cost_complete else None,
            "estimated_cost_usd_sum_observed": round(sum(costs), 10) if costs else None,
            "cost_complete": cost_complete,
            "usage_observed_attempts": sum(
                1 for row in usage_rows if row.get("input_tokens") is not None or row.get("output_tokens") is not None
            ),
            "usage_missing_attempts": sum(
                1 for row in usage_rows if row.get("input_tokens") is None and row.get("output_tokens") is None
            ),
            "median_attempt_elapsed_seconds": round(statistics.median(elapsed), 6) if elapsed else None,
            "token_limit_exceeded_attempts": sum(
                1 for entry in limit_records if entry.get("total_tokens", {}).get("exceeded") is True
            ),
            "turn_limit_exceeded_attempts": sum(
                1 for entry in limit_records if entry.get("turns", {}).get("exceeded") is True
            ),
        }
    return summary


def run_benchmark(
    manifest_path: str | Path,
    runner_config_path: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Run a frozen manifest with the configured external or Codex adapter.

    The function never starts a run implicitly.  Calling it with a Codex
    configuration can consume model usage; it executes exactly the tasks and
    arms named in the supplied inputs.
    """

    manifest_file = Path(manifest_path).expanduser().resolve()
    config_file = Path(runner_config_path).expanduser().resolve()
    output_root = Path(output_dir).expanduser().resolve()
    manifest, manifest_bytes = _read_json(manifest_file, "benchmark manifest")
    config, config_bytes = _read_json(config_file, "runner config")
    tasks, arms, attempts, validated_config = _validate_inputs(manifest, config, manifest_file.parent)
    if manifest.get("grading", {}).get("type") == "official_swebench_harness_required" and any(
        task.get("test_command") is None for task in tasks
    ):
        raise ValueError("issue-only SWE-bench roster requires independent test commands backed by the official harness before any coding agents can run")
    if output_root.exists() and any(output_root.iterdir()):
        raise ValueError(f"output directory must be empty: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)

    started = time.monotonic()
    source_summaries: dict[str, dict[str, Any]] = {}
    records: list[dict[str, Any]] = []
    expanded_config = _expanded_config(validated_config, config_file)
    pipeline_versions = _pipeline_versions()
    cli_version = (
        _codex_version(expanded_config)
        if expanded_config.get("adapter") in ("codex", "codex_cli")
        else expanded_config.get("runner_version")
    )
    # Do not write raw runner configuration: argv/env may contain credentials.
    run_header = {
        "schema": RUN_SCHEMA,
        "manifest_sha256": _sha256(manifest_bytes),
        "runner_config_sha256": _sha256(config_bytes),
        "manifest_path": str(manifest_file),
        "runner_config_path": str(config_file),
        "task_ids": [task["id"] for task in tasks],
        "arms": arms,
        "attempts_per_task": attempts,
        "requested_limits": {
            "wall_time_seconds": expanded_config.get("wall_time_seconds", 1800),
            "total_token_limit": expanded_config.get("total_token_limit"),
            "max_turns": expanded_config.get("max_turns"),
        },
        "runner": {
            "adapter": expanded_config.get("adapter"),
            "model": expanded_config.get("model"),
            "reasoning_effort": expanded_config.get("reasoning_effort"),
            "cli_version": cli_version,
            "external_command_sha256": (
                _sha256(json.dumps(expanded_config.get("command"), ensure_ascii=False).encode("utf-8"))
                if expanded_config.get("adapter") == "external"
                else None
            ),
        },
        "execution_environment": {
            "policy": "task PATH/PYTHONPATH overrides runner-config values; one child-environment snapshot is shared by agent and independent grader",
            "runner_config": runner.environment_provenance(expanded_config.get("environment")),
            "per_task": {
                task["id"]: runner.environment_provenance(
                    runner.merge_environments(
                        expanded_config.get("environment"), task.get("environment")
                    )
                )
                for task in tasks
            },
        },
        "implementation": pipeline_versions,
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with tempfile.TemporaryDirectory(prefix="contextfish-source-cache-") as temp_name:
        cache_dir = Path(temp_name)
        prepared_sources: dict[str, dict[str, Any]] = {}
        for task in tasks:
            source = _prepare_source(
                task["source_locator"], cache_dir, task["id"], task["base_commit"]
            )
            prepared_sources[task["id"]] = source
            source_summaries[task["id"]] = {
                "source": source["source_label"],
                "base_commit": source["source_commit"],
                "base_tree": source["source_tree"],
                "split": task["split"],
                "task_file_sha256": task["task_file_sha256"],
            }
        # Cache/validate every source and base commit before any agent is run.
        _save_json(output_root / "run.json", {**run_header, "status": "running"})
        for task_index, task in enumerate(tasks):
            source = prepared_sources[task["id"]]
            for attempt_index in range(attempts):
                arm_sequence = arms[attempt_index % len(arms) :] + arms[: attempt_index % len(arms)]
                # Offset across tasks too, so the first arm does not always
                # get the same position when the task order is frozen.
                if arms:
                    offset = task_index % len(arms)
                    arm_sequence = arm_sequence[offset:] + arm_sequence[:offset]
                for arm_order, arm in enumerate(arm_sequence, start=1):
                    try:
                        record = _attempt(
                            task=task,
                            source=source,
                            arm=arm,
                            attempt_number=attempt_index + 1,
                            arm_order=arm_order,
                            config=expanded_config,
                            pipeline_versions=pipeline_versions,
                            output_root=output_root,
                        )
                    except Exception as exc:
                        record = _failed_attempt(
                            task=task,
                            source=source,
                            arm=arm,
                            attempt_number=attempt_index + 1,
                            arm_order=arm_order,
                            config=expanded_config,
                            pipeline_versions=pipeline_versions,
                            output_root=output_root,
                            error=exc,
                        )
                    records.append(record)
                    with (output_root / "results.jsonl").open("a", encoding="utf-8") as result_file:
                        result_file.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")

    elapsed = round(time.monotonic() - started, 6)
    result = {
        **run_header,
        "status": "complete",
        "sources": source_summaries,
        "attempt_count": len(records),
        "summary_by_arm": _summarize(records),
        "elapsed_seconds": elapsed,
        "results_file": "results.jsonl",
        "infrastructure_failure_count": sum(
            1 for record in records if record.get("status") == "infrastructure_error"
        ),
        "observed_total_token_limit_exceeded_count": sum(
            1
            for record in records
            if record.get("limit_observations", {}).get("total_tokens", {}).get("exceeded") is True
        ),
        "observed_turn_limit_exceeded_count": sum(
            1
            for record in records
            if record.get("limit_observations", {}).get("turns", {}).get("exceeded") is True
        ),
    }
    if result["infrastructure_failure_count"]:
        result["warnings"] = [
            f"{result['infrastructure_failure_count']} attempts encountered infrastructure errors; see results.jsonl"
        ]
    _save_json(output_root / "summary.json", result)
    return result

