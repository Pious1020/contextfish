#!/usr/bin/env python3
"""Build and verify a hash manifest for completed broad-eval attempt evidence.

The generator includes an attempt only when its arm directory contains a
regular ``record.json``. It hashes evidence files as opaque bytes; in
particular, it never parses or prints ``patch.diff``. Workspaces and grader
checkouts are retained and represented by directory presence plus tree IDs
already recorded in ``record.json``. Their contents are deliberately not
recursively hashed because those trees are large.

Live-corpus generation is guarded by ``--allow-live-corpus-scan``. Synthetic
tests call :func:`build_manifest` directly with temporary roots.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import stat
import sys
from typing import Any, Iterable

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUN_ROOT = REPO_ROOT / "runs/broad-eval"
SCHEMA = "contextfish.broad-eval-final-artifact-manifest.v1"

CORE_ARTIFACTS = (
    ("attempt_record", "record.json"),
    ("task_request", "request.json"),
    ("rendered_prompt", "prompt.md"),
    ("opaque_agent_patch", "patch.diff"),
    ("agent_metadata", "agent.json"),
    ("agent_runner_stdout", "runner.stdout.log"),
    ("agent_runner_stderr", "runner.stderr.log"),
)
PACK_ARTIFACTS = ("pack.json", "pack.md")
WORKSPACE_NAME = "workspace"
GRADER_CHECKOUT_NAME = "grader_checkout"
INDEX_CACHE_RELATIVE = Path("workspace/.git/contextfish/index-v1.json")
TREE_ARCHIVE_NAME = "workspace-grader.tar.gz"
TREE_ARCHIVE_MANIFEST_NAME = "workspace-grader.manifest.json"
TREE_ARCHIVE_SCHEMA = "contextfish.broad-eval-compacted-trees.v1"


def _sha256_file(path: Path) -> str:
    """Hash bytes only; never decode or display file contents."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _regular_file_status(path: Path) -> tuple[str, os.stat_result | None]:
    try:
        entry = path.lstat()
    except FileNotFoundError:
        return "missing", None
    if stat.S_ISLNK(entry.st_mode):
        return "unsafe_symlink", entry
    if not stat.S_ISREG(entry.st_mode):
        return "not_regular_file", entry
    return "present", entry


def _directory_status(path: Path) -> tuple[str, os.stat_result | None]:
    try:
        entry = path.lstat()
    except FileNotFoundError:
        return "missing", None
    if stat.S_ISLNK(entry.st_mode):
        return "unsafe_symlink", entry
    if not stat.S_ISDIR(entry.st_mode):
        return "not_directory", entry
    return "present", entry


def _artifact_entry(arm: Path, relative: str | Path, role: str) -> dict[str, Any]:
    rel = PurePosixPath(Path(relative).as_posix())
    if rel.is_absolute() or any(part in ("", ".", "..") for part in rel.parts):
        return {"role": role, "path": rel.as_posix(), "status": "unsafe_path"}

    path = arm.joinpath(*rel.parts)
    # Reject symlinked parent directories (notably a replaced workspace).
    current = arm
    for part in rel.parts[:-1]:
        current = current / part
        status, _ = _directory_status(current)
        if status != "present":
            return {"role": role, "path": rel.as_posix(), "status": status}
    status, entry = _regular_file_status(path)
    result: dict[str, Any] = {"role": role, "path": rel.as_posix(), "status": status}
    if status == "present" and entry is not None:
        result["size_bytes"] = entry.st_size
        try:
            result["sha256"] = _sha256_file(path)
        except OSError as exc:
            result["status"] = "unreadable"
            result["error_type"] = type(exc).__name__
    return result


def _record_arm_paths(run_root: Path) -> tuple[list[Path], list[str]]:
    """Find arm markers without walking into their potentially large trees."""
    arms: list[Path] = []
    rejected: list[str] = []
    if not run_root.is_dir():
        return arms, rejected
    for current_text, directory_names, file_names in os.walk(run_root, followlinks=False):
        current = Path(current_text)
        directory_names[:] = sorted(
            name for name in directory_names
            if name not in (WORKSPACE_NAME, GRADER_CHECKOUT_NAME)
            and not (current / name).is_symlink()
        )
        if "record.json" not in file_names:
            continue
        marker = current / "record.json"
        status, _ = _regular_file_status(marker)
        try:
            relative = current.resolve().relative_to(run_root.resolve()).as_posix()
        except ValueError:
            rejected.append(f"{current}:outside_run_root")
            directory_names[:] = []
            continue
        if status == "present":
            arms.append(current)
        else:
            rejected.append(f"{relative}/record.json:{status}")
        # Arm evidence trees are never traversed for discovery.
        directory_names[:] = []
    return sorted(arms), sorted(rejected)


def _load_record(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    try:
        with path.open("r", encoding="utf-8") as stream:
            value = json.load(stream)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        return None, type(exc).__name__
    if not isinstance(value, dict):
        return None, "JSON_not_object"
    return value, None


def _safe_record_log_path(arm: Path, raw: Any, fallback: str) -> tuple[str, str | None]:
    if not isinstance(raw, str) or not raw:
        return fallback, None
    candidate = Path(raw)
    if candidate.is_absolute():
        try:
            candidate = candidate.resolve().relative_to(arm.resolve())
        except (OSError, ValueError):
            return fallback, "absolute_path_outside_arm"
    if candidate.is_absolute() or any(part in ("", ".", "..") for part in candidate.parts):
        return fallback, "unsafe_relative_path"
    return candidate.as_posix(), None


def _record_environment(record: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(record, dict):
        return {"status": "unavailable_record_invalid"}
    environment = record.get("execution_environment")
    if not isinstance(environment, dict):
        return {"status": "not_recorded"}
    variables = environment.get("configured_variables")
    variable_names = sorted(str(name) for name in variables) if isinstance(variables, dict) else []
    return {
        "status": "recorded",
        "metadata_keys": sorted(str(name) for name in environment),
        "configured_variable_names": variable_names,
        "overrides_sha256": environment.get("overrides_sha256")
        if isinstance(environment.get("overrides_sha256"), str) else None,
    }


def _normalized_token_usage(record: dict[str, Any] | None) -> dict[str, Any]:
    """Summarize normalized token counters without treating missing as zero.

    Raw telemetry may contain turn/event counts without recoverable token totals;
    it is recorded as metadata but does not make normalized token usage available.
    """
    fields = ("input_tokens", "cached_input_tokens", "output_tokens", "total_tokens")
    usage = record.get("usage") if isinstance(record, dict) else None
    usage = usage if isinstance(usage, dict) else {}
    values: dict[str, int | None] = {}
    valid_count = 0
    for field in fields:
        value = usage.get(field)
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            values[field] = value
            valid_count += 1
        else:
            values[field] = None

    if valid_count == len(fields):
        status = "available"
        reason = None
    elif valid_count:
        status = "partial"
        reason = "some normalized token counters are unavailable"
    else:
        status = "unavailable"
        reason = "no normalized token counters are available; missing values are not zero"

    raw = usage.get("raw")
    raw = raw if isinstance(raw, dict) else None
    raw_totals = raw.get("totals") if raw and isinstance(raw.get("totals"), dict) else {}
    raw_has_token_totals = any(
        isinstance(value, int) and not isinstance(value, bool) and value >= 0
        for value in raw_totals.values()
    )
    return {
        "status": status,
        "counters": values,
        "reason": reason,
        "raw_telemetry_recorded": raw is not None,
        "raw_token_totals_recorded": raw_has_token_totals,
        "raw_telemetry_source": raw.get("source") if raw and isinstance(raw.get("source"), str) else None,
    }


def _source_tree_summary(arm: Path, record: dict[str, Any] | None) -> dict[str, Any]:
    snapshot = record.get("workspace_snapshot") if isinstance(record, dict) else None
    snapshot = snapshot if isinstance(snapshot, dict) else {}
    base_tree = record.get("base_tree") if isinstance(record, dict) else None
    base_commit = record.get("base_commit") if isinstance(record, dict) else None
    trees = {}
    for name in (WORKSPACE_NAME, GRADER_CHECKOUT_NAME):
        status, _ = _directory_status(arm / name)
        trees[name] = {
            "directory_status": status,
            "recorded_base_commit": base_commit if isinstance(base_commit, str) else None,
            "recorded_base_tree": base_tree if isinstance(base_tree, str) else None,
        }
    trees[WORKSPACE_NAME].update({
        "recorded_snapshot_commit": snapshot.get("snapshot_commit")
        if isinstance(snapshot.get("snapshot_commit"), str) else None,
        "recorded_snapshot_tree": snapshot.get("snapshot_tree")
        if isinstance(snapshot.get("snapshot_tree"), str) else None,
    })
    return trees


def _tree_archive_summary(arm: Path, arm_rel: str) -> dict[str, Any]:
    """Read the compactor's small manifest, never unpack or parse the tarball."""
    archive = arm / TREE_ARCHIVE_NAME
    archive_manifest_path = arm / TREE_ARCHIVE_MANIFEST_NAME
    archive_status, archive_stat = _regular_file_status(archive)
    manifest_status, _ = _regular_file_status(archive_manifest_path)
    if archive_status == "missing" and manifest_status == "missing":
        return {"status": "not_present"}
    if archive_status != "present" or manifest_status != "present":
        return {
            "status": "incomplete_pair",
            "archive_status": archive_status,
            "manifest_status": manifest_status,
        }
    try:
        with archive_manifest_path.open("r", encoding="utf-8") as stream:
            value = json.load(stream)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        return {"status": f"invalid_manifest_{type(exc).__name__}"}
    if not isinstance(value, dict):
        return {"status": "invalid_manifest_not_object"}
    digest = value.get("archive_sha256")
    inventory = value.get("source_inventory")
    roots = value.get("tree_roots")
    if (
        value.get("schema") != TREE_ARCHIVE_SCHEMA
        or value.get("attempt_arm") != arm_rel
        or value.get("archive") != TREE_ARCHIVE_NAME
        or roots != [WORKSPACE_NAME, GRADER_CHECKOUT_NAME]
        or not isinstance(digest, str)
        or len(digest) != 64
        or any(character not in "0123456789abcdef" for character in digest.lower())
        or not isinstance(inventory, list)
    ):
        return {"status": "invalid_manifest_metadata"}
    root_entries = {item.get("path") for item in inventory if isinstance(item, dict)}
    if not {WORKSPACE_NAME, GRADER_CHECKOUT_NAME}.issubset(root_entries):
        return {"status": "invalid_manifest_tree_roots"}
    cache_entry = next(
        (item for item in inventory if isinstance(item, dict) and item.get("path") == INDEX_CACHE_RELATIVE.as_posix()),
        None,
    )
    cache = None
    if isinstance(cache_entry, dict) and cache_entry.get("type") == "file":
        cache = {
            "status": "preserved_in_archive",
            "path_inside_archive": INDEX_CACHE_RELATIVE.as_posix(),
            "sha256": cache_entry.get("sha256") if isinstance(cache_entry.get("sha256"), str) else None,
            "size_bytes": cache_entry.get("size") if isinstance(cache_entry.get("size"), int) else None,
        }
    return {
        "status": "compactor_manifest_valid",
        "archive_path": TREE_ARCHIVE_NAME,
        "archive_manifest_path": TREE_ARCHIVE_MANIFEST_NAME,
        "archive_size_bytes": archive_stat.st_size if archive_stat is not None else None,
        "archive_sha256_recorded": digest,
        "archive_payload_rehashed_by_final_manifest": False,
        "archive_payload_verification": "use compact_attempts.py --restore into a new destination for full digest and member verification",
        "index_cache": cache,
    }


def _arm_manifest(run_root: Path, arm: Path) -> dict[str, Any]:
    arm_rel = arm.resolve().relative_to(run_root.resolve()).as_posix()
    record_path = arm / "record.json"
    record, parse_error = _load_record(record_path)
    artifacts: list[dict[str, Any]] = []
    required_paths: set[str] = set()

    for role, relative in CORE_ARTIFACTS:
        artifacts.append(_artifact_entry(arm, relative, role))
        required_paths.add(relative)

    independent_test = record.get("independent_test") if isinstance(record, dict) else None
    grade_logs: list[tuple[str, str]] = []
    if isinstance(independent_test, dict):
        for field, fallback, role in (
            ("stdout_log", "test.stdout.log", "independent_grade_stdout"),
            ("stderr_log", "test.stderr.log", "independent_grade_stderr"),
        ):
            relative, pointer_error = _safe_record_log_path(arm, independent_test.get(field), fallback)
            if pointer_error:
                artifacts.append({"role": role, "path": relative, "status": "unsafe_recorded_path",
                                  "error": pointer_error})
                required_paths.add(relative)
            else:
                grade_logs.append((role, relative))
                required_paths.add(relative)
    else:
        artifacts.extend([
            {"role": "independent_grade_stdout", "path": "test.stdout.log", "status": "missing_recorded_independent_test"},
            {"role": "independent_grade_stderr", "path": "test.stderr.log", "status": "missing_recorded_independent_test"},
        ])
        required_paths.update(("test.stdout.log", "test.stderr.log"))

    for role, relative in grade_logs:
        artifacts.append(_artifact_entry(arm, relative, role))

    pack_entries = [_artifact_entry(arm, name, "pack_artifact") for name in PACK_ARTIFACTS]
    pack_statuses = [entry["status"] for entry in pack_entries]
    if pack_statuses == ["missing", "missing"]:
        pack_state = "not_applicable"
    elif all(status == "present" for status in pack_statuses):
        pack_state = "present"
        artifacts.extend(pack_entries)
    else:
        pack_state = "incomplete_pair"
        artifacts.extend(pack_entries)

    cache_entry = _artifact_entry(arm, INDEX_CACHE_RELATIVE, "initial_index_cache")
    artifacts.append(cache_entry)

    tree_archive = _tree_archive_summary(arm, arm_rel)
    if tree_archive.get("status") == "compactor_manifest_valid":
        artifacts.append(_artifact_entry(arm, TREE_ARCHIVE_MANIFEST_NAME, "retained_source_tree_archive_manifest"))

    # Capture supplementary top-level logs by name. Contents remain opaque.
    captured = {entry["path"] for entry in artifacts}
    for child in sorted(arm.iterdir(), key=lambda path: path.name):
        if child.name in captured or child.name == "record.json":
            continue
        if not child.name.lower().startswith(("agent", "runner", "test", "grade", "grader")):
            continue
        if child.suffix.lower() not in {".log", ".json", ".txt"}:
            continue
        entry = _artifact_entry(arm, child.name, "supplementary_attempt_output")
        artifacts.append(entry)
        captured.add(child.name)

    missing = [
        f"{entry['path']}:{entry['status']}"
        for entry in artifacts
        if entry["path"] in required_paths and entry["status"] != "present"
    ]
    if parse_error:
        missing.append(f"record.json:invalid_{parse_error}")
    if pack_state == "incomplete_pair":
        missing.append("pack.json+pack.md:incomplete_pair")
    source_trees = _source_tree_summary(arm, record)
    tree_directories_present = all(
        info["directory_status"] == "present" for info in source_trees.values()
    )
    if tree_directories_present:
        tree_preservation_status = "directories_present"
    elif tree_archive.get("status") == "compactor_manifest_valid":
        tree_preservation_status = "archived"
    else:
        tree_preservation_status = "missing_source_tree_or_valid_archive"
        for name, info in source_trees.items():
            if info["directory_status"] != "present":
                missing.append(f"{name}:{info['directory_status']}")
        if tree_archive.get("status") not in {"not_present"}:
            missing.append(f"source_tree_archive:{tree_archive.get('status')}")

    if cache_entry.get("status") == "present":
        index_cache = {
            "status": "present",
            "path": INDEX_CACHE_RELATIVE.as_posix(),
            "sha256": cache_entry.get("sha256"),
            "size_bytes": cache_entry.get("size_bytes"),
        }
    elif tree_archive.get("status") == "compactor_manifest_valid" and tree_archive.get("index_cache"):
        index_cache = tree_archive["index_cache"]
        index_cache["archive_manifest_path"] = TREE_ARCHIVE_MANIFEST_NAME
    else:
        index_cache = {"status": "not_found", "path": INDEX_CACHE_RELATIVE.as_posix()}

    test_summary: dict[str, Any]
    if isinstance(independent_test, dict):
        test_summary = {
            key: independent_test.get(key)
            for key in ("status", "exit_code", "patch_applied", "timed_out", "duration_seconds", "timeout_seconds")
            if key in independent_test and isinstance(independent_test[key], (str, int, float, bool, type(None)))
        }
    else:
        test_summary = {"status": "not_recorded"}

    return {
        "arm_path": arm_rel,
        "task_id": record.get("task_id") if isinstance(record, dict) and isinstance(record.get("task_id"), str) else None,
        "record_parse_status": "valid" if parse_error is None else f"invalid_{parse_error}",
        "recorded_source_identity": {
            "base_commit": record.get("base_commit") if isinstance(record, dict) else None,
            "base_tree": record.get("base_tree") if isinstance(record, dict) else None,
            "workspace_snapshot_commit": source_trees[WORKSPACE_NAME]["recorded_snapshot_commit"],
            "workspace_snapshot_tree": source_trees[WORKSPACE_NAME]["recorded_snapshot_tree"],
        },
        "source_trees": source_trees,
        "source_tree_preservation_status": tree_preservation_status,
        "source_tree_archive": tree_archive,
        "initial_index_cache": index_cache,
        "execution_environment": _record_environment(record),
        "normalized_token_usage": _normalized_token_usage(record),
        "independent_test": test_summary,
        "pack_status": pack_state,
        "artifacts": artifacts,
        "missing_required": sorted(set(missing)),
        "complete": not missing,
    }


def _walk_regular_files(root: Path) -> Iterable[Path]:
    if not root.is_dir() or root.is_symlink():
        return
    for current_text, directory_names, file_names in os.walk(root, followlinks=False):
        current = Path(current_text)
        directory_names[:] = sorted(
            name for name in directory_names if not (current / name).is_symlink()
        )
        for name in sorted(file_names):
            path = current / name
            status, _ = _regular_file_status(path)
            if status == "present":
                yield path


def _provenance_targets(provenance_root: Path) -> dict[str, list[Path]]:
    categories: dict[str, set[Path]] = {
        "dataset": set(_walk_regular_files(provenance_root / "dataset")),
        "freeze": set(_walk_regular_files(provenance_root / "freeze")),
        "native_archive": set(_walk_regular_files(provenance_root / "archive")),
        "plans": set(),
        "grader_configuration": set(),
    }
    for path in provenance_root.glob("phase-*-plan*"):
        if path.is_file() and not path.is_symlink() and path.suffix.lower() in {".json", ".jsonl"}:
            categories["plans"].add(path)
    for directory in provenance_root.glob("phase-c-replication*"):
        if not directory.is_dir() or directory.is_symlink():
            continue
        for path in _walk_regular_files(directory):
            if path.name in {"replication-plan.json", "prelaunch-hashes.json", "prelaunch-hashes.sha256"}:
                categories["plans"].add(path)
    grader_paths = (
        "django/manifest.fragment.json", "django/run_grader.py",
        "sphinx/manifest.fragment.json", "sphinx/grade.py",
        "sympy/manifest.fragment.json", "sympy/frozen-grader.json",
        "sympy/grade_task.py", "sympy/run_sympy_tests.py", "sympy/baseline_preflight.py",
        "PROTOCOL.md", "AMENDMENT_01.md", "AMENDMENT_02.md", "AMENDMENT_03.md",
    )
    for relative in grader_paths:
        path = provenance_root / relative
        if path.is_file() and not path.is_symlink():
            categories["grader_configuration"].add(path)
    return {name: sorted(paths) for name, paths in categories.items()}


def _provenance_entry(provenance_root: Path, path: Path, category: str) -> dict[str, Any]:
    relative = path.resolve().relative_to(provenance_root.resolve()).as_posix()
    status, info = _regular_file_status(path)
    result: dict[str, Any] = {"category": category, "path": relative, "status": status}
    if status == "present" and info is not None:
        result["size_bytes"] = info.st_size
        try:
            result["sha256"] = _sha256_file(path)
        except OSError as exc:
            result["status"] = "unreadable"
            result["error_type"] = type(exc).__name__
    return result


def build_manifest(
    run_root: Path,
    *,
    repo_root: Path | None = None,
    provenance_root: Path | None = None,
    expected_arm_count: int | None = None,
    include_provenance: bool = True,
    invocation: list[str] | None = None,
) -> dict[str, Any]:
    run_root = run_root.resolve()
    repo_root = (repo_root or REPO_ROOT).resolve()
    provenance_root = (provenance_root or repo_root / "bench/broad_eval").resolve()
    arms, rejected = _record_arm_paths(run_root)
    arm_manifests = [_arm_manifest(run_root, arm) for arm in arms]

    provenance: list[dict[str, Any]] = []
    provenance_categories: dict[str, dict[str, Any]] = {}
    if include_provenance:
        for category, paths in _provenance_targets(provenance_root).items():
            provenance.extend(_provenance_entry(provenance_root, path, category) for path in paths)
            provenance_categories[category] = {
                "file_count": len(paths),
                "status": "present" if paths else "missing",
            }
    provenance_missing = [
        f"{name}:no_files" for name in ("dataset", "plans", "freeze", "native_archive")
        if include_provenance and not provenance_categories.get(name, {}).get("file_count")
    ]
    expected_count_match = expected_arm_count is None or len(arm_manifests) == expected_arm_count
    all_arms_complete = all(item["complete"] for item in arm_manifests)
    complete = expected_count_match and all_arms_complete and not provenance_missing

    try:
        run_rel_to_repo = run_root.relative_to(repo_root).as_posix()
    except ValueError:
        run_rel_to_repo = None
    try:
        provenance_rel_to_repo = provenance_root.relative_to(repo_root).as_posix()
    except ValueError:
        provenance_rel_to_repo = None

    return {
        "schema": SCHEMA,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "invocation": invocation or ["build_manifest(run_root=...)"] ,
        "roots": {
            "repository_root_hint": str(repo_root),
            "run_root_hint": str(run_root),
            "run_root_relative_to_repository": run_rel_to_repo,
            "provenance_root_hint": str(provenance_root) if include_provenance else None,
            "provenance_root_relative_to_repository": provenance_rel_to_repo if include_provenance else None,
        },
        "scope": {
            "included_attempt_rule": "regular record.json exists directly in the attempt arm directory",
            "patch_handling": "patch.diff is streamed for SHA-256 and size only; bytes are never decoded, parsed, or printed",
            "gold_solution_accessed": False,
            "parquet_read": False,
            "source_tree_hashing": "records directory presence and base/snapshot tree IDs from record.json; does not recursively hash workspace or grader_checkout contents",
            "workspace_retention": "full workspace and grader_checkout directories are left in place",
            "compacted_tree_archive": "when trees were compacted, records the companion manifest and its claimed archive SHA; does not rehash archive payload bytes",
            "record_scope": "record.json is parsed only to select task, source-tree, environment, and independent-test metadata fields",
            "artifact_integrity": "present files have SHA-256 and size; verification detects later changes, but cannot infer whether a file was already truncated before manifest creation",
        },
        "expected_arm_count": expected_arm_count,
        "arm_count": len(arm_manifests),
        "expected_arm_count_match": expected_count_match,
        "excluded_nonregular_record_markers": rejected,
        "arms": arm_manifests,
        "provenance_categories": provenance_categories,
        "provenance_files": provenance,
        "missing_provenance_categories": provenance_missing,
        "complete": complete,
    }


def verify_manifest(manifest: dict[str, Any], *, repo_root: Path | None = None) -> dict[str, Any]:
    roots = manifest.get("roots") if isinstance(manifest.get("roots"), dict) else {}
    repo = (repo_root or Path(roots.get("repository_root_hint", REPO_ROOT))).resolve()
    run_hint = roots.get("run_root_relative_to_repository")
    run_root = (repo / run_hint).resolve() if isinstance(run_hint, str) else Path(roots.get("run_root_hint", "")).resolve()
    provenance_hint = roots.get("provenance_root_relative_to_repository")
    provenance_abs_hint = roots.get("provenance_root_hint")
    if isinstance(provenance_hint, str):
        provenance_root: Path | None = (repo / provenance_hint).resolve()
    elif isinstance(provenance_abs_hint, str):
        provenance_root = Path(provenance_abs_hint).resolve()
    else:
        provenance_root = None

    failures: list[str] = []
    checked = 0
    for arm in manifest.get("arms", []):
        arm_path = run_root / arm.get("arm_path", "")
        for artifact in arm.get("artifacts", []):
            path = arm_path / artifact.get("path", "")
            expected_status = artifact.get("status")
            status, info = _regular_file_status(path)
            checked += 1
            if expected_status == "present":
                if status != "present" or info is None:
                    failures.append(f"{arm.get('arm_path')}/{artifact.get('path')}:now_{status}")
                    continue
                if info.st_size != artifact.get("size_bytes") or _sha256_file(path) != artifact.get("sha256"):
                    failures.append(f"{arm.get('arm_path')}/{artifact.get('path')}:content_changed")
            elif status != expected_status:
                failures.append(f"{arm.get('arm_path')}/{artifact.get('path')}:expected_{expected_status}_now_{status}")

        for name, tree in arm.get("source_trees", {}).items():
            status, _ = _directory_status(arm_path / name)
            if status != tree.get("directory_status"):
                failures.append(f"{arm.get('arm_path')}/{name}:directory_status_changed")
        tree_archive = arm.get("source_tree_archive", {})
        if tree_archive.get("status") == "compactor_manifest_valid":
            archive_path = arm_path / tree_archive.get("archive_path", TREE_ARCHIVE_NAME)
            status, info = _regular_file_status(archive_path)
            if status != "present" or info is None:
                failures.append(f"{arm.get('arm_path')}/{TREE_ARCHIVE_NAME}:now_{status}")
            elif info.st_size != tree_archive.get("archive_size_bytes"):
                failures.append(f"{arm.get('arm_path')}/{TREE_ARCHIVE_NAME}:size_changed")

    for item in manifest.get("provenance_files", []):
        if provenance_root is None:
            failures.append(f"provenance/{item.get('path')}:missing_provenance_root")
            continue
        path = provenance_root / item.get("path", "")
        status, info = _regular_file_status(path)
        checked += 1
        if status != "present" or info is None:
            failures.append(f"provenance/{item.get('path')}:now_{status}")
            continue
        if info.st_size != item.get("size_bytes") or _sha256_file(path) != item.get("sha256"):
            failures.append(f"provenance/{item.get('path')}:content_changed")

    return {"checked_file_count": checked, "failure_count": len(failures), "failures": failures,
            "complete": not failures}


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run-root", type=Path, help="attempt tree to inventory")
    mode.add_argument("--verify-manifest", type=Path, help="verify files against a saved manifest")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--provenance-root", type=Path)
    parser.add_argument("--expected-arm-count", type=int)
    parser.add_argument("--output", type=Path, help="manifest output path")
    parser.add_argument("--allow-live-corpus-scan", action="store_true",
                        help="required when --run-root resolves to the repository live corpus")
    parser.add_argument("--skip-provenance", action="store_true",
                        help="disable static dataset/plan/freeze/archive provenance hashing")
    args = parser.parse_args(argv)

    if args.verify_manifest:
        try:
            manifest = json.loads(args.verify_manifest.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            parser.error(f"cannot read manifest: {type(exc).__name__}")
        result = verify_manifest(manifest, repo_root=args.repo_root)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0 if result["complete"] else 2

    if not args.output:
        parser.error("--output is required with --run-root")
    run_root = args.run_root.resolve()
    repo_root = args.repo_root.resolve()
    canonical_live_root = (repo_root / "runs/broad-eval").resolve()
    if run_root == canonical_live_root and not args.allow_live_corpus_scan:
        parser.error("live-corpus inventory requires explicit --allow-live-corpus-scan")
    manifest = build_manifest(
        run_root,
        repo_root=repo_root,
        provenance_root=args.provenance_root,
        expected_arm_count=args.expected_arm_count,
        include_provenance=not args.skip_provenance,
        invocation=sys.argv if argv is None else [sys.argv[0], *argv],
    )
    _write_json(args.output, manifest)
    summary = {
        "manifest": str(args.output.resolve()),
        "arm_count": manifest["arm_count"],
        "complete": manifest["complete"],
        "incomplete_arm_count": sum(not arm["complete"] for arm in manifest["arms"]),
        "missing_provenance_categories": manifest["missing_provenance_categories"],
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if manifest["complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
