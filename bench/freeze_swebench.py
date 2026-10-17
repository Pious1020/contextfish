#!/usr/bin/env python3
"""Freeze an issue-only SWE-bench pilot manifest from an official JSONL export.

The utility reads only ``instance_id``, ``repo``, ``base_commit`` and
``problem_statement`` from selected rows. Reference patches, test patches, and
all labels are omitted from the output manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


_FULL_GIT_ID = re.compile(r"^(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})$")
_REPO_NAME = re.compile(r"^[^/\s]+/[^/\s]+$")


def _parse_repo_list(values: list[str] | None, file_path: str | None, label: str) -> list[str]:
    repos = list(values or [])
    if file_path:
        try:
            for line in Path(file_path).read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line and not line.startswith("#"):
                    repos.append(line)
        except OSError as exc:
            raise ValueError(f"cannot read {label} repository list: {exc}") from exc
    if not repos:
        raise ValueError(f"provide at least one {label} repository with --{label}-repo or --{label}-repos-file")
    normalized: list[str] = []
    seen: set[str] = set()
    for repo in repos:
        item = repo.strip()
        if not _REPO_NAME.fullmatch(item):
            raise ValueError(f"invalid repository name in {label} list: {item!r}; expected owner/repo")
        key = item.lower()
        if key in seen:
            raise ValueError(f"duplicate repository in {label} list: {item}")
        seen.add(key)
        normalized.append(item)
    return normalized


def _read_export(path: Path) -> tuple[list[dict[str, Any]], str]:
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise ValueError(f"cannot read SWE-bench JSONL export at {path}: {exc}") from exc
    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for line_number, raw in enumerate(data.splitlines(), start=1):
        if not raw.strip():
            continue
        try:
            row = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"invalid JSONL row on line {line_number}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"SWE-bench JSONL line {line_number} must be an object")
        instance_id = row.get("instance_id")
        if not isinstance(instance_id, str) or not instance_id:
            raise ValueError(f"line {line_number} has no instance_id")
        if instance_id in seen_ids:
            raise ValueError(f"duplicate SWE-bench instance_id in input: {instance_id}")
        seen_ids.add(instance_id)
        rows.append(row)
    if not rows:
        raise ValueError("SWE-bench JSONL export is empty")
    return rows, hashlib.sha256(data).hexdigest()


def _round_robin(
    repositories: list[str],
    grouped: dict[str, list[dict[str, Any]]],
    count: int,
    split: str,
) -> list[dict[str, Any]]:
    missing = [repo for repo in repositories if not grouped.get(repo.lower())]
    if missing:
        raise ValueError(f"{split} repositories have no eligible rows in export: {', '.join(missing)}")
    minimum_repositories = 2 if split == "development" else 3
    if len(repositories) < minimum_repositories:
        raise ValueError(f"{split} requires at least {minimum_repositories} explicit repositories")
    if sum(len(grouped[repo.lower()]) for repo in repositories) < count:
        raise ValueError(f"not enough distinct {split} tasks: need {count}")
    if len(repositories) < min(minimum_repositories, count):
        raise ValueError(f"not enough {split} repositories to keep the split repository-disjoint")

    selected: list[dict[str, Any]] = []
    offsets = {repo.lower(): 0 for repo in repositories}
    while len(selected) < count:
        progressed = False
        for repo in repositories:
            key = repo.lower()
            offset = offsets[key]
            candidates = grouped[key]
            if offset < len(candidates):
                selected.append(candidates[offset])
                offsets[key] += 1
                progressed = True
                if len(selected) == count:
                    break
        if not progressed:
            raise ValueError(f"not enough distinct {split} tasks: need {count}")
    if len({str(row["repo"]).lower() for row in selected}) < minimum_repositories:
        raise ValueError(f"selected {split} tasks do not cover {minimum_repositories} repositories")
    return selected


def freeze_manifest(
    jsonl_path: str | Path,
    *,
    dataset_revision: str,
    dev_repositories: list[str],
    heldout_repositories: list[str],
) -> dict[str, Any]:
    revision = dataset_revision.strip()
    if not _FULL_GIT_ID.fullmatch(revision):
        raise ValueError("dataset_revision must be an immutable 40- or 64-character commit ID")
    dev = [repo.strip() for repo in dev_repositories]
    heldout = [repo.strip() for repo in heldout_repositories]
    if len(dev) < 2:
        raise ValueError("development requires at least two explicitly listed repositories")
    if len(heldout) < 3:
        raise ValueError("heldout requires at least three explicitly listed repositories")
    dev_keys = [repo.lower() for repo in dev]
    heldout_keys = [repo.lower() for repo in heldout]
    if len(set(dev_keys)) != len(dev_keys) or len(set(heldout_keys)) != len(heldout_keys):
        raise ValueError("duplicate repository in explicit split lists")
    overlap = sorted(set(dev_keys) & set(heldout_keys))
    if overlap:
        raise ValueError(f"development and heldout repository lists overlap: {', '.join(overlap)}")
    for repo in dev + heldout:
        if not _REPO_NAME.fullmatch(repo):
            raise ValueError(f"invalid repository name: {repo!r}; expected owner/repo")

    rows, export_sha = _read_export(Path(jsonl_path).expanduser().resolve())
    dev_set = set(dev_keys)
    heldout_set = set(heldout_keys)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    selected_repos = dev_set | heldout_set
    for row in rows:
        # Read only fields that may be disclosed to a coding agent. Any gold
        # solution, test patch, test label, or auxiliary field stays untouched.
        repo = row.get("repo")
        if not isinstance(repo, str) or not _REPO_NAME.fullmatch(repo):
            continue
        repo_key = repo.lower()
        if repo_key not in selected_repos:
            continue
        base_commit = row.get("base_commit")
        problem_statement = row.get("problem_statement")
        if not isinstance(base_commit, str) or not _FULL_GIT_ID.fullmatch(base_commit):
            raise ValueError(f"selected instance {row.get('instance_id')} lacks a full base_commit")
        if not isinstance(problem_statement, str) or not problem_statement.strip():
            raise ValueError(f"selected instance {row.get('instance_id')} lacks problem_statement")
        # Keep only the four source fields now, so later code cannot accidentally
        # serialize hidden gold fields from the input row.
        grouped[repo_key].append(
            {
                "instance_id": row["instance_id"],
                "repo": repo,
                "base_commit": base_commit.lower(),
                "problem_statement": problem_statement,
            }
        )
    for entries in grouped.values():
        entries.sort(key=lambda item: item["instance_id"])

    dev_tasks = _round_robin(dev, grouped, 10, "development")
    heldout_tasks = _round_robin(heldout, grouped, 30, "heldout")
    all_ids = [row["instance_id"] for row in dev_tasks + heldout_tasks]
    if len(set(all_ids)) != 40:
        raise ValueError("selected task IDs are not unique across development and heldout splits")

    def task_record(row: dict[str, Any], split: str) -> dict[str, Any]:
        return {
            "id": row["instance_id"],
            "repo": f"https://github.com/{row['repo']}.git",
            "base_commit": row["base_commit"],
            "task": row["problem_statement"],
            "split": split,
        }

    return {
        "schema": "contextfish.bench.v1",
        "dataset": {
            "name": "SWE-bench official JSONL export",
            "revision": revision.lower(),
            "source_export_sha256": export_sha,
            "selection": "repository allowlists with sorted instance IDs and round-robin selection",
        },
        "tasks": [task_record(row, "development") for row in dev_tasks]
        + [task_record(row, "heldout") for row in heldout_tasks],
        "grading": {
            "type": "official_swebench_harness_required",
            "requires_docker": True,
            "test_command": None,
            "note": "This issue-only manifest excludes reference and test patches; freeze harness/image identity separately before any pilot.",
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-jsonl", required=True, help="official SWE-bench JSONL export")
    parser.add_argument("--dataset-revision", required=True, help="immutable 40/64 character source revision")
    parser.add_argument("--dev-repo", action="append", help="development repository owner/name (repeatable)")
    parser.add_argument("--dev-repos-file", help="newline-delimited development repository allowlist")
    parser.add_argument("--heldout-repo", action="append", help="held-out repository owner/name (repeatable)")
    parser.add_argument("--heldout-repos-file", help="newline-delimited held-out repository allowlist")
    parser.add_argument("--output", required=True, help="new path for the frozen issue-only manifest")
    args = parser.parse_args()
    try:
        dev = _parse_repo_list(args.dev_repo, args.dev_repos_file, "dev")
        heldout = _parse_repo_list(args.heldout_repo, args.heldout_repos_file, "heldout")
        manifest = freeze_manifest(
            args.dataset_jsonl,
            dataset_revision=args.dataset_revision,
            dev_repositories=dev,
            heldout_repositories=heldout,
        )
        output = Path(args.output).expanduser().resolve()
        if output.exists():
            raise ValueError(f"refusing to overwrite existing frozen manifest: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    except Exception as exc:
        print(f"freeze failed: {exc}", file=sys.stderr)
        return 2
    print(
        json.dumps(
            {
                "status": "frozen_issue_only_manifest",
                "output": str(output),
                "task_count": len(manifest["tasks"]),
                "development_count": 10,
                "heldout_count": 30,
                "dataset_revision": manifest["dataset"]["revision"],
                "gold_fields_included": False,
                "official_harness_required": True,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

