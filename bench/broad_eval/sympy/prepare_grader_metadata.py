#!/usr/bin/env python3
"""Copy only grader-side SymPy test material into an isolated temporary tree.

This utility intentionally never loads an implementation ``patch`` column.
The output directory must remain inaccessible to coding-agent prompts and
workspaces. It is a native adaptation input, not an official harness bundle.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
DATASET = ROOT / "bench/broad_eval/dataset/heldout-sympy.json"
ROSTER = ROOT / "bench/manifests/pilot.issue-only.json"
OUTPUT = Path("/tmp/contextfish-broad-sympy-grader-only")
BASES = Path("/tmp/contextfish-broad-sympy-bases")
SOURCE_CACHE = Path("/tmp/contextfish-broad-sources/sympy.git")

_TEST_DEF = re.compile(r"^\s*def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", re.M)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_names(value: object, label: str) -> list[str]:
    names = json.loads(value) if isinstance(value, str) else value
    if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
        raise ValueError(f"{label} must be a JSON array of test names")
    return names


def changed_paths(patch: str) -> list[str]:
    paths = []
    for line in patch.splitlines():
        if line.startswith("+++ b/"):
            paths.append(line[6:])
    if not paths or any(path.startswith("/") or ".." in Path(path).parts for path in paths):
        raise ValueError("test patch has no safe repository-relative test paths")
    return sorted(set(paths))


def selector_paths(base: Path, patch: str, changed: list[str], names: list[str]) -> dict[str, list[str]]:
    """Resolve label-only test names to frozen source files.

    SWE-bench labels here contain function names without module-qualified
    node IDs. Prefer an exact definition in the added official test file; only
    fall back to all exact-name definitions when the changed file has none.
    """
    definitions: dict[str, set[str]] = {}
    for source in (base / "sympy").rglob("test_*.py"):
        try:
            content = source.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            continue
        rel = source.relative_to(base).as_posix()
        for name in _TEST_DEF.findall(content):
            definitions.setdefault(name, set()).add(rel)

    patch_added = set()
    for line in patch.splitlines():
        if not line.startswith("+") or line.startswith("+++"):
            continue
        match = _TEST_DEF.match(line[1:])
        if match:
            patch_added.add(match.group(1))

    resolved: dict[str, list[str]] = {}
    changed_set = set(changed)
    for name in sorted(set(names)):
        found = definitions.get(name, set())
        preferred = sorted(found & changed_set)
        if preferred:
            resolved[name] = preferred
        elif name in patch_added:
            # The function is introduced by a test patch, so it belongs to
            # one of the explicitly changed test files.
            resolved[name] = changed
        elif found:
            resolved[name] = sorted(found)
        else:
            raise ValueError(f"test name has no source definition: {name}")
    return resolved


def main() -> int:
    dataset_bytes = DATASET.read_bytes()
    dataset = json.loads(dataset_bytes)
    roster = json.loads(ROSTER.read_text(encoding="utf-8"))
    if dataset.get("schema") != "contextfish.swebench.grader-metadata.v1":
        raise ValueError("unexpected grader metadata schema")
    if dataset.get("purpose") != "official-grader-preparation-only":
        raise ValueError("grader metadata has an unexpected purpose")
    rows = dataset.get("tasks")
    if not isinstance(rows, list) or len(rows) != 10:
        raise ValueError("expected exactly ten SymPy grader records")
    roster_by_id = {item["id"]: item for item in roster["tasks"]}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    copied = []
    for row in rows:
        allowed = {
            "instance_id", "repo", "base_commit", "test_patch", "FAIL_TO_PASS",
            "PASS_TO_PASS", "version", "environment_setup_commit",
        }
        if set(row) != allowed:
            raise ValueError(f"unexpected grader columns for {row.get('instance_id')}")
        if row["instance_id"] not in roster_by_id:
            raise ValueError(f"task absent from issue-only roster: {row['instance_id']}")
        task_dir = OUTPUT / row["instance_id"]
        task_dir.mkdir(parents=True, exist_ok=True)
        patch = row["test_patch"]
        patch_path = task_dir / "test.patch"
        patch_path.write_text(patch, encoding="utf-8")
        f2p = parse_names(row["FAIL_TO_PASS"], "FAIL_TO_PASS")
        p2p = parse_names(row["PASS_TO_PASS"], "PASS_TO_PASS")
        if not f2p or not p2p:
            raise ValueError(f"missing F2P or P2P checks for {row['instance_id']}")
        base = BASES / row["instance_id"]
        if not base.is_dir():
            raise ValueError(f"exact base source is missing: {base}")
        tree = subprocess.check_output(
            ["git", "--git-dir", str(SOURCE_CACHE), "rev-parse", f"{row['base_commit']}^{{tree}}"],
            text=True,
        ).strip()
        if subprocess.check_output(
            ["git", "-C", str(base), "rev-parse", "HEAD^{tree}"], text=True
        ).strip() != tree:
            raise ValueError(f"worktree tree does not match source cache for {row['instance_id']}")
        f2p_paths = selector_paths(base, patch, changed_paths(patch), f2p)
        p2p_paths = selector_paths(base, patch, changed_paths(patch), p2p)
        meta = {
            "schema": "contextfish.sympy-native-grader-metadata.v1",
            "instance_id": row["instance_id"],
            "base_commit": row["base_commit"],
            "base_tree": tree,
            "test_patch_sha256": sha256(patch_path),
            "protected_paths": changed_paths(patch),
            "FAIL_TO_PASS": f2p,
            "PASS_TO_PASS": p2p,
            "test_paths_by_category": {
                "FAIL_TO_PASS": sorted({path for paths in f2p_paths.values() for path in paths}),
                "PASS_TO_PASS": sorted({path for paths in p2p_paths.values() for path in paths}),
            },
            "selector_paths": {"FAIL_TO_PASS": f2p_paths, "PASS_TO_PASS": p2p_paths},
            "version": row["version"],
            "environment_setup_commit": row["environment_setup_commit"],
            "source_export_sha256": sha256(DATASET),
            "gold_implementation_patch_column_read": False,
        }
        meta_path = task_dir / "grader-metadata.json"
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        copied.append({
            "instance_id": row["instance_id"],
            "test_patch_sha256": meta["test_patch_sha256"],
            "protected_paths": meta["protected_paths"],
            "base_tree": tree,
            "test_file_counts": {k: len(v) for k, v in meta["test_paths_by_category"].items()},
            "fail_to_pass_count": len(f2p),
            "pass_to_pass_count": len(p2p),
        })
    if len(copied) != len({item["instance_id"] for item in copied}):
        raise ValueError("duplicate SymPy task ids")
    print(json.dumps({
        "status": "prepared_grader_only",
        "output": str(OUTPUT),
        "dataset_sha256": sha256(DATASET),
        "roster_sha256": sha256(ROSTER),
        "task_count": len(copied),
        "gold_implementation_patch_column_read": False,
        "tasks": copied,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
