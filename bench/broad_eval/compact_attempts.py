#!/usr/bin/env python3
"""Safely archive only completed broad-eval workspaces and grader checkouts.

The default action is metadata-only dry-run. A record.json file's presence is
used as the completion marker; its contents are never opened. Archive/prune are
separate, explicit operations. Archive content is streamed opaquely: this tool
does not parse or print candidate implementation contents.
"""
from __future__ import annotations

import argparse
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import sys
import tarfile
import tempfile
from datetime import datetime, timezone
from typing import Any, Iterable

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNS_ROOT = (REPO_ROOT / "runs/broad-eval").resolve()
TREE_ROOTS = ("workspace", "grader_checkout")
ARCHIVE_NAME = "workspace-grader.tar.gz"
MANIFEST_NAME = "workspace-grader.manifest.json"
MIN_FREE_RESERVE = 512 * 1024 * 1024
SCHEMA = "contextfish.broad-eval-compacted-trees.v1"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _mtime_string(mtime_ns: int) -> str:
    return format(Decimal(mtime_ns) / Decimal(1_000_000_000), "f")


def _safe_relpath(value: str) -> PurePosixPath:
    rel = PurePosixPath(value)
    if rel.is_absolute() or not rel.parts or any(part in ("", ".", "..") for part in rel.parts):
        raise ValueError(f"unsafe archive path: {value!r}")
    if rel.parts[0] not in TREE_ROOTS:
        raise ValueError(f"archive path outside allowed roots: {value!r}")
    return rel


def _safe_arm_relpath(value: str) -> PurePosixPath:
    rel = PurePosixPath(value)
    if rel.is_absolute() or not rel.parts or any(part in ("", ".", "..") for part in rel.parts):
        raise ValueError(f"unsafe attempt-arm path: {value!r}")
    return rel


def _iter_tree(root: Path, archive_root: str) -> Iterable[tuple[Path, str]]:
    """Yield a tree in stable order without following symlinks."""
    yield root, archive_root
    try:
        st = root.lstat()
    except FileNotFoundError:
        raise
    if not stat.S_ISDIR(st.st_mode):
        return
    stack = [(root, archive_root)]
    while stack:
        directory, arc_parent = stack.pop()
        try:
            children = sorted(directory.iterdir(), key=lambda p: p.name, reverse=True)
        except FileNotFoundError:
            raise
        dirs = []
        for child in children:
            rel = f"{arc_parent}/{child.name}"
            yield child, rel
            child_st = child.lstat()
            if stat.S_ISDIR(child_st.st_mode):
                dirs.append((child, rel))
        stack.extend(dirs)


def _entry(path: Path, archive_path: str, *, hash_contents: bool) -> dict[str, Any]:
    st = path.lstat()
    mode = stat.S_IMODE(st.st_mode)
    entry: dict[str, Any] = {
        "path": archive_path,
        "mode": mode,
        "mtime_ns": st.st_mtime_ns,
        "uid": st.st_uid,
        "gid": st.st_gid,
    }
    if stat.S_ISDIR(st.st_mode):
        entry.update({"type": "directory", "size": 0})
    elif stat.S_ISREG(st.st_mode):
        entry.update({"type": "file", "size": st.st_size})
        if hash_contents:
            entry["sha256"] = _sha256_file(path)
    elif stat.S_ISLNK(st.st_mode):
        entry.update({"type": "symlink", "size": 0, "link_target": os.readlink(path)})
    else:
        raise ValueError(f"unsupported special file in archive target: {path}")
    return entry


def _inventory(arm: Path, *, hash_contents: bool) -> list[dict[str, Any]]:
    entries = []
    for name in TREE_ROOTS:
        root = arm / name
        if not root.exists() and not root.is_symlink():
            raise ValueError(f"required archive tree is missing: {root}")
        if root.is_symlink():
            raise ValueError(f"refusing symlink tree root: {root}")
        for path, rel in _iter_tree(root, name):
            entries.append(_entry(path, rel, hash_contents=hash_contents))
    return sorted(entries, key=lambda item: item["path"])


def _inventory_stats(arm: Path) -> dict[str, int]:
    logical_bytes = 0
    allocated_entry_bytes = 0
    file_count = 0
    directory_count = 0
    symlink_count = 0
    special_count = 0
    for name in TREE_ROOTS:
        root = arm / name
        if not root.exists() and not root.is_symlink():
            continue
        if root.is_symlink():
            symlink_count += 1
            st = root.lstat()
            allocated_entry_bytes += getattr(st, "st_blocks", 0) * 512
            continue
        for path, _ in _iter_tree(root, name):
            try:
                st = path.lstat()
            except FileNotFoundError:
                continue
            if stat.S_ISREG(st.st_mode):
                logical_bytes += st.st_size
                allocated_entry_bytes += getattr(st, "st_blocks", 0) * 512
                file_count += 1
            elif stat.S_ISDIR(st.st_mode):
                allocated_entry_bytes += getattr(st, "st_blocks", 0) * 512
                directory_count += 1
            elif stat.S_ISLNK(st.st_mode):
                symlink_count += 1
                allocated_entry_bytes += getattr(st, "st_blocks", 0) * 512
            else:
                special_count += 1
                allocated_entry_bytes += getattr(st, "st_blocks", 0) * 512
    return {
        "tree_roots_present": sum(1 for name in TREE_ROOTS if (arm / name).exists() or (arm / name).is_symlink()),
        "logical_file_bytes": logical_bytes,
        "allocated_entry_bytes_upper_bound": allocated_entry_bytes,
        "regular_files": file_count,
        "directories": directory_count,
        "symlinks": symlink_count,
        "unsupported_special_files": special_count,
    }


def _completed_arms() -> list[Path]:
    if not RUNS_ROOT.is_dir():
        return []
    return sorted(
        path.parent.resolve()
        for path in RUNS_ROOT.rglob("record.json")
        if path.is_file() and not path.is_symlink()
    )


def _arm_rel(arm: Path) -> str:
    resolved = arm.resolve()
    try:
        return resolved.relative_to(RUNS_ROOT).as_posix()
    except ValueError as exc:
        raise ValueError("attempt arm is outside the broad-eval run root") from exc


def _resolve_arm(relative: str) -> Path:
    rel = _safe_arm_relpath(relative)
    arm = (RUNS_ROOT / Path(*rel.parts)).resolve()
    if not arm.is_relative_to(RUNS_ROOT):
        raise ValueError("attempt arm resolves outside the broad-eval run root")
    if not (arm / "record.json").is_file() or (arm / "record.json").is_symlink():
        raise ValueError("attempt arm has no regular record.json completion marker")
    return arm


def _tar_add_tree(tf: tarfile.TarFile, root: Path, arc_root: str) -> None:
    for path, arc_name in _iter_tree(root, arc_root):
        st = path.lstat()
        info = tarfile.TarInfo(arc_name)
        info.mode = stat.S_IMODE(st.st_mode)
        info.uid = st.st_uid
        info.gid = st.st_gid
        info.uname = ""
        info.gname = ""
        info.mtime = st.st_mtime_ns / 1_000_000_000
        info.pax_headers = {"mtime": _mtime_string(st.st_mtime_ns)}
        if stat.S_ISDIR(st.st_mode):
            info.type = tarfile.DIRTYPE
            info.size = 0
            tf.addfile(info)
        elif stat.S_ISREG(st.st_mode):
            info.type = tarfile.REGTYPE
            info.size = st.st_size
            with path.open("rb") as stream:
                tf.addfile(info, stream)
        elif stat.S_ISLNK(st.st_mode):
            info.type = tarfile.SYMTYPE
            info.linkname = os.readlink(path)
            info.size = 0
            tf.addfile(info)
        else:
            raise ValueError(f"unsupported special file in archive target: {path}")


def _member_mtime_ns(member: tarfile.TarInfo) -> int:
    value = member.pax_headers.get("mtime", str(member.mtime))
    return int(Decimal(value) * Decimal(1_000_000_000))


def _verify_archive(archive: Path, expected: list[dict[str, Any]]) -> None:
    expected_by_path = {item["path"]: item for item in expected}
    if len(expected_by_path) != len(expected):
        raise ValueError("source inventory contains duplicate archive paths")
    observed: set[str] = set()
    # Walk the compressed stream once and hash each file while the gzip reader
    # is positioned at that member. Random extractfile seeks on a compressed
    # archive can repeatedly decompress from the beginning for large trees.
    with tarfile.open(archive, "r|gz") as tf:
        for member in tf:
            name = member.name.rstrip("/")
            _safe_relpath(name)
            if name in observed:
                raise ValueError(f"duplicate tar member: {name}")
            item = expected_by_path.get(name)
            if item is None:
                raise ValueError(f"unexpected archive path: {name}")
            observed.add(name)
            kind = "directory" if member.isdir() else "symlink" if member.issym() else "file" if member.isfile() else "other"
            if kind != item["type"]:
                raise ValueError(f"archive type mismatch: {name}")
            if member.mode != item["mode"] or member.uid != item["uid"] or member.gid != item["gid"]:
                raise ValueError(f"archive metadata mismatch: {name}")
            if _member_mtime_ns(member) != item["mtime_ns"]:
                raise ValueError(f"archive timestamp mismatch: {name}")
            if kind == "file":
                if member.size != item["size"]:
                    raise ValueError(f"archive file size mismatch: {name}")
                stream = tf.extractfile(member)
                if stream is None:
                    raise ValueError(f"archive file payload missing: {name}")
                digest = hashlib.sha256()
                with stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(block)
                if digest.hexdigest() != item.get("sha256"):
                    raise ValueError(f"archive file hash mismatch: {name}")
            elif kind == "symlink" and member.linkname != item["link_target"]:
                raise ValueError(f"archive symlink target mismatch: {name}")
    if observed != set(expected_by_path):
        missing = sorted(set(expected_by_path) - observed)[:10]
        raise ValueError(f"archive path set mismatch; missing={missing}")


def _write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def archive_arm(relative: str) -> dict[str, Any]:
    arm = _resolve_arm(relative)
    archive = arm / ARCHIVE_NAME
    manifest_path = arm / MANIFEST_NAME
    if archive.exists() or manifest_path.exists():
        raise FileExistsError("archive or manifest already exists; refusing to overwrite")
    stats = _inventory_stats(arm)
    usage = shutil.disk_usage(arm)
    minimum = stats["logical_file_bytes"] + MIN_FREE_RESERVE
    if usage.free < minimum:
        raise OSError(
            f"insufficient free space for conservative archive: have {usage.free}, require {minimum} bytes"
        )
    before = _inventory(arm, hash_contents=True)
    fd, temp_name = tempfile.mkstemp(prefix=".workspace-grader-", suffix=".tar.gz.tmp", dir=arm)
    os.close(fd)
    temporary = Path(temp_name)
    try:
        with tarfile.open(temporary, mode="w:gz", format=tarfile.PAX_FORMAT, compresslevel=6) as tf:
            for root_name in TREE_ROOTS:
                _tar_add_tree(tf, arm / root_name, root_name)
        after = _inventory(arm, hash_contents=True)
        if before != after:
            raise RuntimeError("source tree changed while archiving; original was left intact")
        _verify_archive(temporary, before)
        archive_sha = _sha256_file(temporary)
        os.replace(temporary, archive)
        restore_command = (
            f"python3 bench/broad_eval/compact_attempts.py --restore {archive} "
            f"--destination /path/to/restore/{arm.name}"
        )
        manifest = {
            "schema": SCHEMA,
            "attempt_arm": _arm_rel(arm),
            "completion_marker": "record.json present; record contents not read",
            "archive": archive.name,
            "archive_sha256": archive_sha,
            "tree_roots": list(TREE_ROOTS),
            "captured_at_utc": datetime.now(timezone.utc).isoformat(),
            "source_inventory": before,
            "source_stats": stats,
            "restore_command": restore_command,
            "verification": "archive member paths, types, modes, owners, timestamps, symlink targets, sizes, and regular-file SHA256 values matched the source inventory",
            "content_handling": "regular-file bytes were streamed opaquely for archive and hash verification; no file contents were parsed or printed",
        }
        _write_json_atomic(manifest_path, manifest)
        return {
            "status": "archived_and_verified",
            "attempt_arm": _arm_rel(arm),
            "archive": str(archive),
            "archive_bytes": archive.stat().st_size,
            "archive_sha256": archive_sha,
            "manifest": str(manifest_path),
            "regular_files": stats["regular_files"],
            "source_logical_bytes": stats["logical_file_bytes"],
        }
    except Exception:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _load_verified_manifest(arm: Path) -> tuple[Path, Path, dict[str, Any]]:
    archive = arm / ARCHIVE_NAME
    manifest_path = arm / MANIFEST_NAME
    if not (arm / "record.json").is_file() or (arm / "record.json").is_symlink():
        raise ValueError("attempt arm no longer has its record.json completion marker")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != SCHEMA or manifest.get("attempt_arm") != _arm_rel(arm):
        raise ValueError("archive manifest schema or arm identity mismatch")
    if manifest.get("tree_roots") != list(TREE_ROOTS):
        raise ValueError("archive manifest has unexpected tree roots")
    if not archive.is_file() or _sha256_file(archive) != manifest.get("archive_sha256"):
        raise ValueError("archive is missing or its digest does not match the manifest")
    inventory = manifest.get("source_inventory")
    if not isinstance(inventory, list):
        raise ValueError("archive manifest has no source inventory")
    _verify_archive(archive, inventory)
    return archive, manifest_path, manifest


def prune_arm(relative: str) -> dict[str, Any]:
    arm = _resolve_arm(relative)
    archive, manifest_path, manifest = _load_verified_manifest(arm)
    current = _inventory(arm, hash_contents=True)
    if current != manifest["source_inventory"]:
        raise ValueError("source trees changed after archive; refusing to prune")
    for name in TREE_ROOTS:
        root = arm / name
        if not root.is_dir() or root.is_symlink():
            raise ValueError(f"refusing to prune missing or non-directory tree: {root}")
    for name in TREE_ROOTS:
        shutil.rmtree(arm / name)
    if any((arm / name).exists() for name in TREE_ROOTS):
        raise RuntimeError("a source tree remained after prune")
    # Keep record, prompt, pack, patch, runner/grader logs, archive, and manifest in place.
    return {
        "status": "pruned_after_archive_verification",
        "attempt_arm": _arm_rel(arm),
        "archive": str(archive),
        "manifest": str(manifest_path),
        "removed_roots": list(TREE_ROOTS),
        "restore_command": manifest["restore_command"],
    }


def _extract_verified(archive: Path, destination: Path, manifest: dict[str, Any]) -> None:
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"restore destination already exists: {destination}")
    inventory = manifest["source_inventory"]
    expected = {item["path"]: item for item in inventory}
    destination.mkdir(parents=True)
    directory_items = [item for item in inventory if item["type"] == "directory"]
    file_items = [item for item in inventory if item["type"] == "file"]
    symlink_items = [item for item in inventory if item["type"] == "symlink"]
    try:
        for item in directory_items:
            rel = _safe_relpath(item["path"])
            (destination / Path(*rel.parts)).mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive, "r:gz") as tf:
            members = {m.name.rstrip("/"): m for m in tf.getmembers()}
            for item in file_items:
                rel = _safe_relpath(item["path"])
                target = destination / Path(*rel.parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                member = members[item["path"]]
                source = tf.extractfile(member)
                if source is None:
                    raise ValueError(f"archive payload is missing: {item['path']}")
                with source, target.open("xb") as out:
                    shutil.copyfileobj(source, out, length=1024 * 1024)
                os.chmod(target, item["mode"])
                os.utime(target, ns=(item["mtime_ns"], item["mtime_ns"]))
            for item in symlink_items:
                rel = _safe_relpath(item["path"])
                target = destination / Path(*rel.parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                os.symlink(item["link_target"], target)
                os.utime(target, ns=(item["mtime_ns"], item["mtime_ns"]), follow_symlinks=False)
        # Apply directory metadata last so creating children does not change it.
        for item in sorted(directory_items, key=lambda entry: entry["path"].count("/"), reverse=True):
            rel = _safe_relpath(item["path"])
            target = destination / Path(*rel.parts)
            os.chmod(target, item["mode"])
            os.utime(target, ns=(item["mtime_ns"], item["mtime_ns"]))
        observed = []
        for root_name in TREE_ROOTS:
            root = destination / root_name
            for path, rel in _iter_tree(root, root_name):
                observed.append(_entry(path, rel, hash_contents=True))
        observed = sorted(observed, key=lambda entry: entry["path"])
        if observed != inventory:
            raise ValueError("restored tree failed metadata/content verification")
    except Exception:
        # Do not leave a partial restore that could be mistaken for valid data.
        shutil.rmtree(destination, ignore_errors=True)
        raise


def dry_run() -> dict[str, Any]:
    arms = _completed_arms()
    phase_summary: dict[str, dict[str, int]] = {}
    rows = []
    total_logical = total_allocated_entries = total_files = total_dirs = total_symlinks = 0
    unique_inode_bytes = 0
    seen_inodes: set[tuple[int, int]] = set()
    for arm in arms:
        rel = _arm_rel(arm)
        stats = _inventory_stats(arm)
        allocated_unique = 0
        for name in TREE_ROOTS:
            root = arm / name
            if not root.exists() or root.is_symlink():
                continue
            for path, _ in _iter_tree(root, name):
                try:
                    st = path.lstat()
                except FileNotFoundError:
                    continue
                if not (stat.S_ISREG(st.st_mode) or stat.S_ISLNK(st.st_mode) or stat.S_ISDIR(st.st_mode)):
                    continue
                key = (st.st_dev, st.st_ino)
                if key not in seen_inodes:
                    seen_inodes.add(key)
                    blocks = getattr(st, "st_blocks", 0) * 512
                    unique_inode_bytes += blocks
                    allocated_unique += blocks
        phase = PurePosixPath(rel).parts[0]
        totals = phase_summary.setdefault(phase, {"arms": 0, "logical_file_bytes": 0, "allocated_entry_bytes_upper_bound": 0, "unique_inode_bytes_upper_bound": 0})
        totals["arms"] += 1
        totals["logical_file_bytes"] += stats["logical_file_bytes"]
        totals["allocated_entry_bytes_upper_bound"] += stats["allocated_entry_bytes_upper_bound"]
        totals["unique_inode_bytes_upper_bound"] += allocated_unique
        total_logical += stats["logical_file_bytes"]
        total_allocated_entries += stats["allocated_entry_bytes_upper_bound"]
        total_files += stats["regular_files"]
        total_dirs += stats["directories"]
        total_symlinks += stats["symlinks"]
        rows.append({"attempt_arm": rel, **stats, "allocated_unique_inode_bytes_upper_bound": allocated_unique})
    usage = shutil.disk_usage(RUNS_ROOT if RUNS_ROOT.exists() else REPO_ROOT)
    return {
        "schema": "contextfish.broad-eval-compaction-dry-run.v1",
        "status": "dry_run_only",
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_root": str(RUNS_ROOT),
        "selection_rule": "regular record.json file present; its contents were not opened",
        "targets_per_selected_arm": list(TREE_ROOTS),
        "selected_completed_arms": len(arms),
        "arms_with_both_tree_roots": sum(1 for row in rows if row["tree_roots_present"] == len(TREE_ROOTS)),
        "total_logical_file_bytes": total_logical,
        "total_allocated_entry_bytes_upper_bound": total_allocated_entries,
        "total_unique_inode_bytes_upper_bound": unique_inode_bytes,
        "regular_files": total_files,
        "directories": total_dirs,
        "symlinks": total_symlinks,
        "archive_size": "not estimated; no target file contents were read during dry-run",
        "potential_reclaim_note": "allocated byte counts are upper bounds; APFS clone/shared extents and links outside candidate trees may reduce actual reclaimed bytes; net reclaimed bytes equal removed allocated bytes minus retained archive bytes",
        "filesystem": {
            "total_bytes": usage.total,
            "used_bytes": usage.used,
            "free_bytes": usage.free,
        },
        "by_phase": phase_summary,
        "arms": rows,
        "actions_performed": [],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--dry-run", action="store_true", help="metadata-only inventory; this is the default")
    actions.add_argument("--archive-arm", metavar="RELATIVE_ARM", help="archive and verify one completed arm; does not prune")
    actions.add_argument("--prune-arm", metavar="RELATIVE_ARM", help="remove only archived trees after full verification")
    actions.add_argument("--restore", metavar="ARCHIVE", help="restore and verify one previously archived arm")
    parser.add_argument("--destination", help="new destination directory required with --restore")
    parser.add_argument("--confirm-prune", action="store_true", help="required with --prune-arm")
    args = parser.parse_args()
    try:
        if args.archive_arm:
            if args.confirm_prune or args.destination:
                parser.error("--archive-arm cannot be combined with restore/prune options")
            result = archive_arm(args.archive_arm)
        elif args.prune_arm:
            if not args.confirm_prune:
                parser.error("--prune-arm requires the explicit --confirm-prune flag")
            if args.destination:
                parser.error("--destination is only valid with --restore")
            result = prune_arm(args.prune_arm)
        elif args.restore:
            if not args.destination or args.confirm_prune:
                parser.error("--restore requires --destination and cannot combine with prune")
            archive = Path(args.restore).resolve()
            manifest_path = archive.with_name(MANIFEST_NAME)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("schema") != SCHEMA or _sha256_file(archive) != manifest.get("archive_sha256"):
                raise ValueError("restore archive digest or manifest schema mismatch")
            inventory = manifest.get("source_inventory")
            if not isinstance(inventory, list):
                raise ValueError("restore manifest has no inventory")
            _verify_archive(archive, inventory)
            destination = Path(args.destination).resolve()
            _extract_verified(archive, destination, manifest)
            result = {
                "status": "restored_and_verified",
                "archive": str(archive),
                "destination": str(destination),
                "restore_roots": list(TREE_ROOTS),
            }
        else:
            if args.destination or args.confirm_prune:
                parser.error("--destination/--confirm-prune require a matching explicit action")
            result = dry_run()
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    except Exception as exc:
        print(json.dumps({"status": "error", "error_type": type(exc).__name__, "error": str(exc)}, indent=2), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
