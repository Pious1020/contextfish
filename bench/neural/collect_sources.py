"""Join audited read-only checkpoints to immutable Git blobs, never final patches.

This first shard has a 64 MiB source ceiling and a 256 MiB temporary-object
ceiling. Logged commands are data; none are executed. Git object IDs verify the
body against the named base commit. Repeated traces share one source record.
"""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha1, sha256
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
PARTITIONS = ROOT / "bench/neural/partitions/lock.json"


def partition(repository, lock):
    if repository.lower() in {r.lower() for r in lock["confirmation_reserved_repositories"]}:
        return "excluded-confirmation"
    # Repository, not trace or issue, determines a fixed partition before fitting.
    return "validation" if int(sha256(repository.lower().encode()).hexdigest()[:8], 16) % 5 == 0 else "train"


def git(directory, *args):
    result = subprocess.run(["git", "-C", str(directory), *args], capture_output=True, timeout=120)
    if result.returncode:
        raise ValueError("Git operation failed: " + result.stderr.decode(errors="replace")[-600:])
    return result.stdout


def collect(audit, output, *, partition_lock=PARTITIONS, source_limit=64 << 20, object_limit=256 << 20):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    lock_bytes = Path(partition_lock).read_bytes()
    lock = json.loads(lock_bytes)
    rows = [json.loads(line) for line in Path(audit).read_text().splitlines() if line.strip()]
    groups = {}
    for row in rows:
        if row["status"] == "base_join_eligible":
            groups.setdefault((row["repository"], row["base_commit"]), []).append(row)
    manifest = {"schema": "contextfish.body-join.v1", "audit_sha256": sha256(Path(audit).read_bytes()).hexdigest(),
                "partition_lock_sha256": sha256(lock_bytes).hexdigest(), "partition_rule": "sha256(lowercase repository) mod 5: 0 validation, others train; reserved confirmation excluded",
                "source_limit_bytes": source_limit, "temporary_git_object_limit_bytes": object_limit,
                "source_origin": "exact Git base blobs after allowlisted read-only logged prefixes",
                "assumptions": ["trajectory command history is complete", "dataset base_commit names the initial checkout"],
                "future_patch_columns_read": [], "body_records": 0}
    records, failures, total, joined, licenses = [], [], 0, set(), []
    for (repository, base), traces in sorted(groups.items()):
        split = partition(repository, lock)
        if split.startswith("excluded"):
            failures.append({"repository": repository, "status": split})
            continue
        if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository) or not re.fullmatch(r"[a-f0-9]{40}", base):
            raise ValueError("Unverified repository or Git revision")
        paths = sorted({p for r in traces for p in r["candidate_paths"]})
        with tempfile.TemporaryDirectory(prefix="contextfish-body-join-") as directory:
            git(directory, "init", "--bare", "--quiet")
            git(directory, "remote", "add", "origin", f"https://github.com/{repository}.git")
            git(directory, "config", "remote.origin.promisor", "true")
            git(directory, "config", "remote.origin.partialclonefilter", "blob:none")
            try:
                git(directory, "fetch", "--quiet", "--depth=1", "--filter=blob:none", "origin", base)
                if git(directory, "cat-file", "-t", base).strip() != b"commit":
                    raise ValueError("Base object is not a commit")
            except (ValueError, subprocess.TimeoutExpired) as error:
                failures.append({"repository": repository, "base_commit": base, "status": "base_fetch_failed", "error": str(error)})
                continue
            # Preserve source attribution at the same revision as each body.
            # These files are read as Git objects, never executed.
            license_records = []
            for entry in git(directory, "ls-tree", "-z", base).split(b"\0"):
                if not entry:
                    continue
                meta, name_bytes = entry.split(b"\t", 1)
                mode, kind, oid = meta.decode().split()
                name = name_bytes.decode("utf-8", errors="replace")
                if kind != "blob" or mode not in {"100644", "100755"} or not name.lower().startswith(("license", "licence", "copying", "notice")):
                    continue
                try:
                    if int(git(directory, "cat-file", "-s", oid)) > 1_000_000:
                        raise ValueError("License byte ceiling exceeded")
                    body = git(directory, "cat-file", "blob", oid)
                    if sha1(f"blob {len(body)}\0".encode() + body).hexdigest() != oid:
                        raise ValueError("License Git blob integrity mismatch")
                    location = Path("licenses") / repository.replace("/", "__") / base / name
                    (output / location).parent.mkdir(parents=True, exist_ok=True)
                    (output / location).write_bytes(body)
                    license_records.append({"source_path": name, "artifact": location.as_posix(), "git_blob": oid, "sha256": sha256(body).hexdigest()})
                except (ValueError, subprocess.TimeoutExpired) as error:
                    failures.append({"repository": repository, "base_commit": base, "path": name, "status": "license_fetch_failed", "error": str(error)})
            licenses.append({"repository": repository, "base_commit": base, "files": license_records})
            for path in paths:
                relative = PurePosixPath(path)
                if relative.is_absolute() or ".." in relative.parts or not path.endswith(".py"):
                    failures.append({"repository": repository, "path": path, "status": "invalid_source_path"})
                    continue
                try:
                    spec = f"{base}:{path}"
                    oid = git(directory, "rev-parse", spec).decode().strip()
                    size = int(git(directory, "cat-file", "-s", oid))
                    if not 0 < size <= 1_000_000 or total + size > source_limit:
                        raise ValueError("Source byte ceiling exceeded")
                    body = git(directory, "cat-file", "blob", oid)
                    if sha1(f"blob {len(body)}\0".encode() + body).hexdigest() != oid:
                        raise ValueError("Git blob integrity mismatch")
                    if sum(p.stat().st_size for p in Path(directory).rglob("*") if p.is_file()) > object_limit:
                        raise ValueError("Temporary Git object ceiling exceeded")
                    text = body.decode("utf-8")
                    body_hash = sha256(body).hexdigest()
                    matched = [r for r in traces if path in r["candidate_paths"]]
                    records.append({"repository": repository, "base_commit": base, "path": path, "git_blob": oid,
                                    "source_sha256": body_hash, "text": text, "split": split,
                                    "verified_checkpoint_source": True, "source_state": "exact-base; read-only prefix",
                                    "source_license": "see pinned repository LICENSE; dataset CC-BY-4.0 does not replace source license",
                                    "license_artifacts": license_records,
                                    "task_ids": sorted({r["instance_id"] for r in matched}),
                                    "checkpoints": [{k: r[k] for k in ("instance_id", "prefix_sha256", "trajectory_sha256", "checkpoint_step", "task", "query")} for r in matched]})
                    total += len(body)
                    joined.update(r["trajectory_sha256"] for r in matched)
                except (ValueError, UnicodeError, subprocess.TimeoutExpired) as error:
                    failures.append({"repository": repository, "base_commit": base, "path": path,
                                     "status": "body_join_failed", "error": str(error)})
    # Exact duplicates must stay together even across repositories. Quarantine
    # cross-partition groups rather than moving data after observing outcomes.
    splits = {}
    for row in records:
        splits.setdefault(row["source_sha256"], set()).add(row["split"])
    conflicts = {h for h, values in splits.items() if len(values) > 1}
    accepted = [r for r in records if r["source_sha256"] not in conflicts]
    corpus = output / "corpus.jsonl"
    corpus.write_text("".join(json.dumps(r) + "\n" for r in accepted))
    manifest.update(body_records=len(accepted), source_bytes=total,
                    joined_trajectories=len(joined), audited_trajectories=len(rows),
                    unique_tasks=len({t for r in accepted for t in r["task_ids"]}),
                    unique_repositories=len({r["repository"] for r in accepted}),
                    split_sources=dict(Counter(r["split"] for r in accepted)),
                    duplicate_groups_quarantined=sorted(conflicts), failures=failures,
                    corpus_sha256=sha256(corpus.read_bytes()).hexdigest(), licenses=licenses,
                    status="verified small source-body shard; insufficient alone for planned 10–50M source-token pretraining")
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--partition-lock", type=Path, default=PARTITIONS)
    parser.add_argument("--source-limit-mib", type=int, default=64)
    args = parser.parse_args()
    print(json.dumps(collect(args.audit, args.output, partition_lock=args.partition_lock,source_limit=args.source_limit_mib<<20)))
