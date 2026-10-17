"""Bounded auxiliary source corpus at already-audited checkpoint revisions.

Archives are streamed as data, never extracted or executed. Every included body
is checked against a Git tree's blob ID. Source licenses accompany the corpus.
This expands source-only representation supervision, not intervention labels.
"""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha1, sha256
import io
import json
from pathlib import Path, PurePosixPath
import tarfile
import tempfile
import urllib.request
import urllib.parse

from bench.neural.collect_sources import PARTITIONS, git, partition


def expand(shard, output, *, source_limit=128 << 20, download_limit=256 << 20, partition_lock=PARTITIONS):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    lock_bytes = Path(partition_lock).read_bytes()
    lock = json.loads(lock_bytes)
    shard_rows = [json.loads(line) for line in Path(shard).read_text().splitlines() if line.strip()]
    groups = {(r["repository"], r["base_commit"]): r["split"] for r in shard_rows}
    rows, repositories, total_source, downloaded = [], [], 0, 0
    for (repo, base), split in sorted(groups.items()):
        if split != partition(repo, lock) or split not in {"train", "validation"}:
            raise ValueError("Corpus repository partition changed")
        with tempfile.TemporaryDirectory(prefix="contextfish-source-tree-") as directory:
            git(directory, "init", "--bare", "--quiet")
            git(directory, "remote", "add", "origin", f"https://github.com/{repo}.git")
            git(directory, "fetch", "--quiet", "--depth=1", "--filter=blob:none", "origin", base)
            tree = git(directory, "ls-tree", "-rz", base)
            blobs = {}
            for entry in tree.split(b"\0"):
                if not entry:
                    continue
                meta, path = entry.split(b"\t", 1)
                mode, kind, oid = meta.decode().split()
                if kind == "blob" and mode in {"100644", "100755"}:
                    blobs[path.decode("utf-8")] = oid
        url = f"https://codeload.github.com/{repo}/tar.gz/{base}"
        with urllib.request.urlopen(url, timeout=90) as response:
            archive = response.read(min(64 << 20, download_limit - downloaded) + 1)
        downloaded += len(archive)
        if len(archive) > 64 << 20 or downloaded > download_limit:
            raise ValueError("Compressed source collection ceiling exceeded")
        licenses, accepted, expanded, recovered, omitted = [], 0, 0, [], 0
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as stream:
            for member in stream:
                expanded += member.size
                if expanded > 512 << 20:
                    raise ValueError("Repository expanded-byte ceiling exceeded")
                path = PurePosixPath(member.name)
                relative = str(PurePosixPath(*path.parts[1:]))
                if path.is_absolute() or ".." in path.parts or not member.isfile() or relative not in blobs:
                    continue
                is_license = path.name.lower().startswith(("license", "copying", "notice"))
                if not is_license and (path.suffix != ".py" or any(p.lower() in {"vendor", "vendored", "third_party", "node_modules", ".venv"} for p in path.parts)):
                    continue
                if not 0 < member.size <= 1_000_000:
                    continue
                raw = stream.extractfile(member).read()
                oid = sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
                if oid != blobs[relative]:
                    # GitHub archives can apply export-subst attributes. Recover
                    # the original blob; never fit transformed archive contents.
                    raw_url = f"https://raw.githubusercontent.com/{repo}/{base}/" + urllib.parse.quote(relative)
                    with urllib.request.urlopen(raw_url, timeout=30) as response:
                        raw = response.read(1_000_001)
                    oid = sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
                    if len(raw) > 1_000_000 or oid != blobs[relative]:
                        raise ValueError(f"Source integrity mismatch: {repo}@{base}:{relative}")
                    recovered.append(relative)
                if is_license:
                    location = output / "licenses" / repo.replace("/", "__") / relative
                    location.parent.mkdir(parents=True, exist_ok=True)
                    location.write_bytes(raw)
                    licenses.append({"path": relative, "git_blob": oid, "sha256": sha256(raw).hexdigest()})
                    continue
                try:
                    text = raw.decode("utf-8")
                except UnicodeError:
                    continue
                if total_source + len(raw) > source_limit:
                    omitted += 1
                    continue
                total_source += len(raw)
                rows.append({"repository": repo, "base_commit": base, "path": relative, "git_blob": oid,
                             "source_sha256": sha256(raw).hexdigest(), "text": text, "split": split,
                             "verified_checkpoint_source": True, "source_state": "exact audited checkpoint base; auxiliary source-only training",
                             "task_ids": [], "supervision": "source-only; no claim this file was observed/relevant in a trajectory"})
                accepted += 1
        repositories.append({"repository": repo, "base_commit": base, "split": split, "files": accepted,
                             "archive_url": url, "archive_sha256": sha256(archive).hexdigest(), "licenses": licenses,
                             "archive_transform_original_blobs_recovered": recovered,
                             "bodies_omitted_by_retention_limit": omitted})
    groups = {}
    for row in rows:
        groups.setdefault(row["source_sha256"], []).append(row)
    conflicts = [h for h, group in groups.items() if len({r["split"] for r in group}) > 1]
    # One representative per identical body, with all source provenance retained.
    accepted = []
    for h, group in sorted(groups.items()):
        if h in conflicts:
            continue
        row = dict(group[0])
        row["duplicate_sources"] = [{k: r[k] for k in ("repository", "base_commit", "path", "git_blob")} for r in group]
        accepted.append(row)
    corpus = output / "corpus.jsonl"
    corpus.write_text("".join(json.dumps(r) + "\n" for r in accepted))
    manifest = {"schema": "contextfish.auxiliary-source-corpus.v1", "input_shard_sha256": sha256(Path(shard).read_bytes()).hexdigest(),
                "partition_lock_sha256": sha256(lock_bytes).hexdigest(), "repositories": repositories,
                "source_byte_limit": source_limit, "compressed_download_byte_limit": download_limit,
                "source_bytes_before_deduplication": total_source, "compressed_bytes": downloaded,
                "unique_bodies": len(accepted), "split_sources": dict(Counter(r["split"] for r in accepted)),
                "cross_partition_duplicate_groups_quarantined": len(conflicts), "corpus_sha256": sha256(corpus.read_bytes()).hexdigest(),
                "future_patches_or_grades_read": False, "training_target": "source-only self-supervised representation; no utility labels"}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(expand(args.shard, args.output)))
