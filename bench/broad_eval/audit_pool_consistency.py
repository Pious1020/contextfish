"""Audit recorded pools from their persisted, pre-agent index caches.

Reads pack/run/manifest/index artifacts only; never implementation patches.
Loads the exact index cache from the raw workspace when retained, or from a
verified compact_attempts.py archive when source trees were pruned. Does not
rerank, regenerate model trials, or alter frozen benchmark sources.
"""
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import argparse
import hashlib
import importlib.util
import io
import json
from pathlib import Path, PurePosixPath
import stat
import sys
import tarfile
import tempfile

from contextfish.evaluation import _SOURCE_FIELDS, pool_fingerprint


ROOT = Path(__file__).resolve().parents[2]
RUNS_ROOT = ROOT / "runs/broad-eval"
INDEX_CACHE_RELATIVE = PurePosixPath("workspace/.git/contextfish/index-v1.json")
ARCHIVE_NAME = "workspace-grader.tar.gz"
ARCHIVE_MANIFEST_NAME = "workspace-grader.manifest.json"
ARCHIVE_SCHEMA = "contextfish.broad-eval-compacted-trees.v1"
TREE_ROOTS = ["workspace", "grader_checkout"]
MAX_INDEX_CACHE_BYTES = 128 * 1024 * 1024
SEMANTIC_DOCUMENT_SOURCE = ROOT / "experiments/evaluators-v3/semantic/score_cli.py"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _is_sha256(value):
    return (
        isinstance(value, str) and len(value) == 64
        and all(character in "0123456789abcdef" for character in value.lower())
    )


def _read_regular_file(path, *, required=False):
    """Read one file without following a symlink; missing optional files return None."""
    path = Path(path)
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        if required:
            raise ValueError(f"required evidence file is missing: {path}")
        return None
    if stat.S_ISLNK(mode) or not stat.S_ISREG(mode):
        raise ValueError(f"evidence path is not a regular non-symlink file: {path}")
    return path.read_bytes()


def _read_raw_index_cache(arm):
    """Read the raw cache only through regular, non-symlink path components."""
    current = Path(arm)
    for part in INDEX_CACHE_RELATIVE.parts[:-1]:
        current = current / part
        try:
            mode = current.lstat().st_mode
        except FileNotFoundError:
            return None
        if stat.S_ISLNK(mode) or not stat.S_ISDIR(mode):
            raise ValueError(f"raw cache parent is not a regular directory: {current}")
    cache_path = current / INDEX_CACHE_RELATIVE.parts[-1]
    data = _read_regular_file(cache_path)
    if data is None:
        return None
    if len(data) > MAX_INDEX_CACHE_BYTES:
        raise ValueError(f"raw index cache exceeds {MAX_INDEX_CACHE_BYTES} bytes")
    return data


def _read_archived_index_cache(arm, attempt_arm):
    """Read only the exact index cache member after archive and entry checks.

    The compactor's archive digest anchors the tar bytes to its manifest. The
    exact source_inventory entry then anchors the selected member's extracted
    bytes. No tree is extracted and other member contents are never parsed.
    """
    arm = Path(arm)
    archive_path = arm / ARCHIVE_NAME
    manifest_path = arm / ARCHIVE_MANIFEST_NAME
    try:
        archive_mode = archive_path.lstat().st_mode
    except FileNotFoundError:
        archive_mode = None
    manifest_bytes = _read_regular_file(manifest_path)
    if archive_mode is None and manifest_bytes is None:
        raise ValueError("raw index cache and compacted source archive are both missing")
    if archive_mode is None or manifest_bytes is None:
        raise ValueError("compacted source archive and manifest are an incomplete pair")
    if stat.S_ISLNK(archive_mode) or not stat.S_ISREG(archive_mode):
        raise ValueError(f"compacted archive is not a regular non-symlink file: {archive_path}")

    manifest_sha256 = _sha256(manifest_bytes)
    try:
        manifest = json.loads(manifest_bytes)
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"compacted archive manifest is invalid: {type(exc).__name__}") from exc
    if not isinstance(manifest, dict):
        raise ValueError("compacted archive manifest is not an object")
    if (
        manifest.get("schema") != ARCHIVE_SCHEMA
        or manifest.get("attempt_arm") != attempt_arm
        or manifest.get("archive") != ARCHIVE_NAME
        or manifest.get("tree_roots") != TREE_ROOTS
    ):
        raise ValueError("compacted archive manifest identity or schema mismatch")

    expected_archive_sha = manifest.get("archive_sha256")
    archive_sha256 = _sha256_file(archive_path)
    if not _is_sha256(expected_archive_sha) or archive_sha256 != expected_archive_sha:
        raise ValueError("compacted archive digest does not match its manifest")

    inventory = manifest.get("source_inventory")
    if not isinstance(inventory, list):
        raise ValueError("compacted archive manifest has no source inventory")
    matching_entries = [
        item for item in inventory
        if isinstance(item, dict) and item.get("path") == INDEX_CACHE_RELATIVE.as_posix()
    ]
    if len(matching_entries) != 1:
        raise ValueError("compacted archive inventory must contain exactly one index cache entry")
    expected = matching_entries[0]
    expected_cache_sha = expected.get("sha256")
    expected_size = expected.get("size")
    if (
        expected.get("type") != "file"
        or not _is_sha256(expected_cache_sha)
        or isinstance(expected_size, bool)
        or not isinstance(expected_size, int)
        or not 0 <= expected_size <= MAX_INDEX_CACHE_BYTES
    ):
        raise ValueError("compacted archive index cache entry is invalid")
    root_entries = {item.get("path"): item.get("type") for item in inventory if isinstance(item, dict)}
    if any(root_entries.get(name) != "directory" for name in TREE_ROOTS):
        raise ValueError("compacted archive manifest omits a required tree root")

    member_name = INDEX_CACHE_RELATIVE.as_posix()
    try:
        with tarfile.open(archive_path, mode="r:gz") as archive:
            members = [member for member in archive.getmembers() if member.name.rstrip("/") == member_name]
            if len(members) != 1:
                raise ValueError("compacted archive must contain exactly one index cache member")
            member = members[0]
            if not member.isfile() or member.size != expected_size:
                raise ValueError("compacted archive index cache member type or size mismatch")
            source = archive.extractfile(member)
            if source is None:
                raise ValueError("compacted archive index cache payload is missing")
            with source:
                chunks = []
                remaining = expected_size + 1
                while remaining:
                    block = source.read(min(1024 * 1024, remaining))
                    if not block:
                        break
                    chunks.append(block)
                    remaining -= len(block)
                data = b"".join(chunks)
    except (OSError, tarfile.TarError) as exc:
        raise ValueError(f"compacted archive cannot be read: {type(exc).__name__}") from exc
    extracted_sha = _sha256(data)
    if len(data) != expected_size or extracted_sha != expected_cache_sha:
        raise ValueError("extracted index cache bytes do not match the manifest inventory entry")
    evidence = {
        "source": "verified_compactor_archive",
        "cache_path_inside_archive": member_name,
        "cache_sha256": extracted_sha,
        "cache_size_bytes": len(data),
        "expected_cache_sha256": expected_cache_sha,
        "archive_path": ARCHIVE_NAME,
        "archive_sha256": archive_sha256,
        "archive_manifest_path": ARCHIVE_MANIFEST_NAME,
        "archive_manifest_sha256": manifest_sha256,
        "archive_manifest_schema": manifest.get("schema"),
        "archive_manifest_attempt_arm": manifest.get("attempt_arm"),
    }
    return data, evidence


def load_index_cache(arm, attempt_arm):
    """Return index bytes and provenance evidence, using raw bytes or archive fallback."""
    arm = Path(arm)
    raw = _read_raw_index_cache(arm)
    if raw is not None:
        evidence = {
            "source": "raw_workspace_cache",
            "cache_path": INDEX_CACHE_RELATIVE.as_posix(),
            "cache_sha256": _sha256(raw),
            "cache_size_bytes": len(raw),
            "archive_fallback_used": False,
        }
        return raw, evidence
    data, evidence = _read_archived_index_cache(arm, attempt_arm)
    evidence["archive_fallback_used"] = True
    return data, evidence


def reconstruct_candidates(pack, index):
    snippets = {candidate["id"]: candidate for candidate in index["snippets"]}
    candidates = []
    for compact in pack["selection_problem"]["candidates"]:
        source = snippets[compact["id"]]
        candidate = {key: deepcopy(source[key]) for key in _SOURCE_FIELDS if key in source}
        for key in ("cost", "mandatory", "conflicts"):
            candidate[key] = deepcopy(compact[key])
        candidates.append(candidate)
    return candidates


def _read_run_manifest(folder, run):
    raw_path = Path(run["manifest_path"])
    path = raw_path if raw_path.is_absolute() else ROOT / raw_path
    manifest_bytes = _read_regular_file(path, required=True)
    manifest_sha256 = _sha256(manifest_bytes)
    expected_sha256 = run.get("manifest_sha256")
    if not _is_sha256(expected_sha256) or manifest_sha256 != expected_sha256:
        raise ValueError("run manifest bytes do not match run.json manifest_sha256")
    try:
        manifest = json.loads(manifest_bytes)
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"run manifest is invalid: {type(exc).__name__}") from exc
    return manifest, str(path), manifest_sha256


def load(phase, task, arm):
    folder = RUNS_ROOT / phase / task
    matches = list((folder / "attempts" / task / "attempt-001").glob(f"*-{arm}/pack.json"))
    if not matches:
        return None
    if len(matches) != 1:
        raise ValueError(f"expected one pack for {phase}/{task}/{arm}, found {len(matches)}")
    pack_path = matches[0]
    arm_path = pack_path.parent
    run = read(folder / "run.json")
    manifest, manifest_path, manifest_sha256 = _read_run_manifest(folder, run)
    task_record = next(record for record in manifest["tasks"] if record["id"] == task)
    attempt_arm = arm_path.resolve().relative_to(RUNS_ROOT.resolve()).as_posix()
    index_bytes, index_evidence = load_index_cache(arm_path, attempt_arm)
    try:
        index = json.loads(index_bytes)
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"persisted index cache is invalid: {type(exc).__name__}") from exc
    if not isinstance(index, dict) or not isinstance(index.get("snippets"), list):
        raise ValueError("persisted index cache has no snippets array")
    cache_metadata = {
        key: index.get(key) for key in ("schema", "repo", "indexer_version")
        if isinstance(index.get(key), (str, int, float, bool)) or index.get(key) is None
    }
    pack = read(pack_path)
    candidates = reconstruct_candidates(pack, index)
    actual = pack["candidate_pool_sha256"]
    reconstructed = pool_fingerprint(candidates)
    return {
        "candidates": {candidate["id"]: candidate for candidate in candidates},
        "pool_sha256": actual,
        "reconstructed_sha256": reconstructed,
        "reconstruction_matches": actual == reconstructed,
        "manifest_sha256": manifest_sha256,
        "manifest_path": str(Path(manifest_path).relative_to(ROOT)) if Path(manifest_path).is_relative_to(ROOT) else manifest_path,
        "task": task_record,
        "pack_path": str(pack_path.relative_to(ROOT)),
        "index_sha256": index_evidence["cache_sha256"],
        "index_evidence": index_evidence,
        "index_cache_metadata": cache_metadata,
    }


_SEMANTIC_DOCUMENT_FUNCTION = None
_SEMANTIC_DOCUMENT_SOURCE_SHA256 = None


def _semantic_document_builder():
    """Import only the frozen string-serialization helper; score() is not called."""
    global _SEMANTIC_DOCUMENT_FUNCTION, _SEMANTIC_DOCUMENT_SOURCE_SHA256
    if _SEMANTIC_DOCUMENT_FUNCTION is not None:
        return _SEMANTIC_DOCUMENT_FUNCTION, _SEMANTIC_DOCUMENT_SOURCE_SHA256
    source_bytes = SEMANTIC_DOCUMENT_SOURCE.read_bytes()
    source_sha256 = _sha256(source_bytes)
    spec = importlib.util.spec_from_file_location("contextfish_frozen_semantic_score_cli", SEMANTIC_DOCUMENT_SOURCE)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot import frozen semantic score_cli")
    module = importlib.util.module_from_spec(spec)
    previous_no_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous_no_bytecode
    builder = getattr(module, "_document", None)
    if not callable(builder):
        raise RuntimeError("frozen semantic score_cli has no callable _document")
    _SEMANTIC_DOCUMENT_FUNCTION = builder
    _SEMANTIC_DOCUMENT_SOURCE_SHA256 = source_sha256
    return builder, source_sha256


def compare_semantic_documents(baseline, treatment):
    """Compare exact score_cli document strings; retain only IDs and hashes."""
    builder, source_sha256 = _semantic_document_builder()
    common = sorted(baseline.keys() & treatment.keys())
    differences = []
    for candidate_id in common:
        before = builder(baseline[candidate_id])
        after = builder(treatment[candidate_id])
        if before != after:
            differences.append({
                "candidate_id": candidate_id,
                "baseline_document_sha256": _sha256(before.encode("utf-8")),
                "treatment_document_sha256": _sha256(after.encode("utf-8")),
            })
    return {
        "status": "compared_exact_serialized_document_strings",
        "document_builder": "frozen score_cli._document",
        "document_builder_path": str(SEMANTIC_DOCUMENT_SOURCE.relative_to(ROOT)),
        "document_builder_source_sha256": source_sha256,
        "common_candidate_count": len(common),
        "documents_compared": len(common),
        "differing_document_count": len(differences),
        "differing_candidate_ids": [item["candidate_id"] for item in differences],
        "differing_document_sha256": differences,
        "raw_document_text_recorded": False,
        "tokenizer_or_model_loaded": False,
        "token_truncation_checked": False,
    }


def _cache_loader_self_test():
    """Synthetic raw/archive reconstruction parity and extracted-byte corruption check."""
    index_bytes = json.dumps({
        "schema": "contextfish.index.v1",
        "repo": "/synthetic/workspace",
        "indexer_version": "synthetic-v1",
        "snippets": [{
            "id": "s-synthetic",
            "path": "sample.py",
            "start_line": 1,
            "end_line": 1,
            "text": "value = 7",
            "sha256": "source-digest",
            "kind": "function",
            "symbols": ["value"],
        }],
    }, sort_keys=True, separators=(",", ":")).encode("utf-8")
    pack = {"selection_problem": {"candidates": [{
        "id": "s-synthetic", "cost": 4, "mandatory": False, "conflicts": [],
    }]}}
    arm_relative = "phase-a/synthetic/attempts/synthetic/attempt-001/ordinary"
    with tempfile.TemporaryDirectory(prefix="contextfish-pool-cache-selftest-") as temp:
        arm = Path(temp) / "runs" / Path(*PurePosixPath(arm_relative).parts)
        raw_cache = arm.joinpath(*INDEX_CACHE_RELATIVE.parts)
        raw_cache.parent.mkdir(parents=True)
        raw_cache.write_bytes(index_bytes)
        raw_loaded, raw_evidence = load_index_cache(arm, arm_relative)
        raw_candidates = reconstruct_candidates(pack, json.loads(raw_loaded))
        raw_fingerprint = pool_fingerprint(raw_candidates)
        if raw_evidence["source"] != "raw_workspace_cache":
            raise AssertionError("synthetic raw cache did not use the raw source")

        import shutil
        shutil.rmtree(arm / "workspace")
        archive_path = arm / ARCHIVE_NAME
        manifest_path = arm / ARCHIVE_MANIFEST_NAME

        def write_archive(cache_content, *, expected_content):
            with tarfile.open(archive_path, mode="w:gz") as archive:
                for dirname in ("workspace", "workspace/.git", "workspace/.git/contextfish", "grader_checkout"):
                    info = tarfile.TarInfo(dirname)
                    info.type = tarfile.DIRTYPE
                    info.mode = 0o755
                    archive.addfile(info)
                info = tarfile.TarInfo(INDEX_CACHE_RELATIVE.as_posix())
                info.size = len(cache_content)
                info.mode = 0o644
                archive.addfile(info, io.BytesIO(cache_content))
            archive_sha256 = _sha256_file(archive_path)
            manifest = {
                "schema": ARCHIVE_SCHEMA,
                "attempt_arm": arm_relative,
                "archive": ARCHIVE_NAME,
                "archive_sha256": archive_sha256,
                "tree_roots": TREE_ROOTS,
                "source_inventory": [
                    {"path": "workspace", "type": "directory"},
                    {"path": "workspace/.git", "type": "directory"},
                    {"path": "workspace/.git/contextfish", "type": "directory"},
                    {"path": "grader_checkout", "type": "directory"},
                    {
                        "path": INDEX_CACHE_RELATIVE.as_posix(),
                        "type": "file",
                        "size": len(expected_content),
                        "sha256": _sha256(expected_content),
                    },
                ],
            }
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

        write_archive(index_bytes, expected_content=index_bytes)
        archive_loaded, archive_evidence = load_index_cache(arm, arm_relative)
        archive_candidates = reconstruct_candidates(pack, json.loads(archive_loaded))
        archive_fingerprint = pool_fingerprint(archive_candidates)
        if archive_loaded != raw_loaded or archive_fingerprint != raw_fingerprint:
            raise AssertionError("raw and archived cache reconstruction differ")
        if archive_evidence["source"] != "verified_compactor_archive":
            raise AssertionError("synthetic archive cache did not use verified archive fallback")

        # Update the archive digest to match a deliberately corrupted tarball,
        # but retain the original inventory entry hash. This reaches and tests
        # the extracted-cache hash check rather than the outer archive check.
        corrupt = b"X" + index_bytes[1:]
        write_archive(corrupt, expected_content=index_bytes)
        try:
            load_index_cache(arm, arm_relative)
        except ValueError as exc:
            if "extracted index cache bytes" not in str(exc):
                raise AssertionError(f"corrupt cache failed at the wrong check: {exc}") from exc
        else:
            raise AssertionError("corrupt extracted cache was accepted")
    return {
        "raw_archive_reconstruction_identical": True,
        "corrupt_extracted_cache_rejected": True,
        "raw_cache_sha256": raw_evidence["cache_sha256"],
        "archive_cache_sha256": archive_evidence["cache_sha256"],
        "synthetic_only": True,
    }


def audit():
    plan = read(ROOT / "bench/broad_eval/phase-b-plan.json")
    rows = []
    load_errors = []
    for entry in plan["tasks"]:
        if not entry["eligible"]:
            continue
        task = entry["id"]
        try:
            baseline = load("phase-a", task, "greedy-structure")
        except Exception as exc:
            load_errors.append({"phase": "phase-a", "task_id": task, "arm": "greedy-structure",
                                "error_type": type(exc).__name__, "error": str(exc)})
            continue
        if not baseline:
            continue
        for arm in ("greedy-spans_v3", "greedy-semantic_v3"):
            try:
                treatment = load("phase-b", task, arm)
            except Exception as exc:
                load_errors.append({"phase": "phase-b", "task_id": task, "arm": arm,
                                    "error_type": type(exc).__name__, "error": str(exc)})
                continue
            if not treatment:
                continue
            a, b = baseline["candidates"], treatment["candidates"]
            common = a.keys() & b.keys()
            changes = Counter(k for ident in common for k in _SOURCE_FIELDS
                              if a[ident].get(k) != b[ident].get(k))
            ca, cb = deepcopy(list(a.values())), deepcopy(list(b.values()))
            for candidate in ca + cb:
                if isinstance(candidate.get("symbols"), list):
                    candidate["symbols"] = sorted(candidate["symbols"])
            semantic_documents = (
                compare_semantic_documents(a, b)
                if arm == "greedy-semantic_v3"
                else {"status": "not_applicable_for_nonsemantic_arm"}
            )
            rows.append({
                "task_id": task, "arm": arm,
                "baseline": {k: v for k, v in baseline.items() if k not in ("task", "candidates")},
                "treatment": {k: v for k, v in treatment.items() if k not in ("task", "candidates")},
                "baseline_candidate_count": len(a), "treatment_candidate_count": len(b),
                "common_candidate_count": len(common),
                "candidate_ids_identical": a.keys() == b.keys(),
                "protected_field_difference_counts": dict(changes),
                "symbol_order_canonicalized_fingerprints_equal": pool_fingerprint(ca) == pool_fingerprint(cb),
                "semantic_document_comparison": semantic_documents,
                "task_field_differences": sorted(k for k in baseline["task"].keys() | treatment["task"].keys()
                                                 if baseline["task"].get(k) != treatment["task"].get(k)),
                "original_pool_fingerprints_equal": baseline["pool_sha256"] == treatment["pool_sha256"],
            })
    return {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "pairs": rows,
        "load_errors": load_errors,
        "notes": [
            "Original pool fingerprints are retained; symbol-order canonicalization is diagnostic only and does not define inference equivalence.",
            "Index cache bytes are read directly from the raw workspace or, after source-tree pruning, from one verified archive member whose extracted SHA256 matches the compactor manifest inventory.",
            "The run manifest bytes must match the manifest_sha256 recorded in run.json before task metadata is accepted.",
            "Index cache source SHA256, archive/manifest hashes when used, and index schema/repo/indexer metadata are recorded with each reconstruction.",
            "Semantic document comparison hashes the exact strings returned by frozen score_cli._document; no raw document text, tokenizer, or model is loaded.",
            "Serialized document string differences do not establish tokenized-input or score differences because document token truncation is not evaluated.",
            "Phase-B Sphinx 10325 uses the later master manifest; historical Phase-C v1/v2 were also registered to that later input. Phase-C v3 uses the actual Phase-A ready03 manifest for Sphinx 10325.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true",
                        help="run synthetic raw/archive cache loading checks; do not scan campaign outputs")
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(_cache_loader_self_test(), sort_keys=True))
        return 0
    output = ROOT / "bench/broad_eval/proposal-audit/pool-consistency.json"
    result = audit()
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "pairs": len(result["pairs"]),
                      "load_errors": len(result["load_errors"]),
                      "all_reconstructions_match": all(p[s]["reconstruction_matches"] for p in result["pairs"]
                                                       for s in ("baseline", "treatment")),
                      "candidate_id_mismatch_pairs": sum(not p["candidate_ids_identical"] for p in result["pairs"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
