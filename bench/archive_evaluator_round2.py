"""Create an append-only, portable evidence bundle for evaluator-loop round two.

The source snapshot is taken only after the explicit round-two freeze marker is
present. Native attempt artifacts are scanned only after the parent confirms
the full batch complete. Worktrees are omitted; their file hashes are kept.
This module uses only the Python standard library and never runs model jobs.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import platform
from pathlib import Path, PurePosixPath
import stat
import subprocess
import sys
import tarfile
import zipfile
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping


ROOT = Path(__file__).resolve().parents[1]
RUN_ROOT = ROOT / "runs/evaluator-loop"
ROUND2_RUN_ROOT = RUN_ROOT / "round2-coding"
SPECS_ROOT = ROOT / "docs/evidence/evaluator-loop/round2-specs"
EVIDENCE_ROOT = ROOT / "docs/evidence/evaluator-loop/round2"
FREEZE_PATH = RUN_ROOT / "round2-freeze.json"
PLAN_PATH = RUN_ROOT / "round2-coding-plan.json"
PROSPECTIVE_PLAN_PATH = RUN_ROOT / "round2-prospective-plan.json"
EXPORTER_PATH = ROOT / "bench/archive_evaluator_round2.py"
SKIP_DIRS = {".git", ".venv", "__pycache__", "target", "node_modules", ".mypy_cache", ".pytest_cache"}
ATTEMPT_FILES = {"agent.json", "record.json", "request.json", "prompt.md", "patch.diff", "pack.md"}
LOG_PREFIXES = ("runner", "test", "grader", "lint", "apply")
SEMANTIC_PROBE_ROOT = ROOT / "docs/evidence/evaluator-loop/chess-semantics-probe/round1-2026-10-13"
SEMANTIC_PROBE_REFERENCES = (
    "plan.json",
    "report.json",
    "source-pack-summary.json",
    "tactical-summary.json",
)
OPTIONAL_WHEEL = Path("/tmp/contextfish-round2-wheel/contextfish-0.1.0-py3-none-any.whl")
PRETRAINED_PROBE_ROOT = Path("/tmp/contextfish-pretrained-probe")
PRETRAINED_RESULT_NAMES = ("pairs.json", "result.json", "result-2048.json")
PRETRAINED_METADATA_PATHS = (
    Path("embedding/config.json"),
    Path("model/config.json"),
    Path("model-fa8baa2/config.json"),
)
SELECTOR_ADDENDUM_ARCHIVE = EVIDENCE_ROOT / "frozen-selector.tar.gz"
SELECTOR_ADDENDUM_MANIFEST = EVIDENCE_ROOT / "frozen-selector.manifest.json"
NATIVE_PIPELINE_SHA256 = "d9bb545d0dcef7224464715ec49d87b70c2d7f3047b5b974ff84b0ca90bfcee1"
NATIVE_SELECTOR_SHA256 = "88636d2a4eb80309e04b6db16f7263676d5d86f4eabd21eb60e2056b30ca0a42"
NATIVE_COMBINED_RESULTS = RUN_ROOT / "round2-combined-results.json"
SELECTOR_WHEEL = Path("/tmp/contextfish-round2-wheel/contextfish-0.1.0-py3-none-any.whl")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_json_bytes(value))


def _git_info() -> dict[str, Any]:
    def run(args: list[str]) -> str | None:
        result = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, check=False)
        return result.stdout.strip() if result.returncode == 0 else None

    return {
        "head": run(["git", "rev-parse", "HEAD"]),
        "branch": run(["git", "branch", "--show-current"]),
        "status_porcelain_v1": run(["git", "status", "--porcelain=v1"]),
        "status_branch": run(["git", "status", "--short", "--branch"]),
        "remotes": run(["git", "remote", "-v"]),
    }


def _implementation_fingerprint() -> str:
    sys.path.insert(0, str(ROOT))
    from bench.evaluator_fixtures import implementation_fingerprint

    return implementation_fingerprint(ROOT)


def _freeze_marker() -> dict[str, Any]:
    if not FREEZE_PATH.is_file():
        raise FileNotFoundError(f"round-two freeze marker is not present: {FREEZE_PATH}")
    marker = json.loads(FREEZE_PATH.read_text(encoding="utf-8"))
    if not isinstance(marker, dict):
        raise ValueError("round-two freeze marker must be a JSON object")
    expected = marker.get("implementation_sha256")
    if not isinstance(expected, str) or len(expected) != 64:
        raise ValueError("round-two freeze marker has no SHA-256 implementation fingerprint")
    actual = _implementation_fingerprint()
    if actual != expected:
        raise ValueError(f"live implementation differs from round-two freeze: {actual} != {expected}")
    return marker


def _listed_file_paths() -> list[Path]:
    """Enumerate implementation, test, harness, plan, and frozen input files."""
    paths: set[Path] = set()

    def add_tree(root: Path, suffixes: set[str] | None = None) -> None:
        if not root.is_dir():
            return
        for path in root.rglob("*"):
            if not path.is_file() or path.is_symlink():
                continue
            if any(part in SKIP_DIRS for part in path.relative_to(root).parts):
                continue
            if suffixes is None or path.suffix.lower() in suffixes:
                paths.add(path.resolve())

    add_tree(ROOT / "src/contextfish", {".py"})
    add_tree(ROOT / "tests", {".py"})
    add_tree(ROOT / "bench", {".py", ".json", ".md"})
    add_tree(SPECS_ROOT)
    paths.update(p.resolve() for p in ROOT.glob("LICENSE*") if p.is_file())
    for rel in (
        "README.md",
        "IMPLEMENTATION_CONTRACT.md",
        "MANIFEST.in",
        "pyproject.toml",
        "uv.lock",
        "runs/evaluator-loop/round2-freeze.json",
        "runs/evaluator-loop/round2-prospective-plan.json",
        "runs/evaluator-loop/round2-coding-plan.json",
        "runs/evaluator-loop/round2-coding-old-config.json",
        "runs/evaluator-loop/round2-coding-new-a-config.json",
        "runs/evaluator-loop/round2-coding-new-b-config.json",
        "runs/evaluator-loop/round2-development-screen.log",
        "runs/evaluator-loop/round2-full-tests.log",
        "runs/evaluator-loop/round2-full-tests-final.log",
        "runs/evaluator-loop/round2-public-source-smoke.json",
        "docs/evidence/evaluator-loop/round2/README.md",
    ):
        path = ROOT / rel
        if path.is_file():
            paths.add(path.resolve())
    docs = ROOT / "docs"
    if docs.is_dir():
        paths.update(p.resolve() for p in docs.glob("EVALUATOR*.md") if p.is_file())
    return sorted(paths, key=lambda p: p.relative_to(ROOT).as_posix())


def _file_rows(paths: Iterable[Path]) -> list[dict[str, Any]]:
    return [
        {
            "path": path.relative_to(ROOT).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": _sha256_file(path),
        }
        for path in paths
    ]


def _deterministic_tar_gz(paths: Iterable[Path]) -> bytes:
    raw_tar = io.BytesIO()
    selected = sorted(paths, key=lambda p: p.relative_to(ROOT).as_posix())
    with tarfile.open(fileobj=raw_tar, mode="w", format=tarfile.PAX_FORMAT) as archive:
        for path in selected:
            data = path.read_bytes()
            info = tarfile.TarInfo(path.relative_to(ROOT).as_posix())
            info.size = len(data)
            info.mtime = 0
            info.mode = stat.S_IMODE(path.stat().st_mode)
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            archive.addfile(info, io.BytesIO(data))
    compressed = io.BytesIO()
    with gzip.GzipFile(fileobj=compressed, mode="wb", filename="", mtime=0, compresslevel=9) as stream:
        stream.write(raw_tar.getvalue())
    return compressed.getvalue()


def _selector_source_files() -> list[Path]:
    rust_root = ROOT / "src/contextfish/_rust"
    paths = [rust_root / "Cargo.toml", rust_root / "Cargo.lock", *sorted(rust_root.rglob("*.rs"))]
    if len(paths) != 6 or any(not path.is_file() for path in paths):
        raise ValueError("frozen selector addendum expects Cargo files and four current Rust fingerprint sources")
    return sorted(paths, key=lambda path: path.relative_to(ROOT).as_posix())


def _component_hash_from_archive_bytes(
    files: Mapping[str, bytes],
    relative_names: Iterable[str],
) -> str:
    digest = hashlib.sha256()
    for relative in sorted(relative_names):
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(files[relative])
        digest.update(b"\0")
    return digest.hexdigest()


def _reconstructed_selector_hashes(
    implementation_archive: Path,
    selector_files: Mapping[str, bytes],
) -> dict[str, Any]:
    prefix = "src/contextfish/"
    python_files: dict[str, bytes] = {}
    with tarfile.open(implementation_archive, "r:gz") as archive:
        for member in archive.getmembers():
            if not member.isfile() or not member.name.startswith(prefix):
                continue
            path = PurePosixPath(member.name)
            if path.parent.as_posix() != "src/contextfish" or path.suffix != ".py":
                continue
            stream = archive.extractfile(member)
            if stream is None:
                raise ValueError(f"could not read frozen Python source {member.name}")
            python_files[path.name] = stream.read()

    rust_files: dict[str, bytes] = {}
    for archive_path, content in selector_files.items():
        if not archive_path.startswith(prefix):
            raise ValueError(f"selector addendum path is outside src/contextfish: {archive_path}")
        rust_files[archive_path[len(prefix):]] = content
    required = {"_rust/Cargo.toml", "_rust/Cargo.lock", "_rust/src/lib.rs", "_rust/src/main.rs"}
    if not required.issubset(rust_files):
        raise ValueError(f"selector addendum is missing required authored sources: {sorted(required - rust_files.keys())}")
    pipeline_files = {**python_files, **rust_files}
    pipeline_names = [*python_files, *rust_files]
    selector_names = ["core.py", *rust_files]
    if "core.py" not in python_files:
        raise ValueError("frozen implementation archive is missing src/contextfish/core.py")
    return {
        "python_module_count": len(python_files),
        "selector_file_count": len(rust_files),
        "pipeline_source_sha256": _component_hash_from_archive_bytes(pipeline_files, pipeline_names),
        "selector_source_sha256": _component_hash_from_archive_bytes(pipeline_files, selector_names),
    }


def _native_selector_provenance() -> dict[str, Any]:
    if not NATIVE_COMBINED_RESULTS.is_file():
        raise FileNotFoundError(f"native round-two combined results are missing: {NATIVE_COMBINED_RESULTS}")
    combined = json.loads(NATIVE_COMBINED_RESULTS.read_text(encoding="utf-8"))
    rows = combined.get("records")
    if not isinstance(rows, list) or len(rows) != 16:
        raise ValueError("native round-two combined results must contain the completed 16-row batch")
    combined_identities: set[tuple[str, int, str]] = set()
    for row in rows:
        if not isinstance(row, dict) or row.get("pipeline_source_sha256") != NATIVE_PIPELINE_SHA256:
            raise ValueError("native combined results do not all bind to the expected pipeline fingerprint")
        identity = (str(row.get("task_id")), int(row.get("attempt", -1)), str(row.get("arm")))
        if identity in combined_identities:
            raise ValueError(f"duplicate native combined-result identity: {identity}")
        combined_identities.add(identity)

    record_rows = []
    record_identities: set[tuple[str, int, str]] = set()
    for record_path in sorted(ROUND2_RUN_ROOT.glob("*/attempts/*/attempt-*/*/record.json")):
        record = json.loads(record_path.read_text(encoding="utf-8"))
        implementation = record.get("implementation")
        if not isinstance(implementation, dict):
            raise ValueError(f"native record is missing implementation fingerprint: {record_path}")
        identity = (str(record.get("task_id")), int(record.get("attempt", -1)), str(record.get("arm")))
        if identity in record_identities:
            raise ValueError(f"duplicate native record identity: {identity}")
        record_identities.add(identity)
        if implementation.get("pipeline_source_sha256") != NATIVE_PIPELINE_SHA256:
            raise ValueError(f"native record pipeline fingerprint differs: {record_path}")
        if implementation.get("selector_source_sha256") != NATIVE_SELECTOR_SHA256:
            raise ValueError(f"native record selector fingerprint differs: {record_path}")
        record_rows.append({
            "task_id": identity[0],
            "attempt": identity[1],
            "arm": identity[2],
            "record_path": record_path.relative_to(ROOT).as_posix(),
            "record_sha256": _sha256_file(record_path),
            "pipeline_source_sha256": implementation["pipeline_source_sha256"],
            "selector_source_sha256": implementation["selector_source_sha256"],
        })
    if len(record_rows) != 16 or record_identities != combined_identities:
        raise ValueError("native raw records and completed combined-results identities do not match exactly")
    return {
        "combined_results_path": NATIVE_COMBINED_RESULTS.relative_to(ROOT).as_posix(),
        "combined_results_sha256": _sha256_file(NATIVE_COMBINED_RESULTS),
        "combined_result_count": len(rows),
        "raw_record_count": len(record_rows),
        "records": record_rows,
    }


def _wheel_selector_audit(source_files: Iterable[Path]) -> dict[str, Any]:
    if not SELECTOR_WHEEL.is_file():
        raise FileNotFoundError(f"verified round-two wheel is missing: {SELECTOR_WHEEL}")
    rows = []
    with zipfile.ZipFile(SELECTOR_WHEEL) as wheel:
        names = set(wheel.namelist())
        for source in source_files:
            if "/target/" in source.relative_to(ROOT).as_posix():
                continue
            relative = source.relative_to(ROOT / "src").as_posix()
            wheel_path = relative
            if wheel_path not in names:
                raise ValueError(f"round-two wheel is missing selector source {wheel_path}")
            source_bytes = source.read_bytes()
            wheel_bytes = wheel.read(wheel_path)
            if source_bytes != wheel_bytes:
                raise ValueError(f"round-two wheel selector bytes differ from frozen source {wheel_path}")
            rows.append({
                "source_path": source.relative_to(ROOT).as_posix(),
                "wheel_path": wheel_path,
                "source_sha256": _sha256_bytes(source_bytes),
                "wheel_sha256": _sha256_bytes(wheel_bytes),
                "bytes_match": True,
            })
    if len(rows) != 4:
        raise ValueError("expected exactly four packaged Rust inputs to match the wheel")
    return {
        "wheel_source_path": SELECTOR_WHEEL.as_posix(),
        "wheel_sha256": _sha256_file(SELECTOR_WHEEL),
        "packaged_selector_file_count": len(rows),
        "packaged_sources_match": True,
        "files": rows,
    }


def capture_frozen_selector_addendum() -> dict[str, Any]:
    """Capture Rust inputs omitted from the already immutable 107-file snapshot."""
    marker = _freeze_marker()
    if SELECTOR_ADDENDUM_ARCHIVE.exists() or SELECTOR_ADDENDUM_MANIFEST.exists():
        raise FileExistsError("frozen selector addendum already exists; refusing to overwrite")
    frozen_archive = EVIDENCE_ROOT / "frozen-implementation.tar.gz"
    frozen_manifest_path = EVIDENCE_ROOT / "frozen-implementation.manifest.json"
    if not frozen_archive.is_file() or not frozen_manifest_path.is_file():
        raise FileNotFoundError("the immutable frozen implementation archive is required before capturing the selector addendum")
    frozen_manifest = json.loads(frozen_manifest_path.read_text(encoding="utf-8"))
    if frozen_manifest.get("archive_sha256") != _sha256_file(frozen_archive):
        raise ValueError("the original frozen implementation archive no longer matches its manifest")
    if frozen_manifest.get("freeze_implementation_sha256") != marker["implementation_sha256"]:
        raise ValueError("the original frozen implementation archive belongs to another freeze")
    if frozen_manifest.get("freeze_marker_sha256") != _sha256_file(FREEZE_PATH):
        raise ValueError("the round-two freeze marker changed after original source capture")

    paths = _selector_source_files()
    selector_bytes = {path.relative_to(ROOT).as_posix(): path.read_bytes() for path in paths}
    reconstructed = _reconstructed_selector_hashes(frozen_archive, selector_bytes)
    if reconstructed["pipeline_source_sha256"] != NATIVE_PIPELINE_SHA256:
        raise ValueError(
            "frozen Python archive plus current Rust inputs do not reproduce native pipeline hash: "
            f"{reconstructed['pipeline_source_sha256']} != {NATIVE_PIPELINE_SHA256}"
        )
    if reconstructed["selector_source_sha256"] != NATIVE_SELECTOR_SHA256:
        raise ValueError("frozen Python core plus Rust inputs do not reproduce native selector source hash")
    wheel = _wheel_selector_audit(paths)
    native = _native_selector_provenance()

    archive_data = _deterministic_tar_gz(paths)
    archive_sha = _sha256_bytes(archive_data)
    file_rows = []
    for path in paths:
        rel = path.relative_to(ROOT).as_posix()
        generated = "/target/debug/build/" in rel
        file_rows.append({
            "path": rel,
            "bytes": path.stat().st_size,
            "sha256": _sha256_file(path),
            "source_kind": "generated-build-fingerprint-input" if generated else "authored-or-packaged-selector-source",
            "included_in_wheel": not generated,
        })
    manifest = {
        "schema": "contextfish.evaluator-round2-frozen-selector-addendum.v1",
        "created_at_utc": _utc_now(),
        "archive": SELECTOR_ADDENDUM_ARCHIVE.name,
        "archive_bytes": len(archive_data),
        "archive_sha256": archive_sha,
        "frozen_implementation_archive": {
            "path": frozen_archive.relative_to(ROOT).as_posix(),
            "sha256": _sha256_file(frozen_archive),
            "file_count": len(frozen_manifest.get("files", [])),
        },
        "native_fingerprints": {
            "pipeline_source_sha256": NATIVE_PIPELINE_SHA256,
            "selector_source_sha256": NATIVE_SELECTOR_SHA256,
            "reconstructed_from_frozen_python_and_selector_bytes": reconstructed,
        },
        "native_evidence": native,
        "wheel_verification": wheel,
        "files": file_rows,
        "scope_note": "Four authored/packaged selector inputs are accompanied by two tiny Cargo-generated serde private.rs files because the native pipeline fingerprint recursively hashes every .rs below _rust. The generated files are preserved only to reconstruct the recorded d9bb pipeline fingerprint; Cargo.lock regenerates them during builds.",
        "excluded": ["Rust target binaries", "rlibs", "Cargo caches", "virtual environments", "model weights"],
    }
    SELECTOR_ADDENDUM_ARCHIVE.write_bytes(archive_data)
    _write_json(SELECTOR_ADDENDUM_MANIFEST, manifest)
    return {
        "archive": SELECTOR_ADDENDUM_ARCHIVE.relative_to(ROOT).as_posix(),
        "manifest": SELECTOR_ADDENDUM_MANIFEST.relative_to(ROOT).as_posix(),
        "archive_sha256": archive_sha,
        "file_count": len(file_rows),
        "pipeline_source_sha256": reconstructed["pipeline_source_sha256"],
        "selector_source_sha256": reconstructed["selector_source_sha256"],
        "wheel_packaged_sources_match": wheel["packaged_sources_match"],
    }


def validate_frozen_selector_addendum(implementation_archive: Path) -> dict[str, Any]:
    if not SELECTOR_ADDENDUM_ARCHIVE.is_file() or not SELECTOR_ADDENDUM_MANIFEST.is_file():
        raise FileNotFoundError("frozen selector addendum is missing; capture it before final export")
    manifest = json.loads(SELECTOR_ADDENDUM_MANIFEST.read_text(encoding="utf-8"))
    if manifest.get("archive_sha256") != _sha256_file(SELECTOR_ADDENDUM_ARCHIVE):
        raise ValueError("frozen selector addendum archive failed its recorded SHA-256")
    with tarfile.open(SELECTOR_ADDENDUM_ARCHIVE, "r:gz") as archive:
        archive_bytes = {
            member.name: archive.extractfile(member).read()
            for member in archive.getmembers() if member.isfile() and archive.extractfile(member) is not None
        }
    expected = {row["path"]: row for row in manifest.get("files", [])}
    if set(archive_bytes) != set(expected):
        raise ValueError("frozen selector addendum archive member roster differs from its manifest")
    for path, content in archive_bytes.items():
        row = expected[path]
        if len(content) != row.get("bytes") or _sha256_bytes(content) != row.get("sha256"):
            raise ValueError(f"frozen selector addendum member failed hash/size validation: {path}")
    reconstructed = _reconstructed_selector_hashes(implementation_archive, archive_bytes)
    native_hashes = manifest.get("native_fingerprints", {})
    if reconstructed.get("pipeline_source_sha256") != NATIVE_PIPELINE_SHA256 or reconstructed != native_hashes.get("reconstructed_from_frozen_python_and_selector_bytes"):
        raise ValueError("frozen source archives no longer reconstruct the recorded native pipeline fingerprint")
    if reconstructed.get("selector_source_sha256") != NATIVE_SELECTOR_SHA256:
        raise ValueError("frozen selector source hash differs from native records")
    live_paths = _selector_source_files()
    live_map = {path.relative_to(ROOT).as_posix(): path.read_bytes() for path in live_paths}
    if live_map != archive_bytes:
        raise ValueError("live selector Rust inputs changed after the frozen addendum was captured")
    wheel = _wheel_selector_audit(live_paths)
    if wheel != manifest.get("wheel_verification"):
        raise ValueError("round-two wheel verification no longer matches frozen selector addendum")
    native = _native_selector_provenance()
    if native != manifest.get("native_evidence"):
        raise ValueError("native record evidence changed after frozen selector addendum capture")
    return manifest


def capture_final_freeze() -> dict[str, Any]:
    """Snapshot the implementation and frozen round-two inputs exactly once."""
    marker = _freeze_marker()
    archive_path = EVIDENCE_ROOT / "frozen-implementation.tar.gz"
    manifest_path = EVIDENCE_ROOT / "frozen-implementation.manifest.json"
    if archive_path.exists() or manifest_path.exists():
        if not archive_path.is_file() or not manifest_path.is_file():
            raise ValueError("partial frozen-source snapshot exists; refusing to overwrite it")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("freeze_implementation_sha256") != marker["implementation_sha256"]:
            raise ValueError("existing round-two source snapshot belongs to a different freeze")
        if manifest.get("archive_sha256") != _sha256_file(archive_path):
            raise ValueError("existing round-two source archive failed its recorded SHA-256")
        return {
            "archive": archive_path.relative_to(ROOT).as_posix(),
            "manifest": manifest_path.relative_to(ROOT).as_posix(),
            "archive_sha256": _sha256_file(archive_path),
            "implementation_sha256": marker["implementation_sha256"],
            "already_captured": True,
        }

    paths = _listed_file_paths()
    archive_data = _deterministic_tar_gz(paths)
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    archive_path.write_bytes(archive_data)
    base_provenance = _task_base_provenance()
    license_files = sorted(path.name for path in ROOT.glob("LICENSE*") if path.is_file())
    manifest = {
        "schema": "contextfish.evaluator-round2-source-archive.v1",
        "captured_at_utc": _utc_now(),
        "freeze_marker": FREEZE_PATH.relative_to(ROOT).as_posix(),
        "freeze_marker_sha256": _sha256_file(FREEZE_PATH),
        "freeze_implementation_sha256": marker["implementation_sha256"],
        "current_implementation_sha256_at_capture": _implementation_fingerprint(),
        "archive": archive_path.name,
        "archive_bytes": len(archive_data),
        "archive_sha256": _sha256_bytes(archive_data),
        "git_provenance": _git_info(),
        "upstream_task_bases": base_provenance,
        "project_license": {
            "root_license_files": license_files,
            "declared_in_pyproject": False,
            "status": "Root-level license declaration and file names are recorded; upstream licenses are copied per task in the final native export.",
        },
        "files": _file_rows(paths),
        "hash_scope": "Source, tests, relevant bench harnesses and graders, manifests/configs, round-two fixture specifications, frozen preflight inputs, and evaluator documentation.",
    }
    _write_json(manifest_path, manifest)
    return {
        "archive": archive_path.relative_to(ROOT).as_posix(),
        "manifest": manifest_path.relative_to(ROOT).as_posix(),
        "archive_sha256": manifest["archive_sha256"],
        "implementation_sha256": marker["implementation_sha256"],
        "already_captured": False,
    }


def _task_base_provenance() -> list[dict[str, Any]]:
    plan = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
    result: list[dict[str, Any]] = []
    for run in plan.get("runs", []):
        manifest_rel = run.get("manifest")
        if not isinstance(manifest_rel, str):
            continue
        manifest_path = ROOT / manifest_rel
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for task in manifest.get("tasks", []):
            result.append({
                "task_id": task.get("id"),
                "manifest": manifest_path.relative_to(ROOT).as_posix(),
                "manifest_sha256": _sha256_file(manifest_path),
                "repository": task.get("git_url") or task.get("repo"),
                "base_commit": task.get("base_commit"),
                "issue_reference": manifest.get("source_issue"),
                "split": task.get("split"),
            })
    return result


def _load_plan_and_configs() -> tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, str]]:
    if not PLAN_PATH.is_file():
        raise FileNotFoundError(PLAN_PATH)
    plan = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
    configs: dict[str, dict[str, Any]] = {}
    config_hashes: dict[str, str] = {}
    declared = plan.get("configurations", {})
    if not isinstance(declared, dict):
        raise ValueError("round-two coding plan has no configurations map")
    for name, expected in declared.items():
        path = RUN_ROOT / name
        raw_hash = _sha256_file(path)
        if raw_hash != expected:
            raise ValueError(f"round-two config hash differs from coding plan: {name}")
        configs[name] = json.loads(path.read_text(encoding="utf-8"))
        config_hashes[name] = raw_hash
    return plan, configs, config_hashes


def _safe_relative(value: Any) -> PurePosixPath:
    if not isinstance(value, str):
        raise ValueError("plan paths must be strings")
    path = PurePosixPath(value)
    if path.is_absolute() or not path.parts or any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError(f"unsafe plan path: {value!r}")
    return path


def _expected_native_roster(
    plan: dict[str, Any], configs: Mapping[str, dict[str, Any]],
) -> tuple[set[tuple[str, int, str]], dict[str, dict[str, Any]]]:
    expected: set[tuple[str, int, str]] = set()
    tasks_by_dir: dict[str, dict[str, Any]] = {}
    for run in plan.get("runs", []):
        directory = str(_safe_relative(run.get("directory")).as_posix())
        manifest_rel = _safe_relative(run.get("manifest"))
        manifest = json.loads((ROOT / manifest_rel).read_text(encoding="utf-8"))
        manifest_tasks = manifest.get("tasks", [])
        if not isinstance(manifest_tasks, list) or len(manifest_tasks) != 1:
            raise ValueError(f"round-two task manifest must identify exactly one task: {manifest_rel}")
        task = manifest_tasks[0]
        task_id = task.get("id")
        if not isinstance(task_id, str) or not task_id:
            raise ValueError(f"round-two task manifest has no task ID: {manifest_rel}")
        config_name = run.get("config")
        config = configs.get(config_name) if isinstance(config_name, str) else None
        if not isinstance(config, dict):
            raise ValueError(f"round-two run references unknown config: {config_name}")
        arms = config.get("arms")
        per_arm = config.get("attempts")
        if not isinstance(arms, list) or not arms or not all(isinstance(arm, str) for arm in arms):
            raise ValueError(f"round-two config has invalid arms: {config_name}")
        if isinstance(per_arm, bool) or not isinstance(per_arm, int) or per_arm < 1:
            raise ValueError(f"round-two config has invalid attempts: {config_name}")
        if run.get("attempts") != len(arms) * per_arm:
            raise ValueError(f"round-two plan attempt count disagrees with config: {directory}")
        tasks_by_dir[directory] = {
            "task_id": task_id,
            "run_directory": directory,
            "manifest": manifest_rel.as_posix(),
            "manifest_sha256": _sha256_file(ROOT / manifest_rel),
            "config": config_name,
            "config_sha256": _sha256_file(RUN_ROOT / config_name),
            "attempts_per_arm": per_arm,
            "arms": arms,
            "base_commit": task.get("base_commit"),
            "repository": task.get("git_url") or task.get("repo"),
        }
        for arm in arms:
            for attempt in range(1, per_arm + 1):
                expected.add((task_id, attempt, arm))
    if len(expected) != plan.get("new_agent_attempts_planned"):
        raise ValueError("round-two planned attempt roster does not match new_agent_attempts_planned")
    return expected, tasks_by_dir


def _copy_file(
    source: Path,
    target: Path,
    ledger: list[dict[str, Any]],
    export_root: Path,
    role: str,
) -> None:
    if not source.is_file() or source.is_symlink():
        raise FileNotFoundError(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    data = source.read_bytes()
    target.write_bytes(data)
    try:
        source_name = source.relative_to(ROOT).as_posix()
    except ValueError:
        source_name = source.as_posix()
    ledger.append({
        "path": target.relative_to(export_root).as_posix(),
        "source": source_name,
        "bytes": len(data),
        "sha256": _sha256_bytes(data),
        "role": role,
    })


def _copy_tree(
    source: Path,
    target: Path,
    ledger: list[dict[str, Any]],
    export_root: Path,
    role: str,
) -> int:
    if not source.is_dir():
        return 0
    count = 0
    for path in sorted(source.rglob("*")):
        rel = path.relative_to(source)
        if any(part in SKIP_DIRS for part in rel.parts) or path.is_symlink() or not path.is_file():
            continue
        _copy_file(path, target / rel, ledger, export_root, role)
        count += 1
    return count


def _hash_tree(root: Path) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    total_bytes = 0
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if any(part in SKIP_DIRS for part in rel.parts) or path.is_symlink() or not path.is_file():
            continue
        size = path.stat().st_size
        total_bytes += size
        rows.append({"path": rel.as_posix(), "bytes": size, "sha256": _sha256_file(path)})
    return {"file_count": len(rows), "total_bytes": total_bytes, "files": rows}


def _normalized_usage(record: dict[str, Any] | None, agent: dict[str, Any] | None) -> dict[str, Any]:
    usage: Any = record.get("usage") if isinstance(record, dict) else None
    if not isinstance(usage, dict) and isinstance(agent, dict):
        usage = agent.get("usage")
    if not isinstance(usage, dict):
        return {"status": "not-recorded"}
    raw = usage.get("raw") if isinstance(usage.get("raw"), dict) else {}
    totals = raw.get("totals") if isinstance(raw.get("totals"), dict) else {}

    def integer(value: Any) -> int | None:
        return value if isinstance(value, int) and not isinstance(value, bool) else None

    input_tokens = integer(usage.get("input_tokens"))
    if input_tokens is None:
        input_tokens = integer(totals.get("input_tokens"))
    cached_tokens = integer(usage.get("cached_input_tokens"))
    if cached_tokens is None:
        cached_tokens = integer(totals.get("cached_input_tokens"))
    output_tokens = integer(usage.get("output_tokens"))
    if output_tokens is None:
        output_tokens = integer(totals.get("output_tokens"))
    uncached = integer(totals.get("uncached_input_tokens_if_input_includes_cache"))
    if uncached is None and input_tokens is not None and cached_tokens is not None:
        uncached = max(0, input_tokens - cached_tokens)
    total = integer(usage.get("total_tokens"))
    if total is None and input_tokens is not None and output_tokens is not None:
        total = input_tokens + output_tokens
    turns = raw.get("completed_turns", [])
    return {
        "status": "normalized",
        "source": raw.get("source") or (agent.get("usage_source") if isinstance(agent, dict) else None),
        "completed_turn_count": len(turns) if isinstance(turns, list) else None,
        "input_tokens_reported": input_tokens,
        "cached_input_tokens_reported": cached_tokens,
        "uncached_input_tokens_if_input_includes_cache": uncached,
        "output_tokens_reported": output_tokens,
        "total_tokens_reported": total,
        "accounting_note": "Cached input is shown as a subset when input includes cache and is never added a second time to total.",
    }


def _usage_formula_ok(usage: dict[str, Any]) -> bool:
    if usage.get("status") != "normalized":
        return False
    input_tokens = usage.get("input_tokens_reported")
    cached_tokens = usage.get("cached_input_tokens_reported")
    uncached = usage.get("uncached_input_tokens_if_input_includes_cache")
    output = usage.get("output_tokens_reported")
    total = usage.get("total_tokens_reported")
    values = (input_tokens, cached_tokens, uncached, output, total)
    if not all(isinstance(value, int) and not isinstance(value, bool) for value in values):
        return False
    return 0 <= cached_tokens <= input_tokens and input_tokens == cached_tokens + uncached and total == input_tokens + output


def _comparison_runs() -> list[Path]:
    return sorted(
        path for path in RUN_ROOT.glob("round2-*")
        if path.is_dir() and (path / "plan.json").is_file() and (path / "report.json").is_file()
    )


def _copy_comparison_runs(
    export_dir: Path,
    ledger: list[dict[str, Any]],
    expected_implementation_sha256: str,
) -> list[dict[str, Any]]:
    audits: list[dict[str, Any]] = []
    for run_dir in _comparison_runs():
        run_name = run_dir.name
        run_target = export_dir / "comparison-runs" / run_name
        plan_path = run_dir / "plan.json"
        report_path = run_dir / "report.json"
        results_path = run_dir / "results.jsonl"
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        report = json.loads(report_path.read_text(encoding="utf-8"))
        rows = report.get("results", [])
        raw_rows = [json.loads(line) for line in results_path.read_text(encoding="utf-8").splitlines() if line.strip()] if results_path.is_file() else []
        equality = raw_rows == rows
        failures: list[str] = []
        if not equality:
            failures.append("results.jsonl rows differ from report.results")
        if report.get("plan") != plan:
            failures.append("report-embedded plan differs from plan.json")
        expected_count = plan.get("planned_pack_count")
        if isinstance(expected_count, int) and len(rows) != expected_count:
            failures.append(f"reported row count {len(rows)} differs from planned {expected_count}")
        statuses: dict[str, int] = {}
        pool_hashes: dict[tuple[str, str], set[str]] = {}
        objective_hashes: dict[tuple[str, str, str], dict[str, set[str]]] = {}
        all_source_verified = True
        over_budget_count = 0
        for row in rows if isinstance(rows, list) else []:
            status = str(row.get("status", "missing")) if isinstance(row, dict) else "invalid-row"
            statuses[status] = statuses.get(status, 0) + 1
            if not isinstance(row, dict):
                all_source_verified = False
                continue
            task_id = str(row.get("task_id"))
            retriever = str(row.get("retriever", "baseline"))
            evaluator = str(row.get("evaluator"))
            selector = str(row.get("selector"))
            pool_hash = row.get("candidate_pool_sha256")
            objective_hash = row.get("candidate_problem_sha256")
            if isinstance(pool_hash, str):
                pool_hashes.setdefault((task_id, retriever), set()).add(pool_hash)
            if isinstance(objective_hash, str):
                objective_hashes.setdefault((task_id, retriever, evaluator), {}).setdefault(selector, set()).add(objective_hash)
            all_source_verified &= row.get("source_verified") is True
            budget, tokens = row.get("budget"), row.get("tokens")
            if isinstance(budget, int) and isinstance(tokens, int) and tokens > budget:
                over_budget_count += 1
        pools_fixed = all(len(hashes) == 1 for hashes in pool_hashes.values())
        objectives_fixed = all(
            len({value for hashes in selector_map.values() for value in hashes}) == 1
            and all(len(hashes) == 1 for hashes in selector_map.values())
            for selector_map in objective_hashes.values()
        )
        if not pools_fixed:
            failures.append("candidate pools vary within a task/retriever comparison")
        if not objectives_fixed:
            failures.append("candidate objectives vary across selectors")
        if over_budget_count:
            failures.append(f"{over_budget_count} result(s) exceed their render budgets")
        if rows and not all_source_verified:
            failures.append("at least one comparison pack did not verify source content")
        freeze_comparison = run_name != "round2-development-screen"
        implementation_matches_freeze = plan.get("implementation_sha256") == expected_implementation_sha256
        if freeze_comparison and not implementation_matches_freeze:
            failures.append("frozen comparison implementation hash differs from final freeze")
        for filename in ("plan.json", "report.json", "results.jsonl"):
            path = run_dir / filename
            if path.is_file():
                _copy_file(path, run_target / filename, ledger, export_dir, "round2-evaluator-comparison-output")
        fixture_root = run_dir / "fixtures"
        fixture_files = _copy_tree(fixture_root, run_target / "fixtures", ledger, export_dir, "generated-source-fixture-materialization")
        audits.append({
            "run": run_name,
            "split": plan.get("split"),
            "planned_pack_count": expected_count,
            "observed_pack_count": len(rows) if isinstance(rows, list) else None,
            "status_counts": statuses,
            "reported_error_count": report.get("errors"),
            "all_candidate_pools_fixed": pools_fixed,
            "all_objectives_fixed_across_selectors": objectives_fixed,
            "all_source_content_verified": all_source_verified,
            "over_budget_count": over_budget_count,
            "implementation_hash_matches_freeze": implementation_matches_freeze if freeze_comparison else None,
            "fixture_materialized_file_count": fixture_files,
            "raw_jsonl_matches_report": equality,
            "plan_embedded_in_report_matches": report.get("plan") == plan,
            "plan_sha256": _sha256_file(plan_path),
            "report_sha256": _sha256_file(report_path),
            "results_sha256": _sha256_file(results_path) if results_path.is_file() else None,
            "failures": failures,
        })
    return audits


def _round2_task_info(plan: dict[str, Any], configs: dict[str, dict[str, Any]]) -> tuple[set[tuple[str, int, str]], dict[str, dict[str, Any]]]:
    return _expected_native_roster(plan, configs)


def _copy_native(
    export_dir: Path,
    ledger: list[dict[str, Any]],
    plan: dict[str, Any],
    configs: dict[str, dict[str, Any]],
    *,
    completion_confirmed: bool,
) -> dict[str, Any]:
    expected, task_info = _round2_task_info(plan, configs)
    native_root = export_dir / "native"
    index: list[dict[str, Any]] = []
    usage_rows: list[dict[str, Any]] = []
    record_by_key: dict[tuple[str, int, str], dict[str, Any]] = {}
    record_sources: dict[tuple[str, int, str], Path] = {}
    task_rows: dict[str, list[dict[str, Any]]] = {}
    artifact_failures: list[str] = []
    for run in plan.get("runs", []):
        task_dir_name = str(_safe_relative(run.get("directory")).as_posix())
        info = task_info[task_dir_name]
        task_id = info["task_id"]
        task_root = ROUND2_RUN_ROOT / task_dir_name
        attempts_root = task_root / "attempts" / task_id
        task_rows[task_id] = []
        if not attempts_root.is_dir():
            continue
        for attempt_root in sorted(attempts_root.glob("attempt-*")):
            if not attempt_root.is_dir():
                continue
            for arm_dir in sorted(path for path in attempt_root.iterdir() if path.is_dir()):
                record_path = arm_dir / "record.json"
                request_path = arm_dir / "request.json"
                agent_path = arm_dir / "agent.json"
                prompt_path = arm_dir / "prompt.md"
                patch_path = arm_dir / "patch.diff"
                record = json.loads(record_path.read_text(encoding="utf-8")) if record_path.is_file() else None
                agent = json.loads(agent_path.read_text(encoding="utf-8")) if agent_path.is_file() else None
                if not isinstance(record, dict):
                    artifact_failures.append(f"{task_id}/{attempt_root.name}/{arm_dir.name}: record.json missing or invalid")
                    continue
                key = (str(record.get("task_id")), int(record.get("attempt", -1)), str(record.get("arm")))
                if key in record_by_key:
                    artifact_failures.append(f"duplicate native record identity {key}")
                record_by_key[key] = record
                record_sources[key] = record_path
                task_rows[task_id].append(record)
                if key[0] != task_id or key[2] not in info["arms"] or not 1 <= key[1] <= info["attempts_per_arm"]:
                    artifact_failures.append(f"unplanned native record identity {key}")
                for required, path in (
                    ("request.json", request_path), ("agent.json", agent_path),
                    ("prompt.md", prompt_path), ("patch.diff", patch_path),
                    ("pack.json", arm_dir / "pack.json"),
                ):
                    if not path.is_file():
                        artifact_failures.append(f"{task_id}/{attempt_root.name}/{arm_dir.name}: {required} missing")
                copied: list[str] = []
                original_hashes: list[dict[str, Any]] = []
                output_dir = native_root / task_dir_name / "attempts" / task_id / attempt_root.name / arm_dir.name
                for source in sorted(path for path in arm_dir.iterdir() if path.is_file()):
                    name = source.name
                    is_log = name.endswith(".log") and name.split(".", 1)[0].startswith(LOG_PREFIXES)
                    if name == "pack.json":
                        raw = source.read_bytes()
                        packed = gzip.compress(raw, compresslevel=9, mtime=0)
                        target = output_dir / "pack.json.gz"
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(packed)
                        ledger.append({
                            "path": target.relative_to(export_dir).as_posix(),
                            "source": source.relative_to(ROOT).as_posix(),
                            "bytes": len(packed),
                            "sha256": _sha256_bytes(packed),
                            "source_bytes": len(raw),
                            "source_sha256": _sha256_bytes(raw),
                            "role": "gzip-compressed-native-source-pack-record",
                        })
                        copied.append("pack.json.gz")
                        original_hashes.append({"name": name, "bytes": len(raw), "sha256": _sha256_bytes(raw), "exported_as": "pack.json.gz"})
                        continue
                    if name not in ATTEMPT_FILES and not is_log and source.suffix.lower() not in {".json", ".jsonl", ".md", ".diff", ".txt", ".log"}:
                        continue
                    target = output_dir / name
                    _copy_file(source, target, ledger, export_dir, "native-attempt-raw-artifact")
                    copied.append(name)
                    original_hashes.append({"name": name, "bytes": source.stat().st_size, "sha256": _sha256_file(source)})

                omitted: dict[str, Any] = {}
                for tree_name in ("workspace", "grader_checkout", "base_source", "prepared_source"):
                    tree = arm_dir / tree_name
                    if tree.is_dir():
                        omitted[tree_name] = _hash_tree(tree)
                inventory_path = output_dir / "omitted-checkout-hashes.json"
                if omitted:
                    _write_json(inventory_path, omitted)
                    ledger.append({
                        "path": inventory_path.relative_to(export_dir).as_posix(),
                        "source": arm_dir.relative_to(ROOT).as_posix(),
                        "bytes": inventory_path.stat().st_size,
                        "sha256": _sha256_file(inventory_path),
                        "role": "hash-inventory-for-omitted-checkouts",
                    })

                usage = _normalized_usage(record, agent)
                usage_rows.append({
                    "task_id": task_id,
                    "attempt": key[1],
                    "arm": key[2],
                    "artifact_path": arm_dir.relative_to(task_root).as_posix(),
                    **usage,
                    "formula_ok": _usage_formula_ok(usage),
                })
                usage_path = output_dir / "usage-normalized.json"
                _write_json(usage_path, {**usage, "formula_ok": _usage_formula_ok(usage)})
                ledger.append({
                    "path": usage_path.relative_to(export_dir).as_posix(),
                    "source": record_path.relative_to(ROOT).as_posix(),
                    "bytes": usage_path.stat().st_size,
                    "sha256": _sha256_file(usage_path),
                    "role": "normalized-usage-overlay",
                })
                independent_test = record.get("independent_test") if isinstance(record.get("independent_test"), dict) else {}
                index.append({
                    "task_id": task_id,
                    "attempt": key[1],
                    "arm": key[2],
                    "path": output_dir.relative_to(export_dir).as_posix(),
                    "source_path": arm_dir.relative_to(ROOT).as_posix(),
                    "record_sha256": _sha256_file(record_path),
                    "agent_sha256": _sha256_file(agent_path) if agent_path.is_file() else None,
                    "copied_files": sorted(copied),
                    "raw_file_hashes": original_hashes,
                    "omitted_checkout_hashes_present": bool(omitted),
                    "solved": record.get("solved"),
                    "independent_test_status": independent_test.get("status"),
                    "usage_status": usage.get("status"),
                })

    observed = set(record_by_key)
    missing = sorted(expected - observed)
    unexpected = sorted(observed - expected)
    if missing:
        artifact_failures.append(f"missing planned native records: {missing}")
    if unexpected:
        artifact_failures.append(f"unexpected native records: {unexpected}")

    task_audits: list[dict[str, Any]] = []
    result_failures: list[str] = []
    for task_id, info in ((v["task_id"], v) for v in task_info.values()):
        task_root = ROUND2_RUN_ROOT / info["run_directory"]
        result_path = task_root / "results.jsonl"
        run_output = export_dir / "native" / info["run_directory"] / "task-results"
        raw_rows = [json.loads(line) for line in result_path.read_text(encoding="utf-8").splitlines() if line.strip()] if result_path.is_file() else []
        expected_task = {
            key: record for key, record in record_by_key.items() if key[0] == task_id
        }
        if not result_path.is_file():
            result_failures.append(f"{task_id}: task results.jsonl missing")
        observed_task: dict[tuple[str, int, str], dict[str, Any]] = {}
        for row in raw_rows:
            key = (str(row.get("task_id")), int(row.get("attempt", -1)), str(row.get("arm")))
            if key in observed_task:
                result_failures.append(f"{task_id}: duplicate result identity {key}")
            observed_task[key] = row
        task_rows_match = observed_task == expected_task
        if not task_rows_match:
            result_failures.append(f"{task_id}: task results.jsonl records differ from raw record.json content")
        for filename in ("results.jsonl", "run.json", "summary.json"):
            source = task_root / filename
            if source.is_file():
                _copy_file(source, run_output / filename, ledger, export_dir, "native-task-run-summary")
        task_audits.append({
            "task_id": task_id,
            "run_directory": info["run_directory"],
            "result_row_count": len(raw_rows),
            "raw_result_rows_match_records": task_rows_match,
            "results_sha256": _sha256_file(result_path) if result_path.is_file() else None,
            "base_commit": info.get("base_commit"),
            "repository": info.get("repository"),
        })

        # Include upstream license/notice text from the prepared attempt source.
        attempt_source = task_root / "attempts" / task_id
        candidates = sorted(p for p in attempt_source.glob("attempt-*/[0-9][0-9]-*/workspace") if p.is_dir())
        if candidates:
            license_target_root = export_dir / "native" / "upstream-license-texts" / task_id
            for license_path in sorted(p for p in candidates[0].iterdir() if p.is_file() and (p.name.startswith("LICENSE") or p.name.startswith("NOTICE"))):
                _copy_file(license_path, license_target_root / license_path.name, ledger, export_dir, "upstream-project-license-text")

    # Preserve a root combined-results file if the runner produced one.
    for name in ("round2-coding-results.json", "round2-coding-summary.json"):
        source = RUN_ROOT / name
        if source.is_file():
            _copy_file(source, native_root / name, ledger, export_dir, "native-batch-combined-summary")

    _write_json(native_root / "index.json", index)
    ledger.append({"path": "native/index.json", "source": "round-two attempt directories", "bytes": (native_root / "index.json").stat().st_size, "sha256": _sha256_file(native_root / "index.json"), "role": "native-attempt-index"})
    _write_json(native_root / "usage-summary.json", {
        "schema": "contextfish.evaluator-round2-native-usage.v1",
        "accounting_note": "Raw usage fields remain in record.json and agent.json. Cached input is not added to totals twice.",
        "attempts": usage_rows,
        "normalized_count": sum(row.get("status") == "normalized" for row in usage_rows),
        "formula_valid_count": sum(row.get("formula_ok") is True for row in usage_rows),
        "not_recorded": [row for row in usage_rows if row.get("status") != "normalized"],
        "formula_failures": [row for row in usage_rows if row.get("status") == "normalized" and row.get("formula_ok") is not True],
    })
    ledger.append({"path": "native/usage-summary.json", "source": "round-two raw attempt usage", "bytes": (native_root / "usage-summary.json").stat().st_size, "sha256": _sha256_file(native_root / "usage-summary.json"), "role": "native-usage-summary"})
    _write_json(native_root / "task-results-index.json", task_audits)
    ledger.append({"path": "native/task-results-index.json", "source": "round-two task result roots", "bytes": (native_root / "task-results-index.json").stat().st_size, "sha256": _sha256_file(native_root / "task-results-index.json"), "role": "native-task-result-audit"})

    pass_count = sum(row.get("independent_test_status") == "passed" for row in index)
    solved_count = sum(row.get("solved") is True for row in index)
    all_usage = len(usage_rows) == len(expected) and all(row.get("status") == "normalized" for row in usage_rows)
    all_usage_formula = all_usage and all(row.get("formula_ok") is True for row in usage_rows)
    integrity = not artifact_failures and not result_failures and observed == expected
    if completion_confirmed and not integrity:
        raise ValueError("parent-confirmed round-two batch failed artifact/roster audit: " + "; ".join((artifact_failures + result_failures)[:12]))
    return {
        "expected_attempt_count": len(expected),
        "observed_attempt_record_count": len(record_by_key),
        "expected_roster": [list(key) for key in sorted(expected)],
        "observed_roster": [list(key) for key in sorted(observed)],
        "missing_roster": [list(key) for key in missing],
        "unexpected_roster": [list(key) for key in unexpected],
        "solved_count": solved_count,
        "independent_test_pass_count": pass_count,
        "usage_record_count": len(usage_rows),
        "all_usage_normalized": all_usage,
        "usage_formulas_valid": all_usage_formula,
        "artifact_failures": artifact_failures,
        "task_result_failures": result_failures,
        "task_result_audits": task_audits,
        "record_roster_and_result_integrity": integrity,
        "parent_completion_confirmed": completion_confirmed,
        "completion_certified": completion_confirmed and integrity,
    }


def _copy_preflight(export_dir: Path, ledger: list[dict[str, Any]]) -> list[dict[str, Any]]:
    audits: list[dict[str, Any]] = []
    names = (
        "round2-full-tests.log",
        "round2-full-tests-final.log",
        "round2-development-screen.log",
        "round2-public-source-smoke.json",
        "round2-wheel-smoke.json",
        "round2-combined-results.json",
        "round2-independent-audit.json",
        "round2-selected-source-audit.json",
        "round2-trajectory-diagnostic.json",
        "round2-summary-build.log",
        "build_round2_summary.py",
    )
    for name in names:
        source = RUN_ROOT / name
        if source.is_file():
            _copy_file(source, export_dir / "preflight" / name, ledger, export_dir, "round-two-preflight-metadata")
            audits.append({"path": name, "bytes": source.stat().st_size, "sha256": _sha256_file(source)})
    for source in sorted(RUN_ROOT.glob("round2-wheel*.log")):
        if source.is_file():
            _copy_file(source, export_dir / "preflight" / source.name, ledger, export_dir, "round-two-wheel-build-or-install-log")
            audits.append({"path": source.name, "bytes": source.stat().st_size, "sha256": _sha256_file(source)})
    for name in ("round2-development-summary.json", "round2-confirmation-summary.json"):
        source = RUN_ROOT / name
        if source.is_file():
            _copy_file(source, export_dir / "summaries" / name, ledger, export_dir, "round-two-evaluator-summary")
            audits.append({"path": name, "bytes": source.stat().st_size, "sha256": _sha256_file(source)})
    for name in ("EVALUATOR_LOOP_REPORT.md", "EVALUATOR_LOOP.md"):
        source = ROOT / "docs" / name
        if source.is_file():
            _copy_file(source, export_dir / "final-reports" / name, ledger, export_dir, "post-outcome-final-document")
            audits.append({"path": source.relative_to(ROOT).as_posix(), "bytes": source.stat().st_size, "sha256": _sha256_file(source)})
    for base in (RUN_ROOT, EVIDENCE_ROOT):
        if not base.is_dir():
            continue
        for source in sorted(base.glob("*")):
            if source.is_file() and "final" in source.name.casefold() and "report" in source.name.casefold() and source.suffix.lower() in {".json", ".md", ".txt"}:
                _copy_file(source, export_dir / "final-reports" / source.name, ledger, export_dir, "post-outcome-final-report")
                audits.append({"path": source.relative_to(ROOT).as_posix(), "bytes": source.stat().st_size, "sha256": _sha256_file(source)})
    if OPTIONAL_WHEEL.is_file() and OPTIONAL_WHEEL.stat().st_size <= 10_000_000:
        _copy_file(OPTIONAL_WHEEL, export_dir / "build-artifacts" / OPTIONAL_WHEEL.name, ledger, export_dir, "verified-contextfish-wheel")
        audits.append({"path": OPTIONAL_WHEEL.as_posix(), "bytes": OPTIONAL_WHEEL.stat().st_size, "sha256": _sha256_file(OPTIONAL_WHEEL), "included": True})
    return audits


def _copy_probe_jsons(export_dir: Path, ledger: list[dict[str, Any]]) -> list[dict[str, Any]]:
    copied = []
    result_root = export_dir / "supplemental" / "pretrained"
    for name in PRETRAINED_RESULT_NAMES:
        source = PRETRAINED_PROBE_ROOT / name
        if not source.is_file() or source.stat().st_size > 1_000_000:
            continue
        target = result_root / name
        _copy_file(source, target, ledger, export_dir, "negative-pretrained-probe-json")
        copied.append({"source": source.as_posix(), "path": target.relative_to(export_dir).as_posix(), "bytes": source.stat().st_size, "sha256": _sha256_file(source)})

    metadata_rows = []
    for rel in PRETRAINED_METADATA_PATHS:
        source = PRETRAINED_PROBE_ROOT / rel
        if not source.is_file() or source.stat().st_size > 100_000:
            continue
        target = result_root / "model-metadata" / rel.name
        if target.exists():
            target = result_root / "model-metadata" / f"{rel.parent.name}-{rel.name}"
        _copy_file(source, target, ledger, export_dir, "pretrained-model-config-metadata")
        metadata_rows.append({"source": source.as_posix(), "path": target.relative_to(export_dir).as_posix(), "bytes": source.stat().st_size, "sha256": _sha256_file(source)})

    source_metadata_rows = []
    method = ROOT / "bench/pretrained_probe.py"
    if method.is_file():
        target = result_root / "pretrained_probe.py"
        _copy_file(method, target, ledger, export_dir, "pretrained-probe-method-source")
        source_metadata_rows.append({"source": method.relative_to(ROOT).as_posix(), "path": target.relative_to(export_dir).as_posix(), "bytes": method.stat().st_size, "sha256": _sha256_file(method)})
    research = ROOT / "docs/PRETRAINED_EVALUATOR_RESEARCH.md"
    if research.is_file():
        target = result_root / "PRETRAINED_EVALUATOR_RESEARCH.md"
        _copy_file(research, target, ledger, export_dir, "pretrained-probe-research-notes")
        source_metadata_rows.append({"source": research.relative_to(ROOT).as_posix(), "path": target.relative_to(export_dir).as_posix(), "bytes": research.stat().st_size, "sha256": _sha256_file(research)})

    generated_manifest = {
        "schema": "contextfish.evaluator-round2-pretrained-probe-artifact-manifest.v1",
        "source_root": PRETRAINED_PROBE_ROOT.as_posix(),
        "probe_result_files": copied,
        "model_metadata_files": metadata_rows,
        "reproducibility_source_files": source_metadata_rows,
        "no_original_manifest_or_hash-sidecar_found": not any(
            path.is_file() for path in PRETRAINED_PROBE_ROOT.glob("*manifest*.json")
        ) if PRETRAINED_PROBE_ROOT.is_dir() else True,
        "excluded": ["model weights", "virtual environments", "download caches", "environment variables"],
        "note": "Only the small requested probe JSONs and model config metadata are copied; the recorded hashes bind exact input/output bytes.",
    }
    manifest_path = result_root / "artifact-manifest.json"
    _write_json(manifest_path, generated_manifest)
    ledger.append({"path": manifest_path.relative_to(export_dir).as_posix(), "source": PRETRAINED_PROBE_ROOT.as_posix(), "bytes": manifest_path.stat().st_size, "sha256": _sha256_file(manifest_path), "role": "pretrained-probe-artifact-manifest"})
    return copied + metadata_rows


def _copy_chess_source_smoke(export_dir: Path, ledger: list[dict[str, Any]]) -> dict[str, Any] | None:
    source_root = RUN_ROOT / "round2-stockfish-source-smoke"
    if not source_root.is_dir():
        return None
    target_root = export_dir / "supplemental" / "chess-source-smoke"
    rows = []
    for source in sorted(source_root.iterdir()):
        if not source.is_file() or source.suffix.lower() not in {".json", ".log", ".txt"}:
            continue
        _copy_file(source, target_root / source.name, ledger, export_dir, "illustrative-chess-source-smoke")
        rows.append({"path": source.name, "bytes": source.stat().st_size, "sha256": _sha256_file(source)})
    return {
        "path": "supplemental/chess-source-smoke",
        "files": rows,
        "interpretation": "Illustrative source-pack smoke only. It did not grade task outcomes and is not evidence of chess selector utility.",
    }


def _semantic_probe_references(export_dir: Path, ledger: list[dict[str, Any]]) -> dict[str, Any]:
    refs = []
    for name in SEMANTIC_PROBE_REFERENCES:
        path = SEMANTIC_PROBE_ROOT / name
        if path.is_file():
            refs.append({"path": path.relative_to(ROOT).as_posix(), "bytes": path.stat().st_size, "sha256": _sha256_file(path)})
    value = {
        "schema": "contextfish.evaluator-round2-related-evidence.v1",
        "semantic_probe": {
            "description": "Existing portable round-one static relationship/chess-protection probe; references preserve provenance without duplicating fixture trees and pack records.",
            "directory": SEMANTIC_PROBE_ROOT.relative_to(ROOT).as_posix(),
            "files": refs,
        },
    }
    path = export_dir / "related-evidence" / "semantic-probe-reference.json"
    _write_json(path, value)
    ledger.append({"path": path.relative_to(export_dir).as_posix(), "source": SEMANTIC_PROBE_ROOT.relative_to(ROOT).as_posix(), "bytes": path.stat().st_size, "sha256": _sha256_file(path), "role": "related-semantic-probe-reference"})
    return value


def _copy_input_provenance(
    export_dir: Path,
    ledger: list[dict[str, Any]],
    plan: dict[str, Any],
    frozen_manifest: dict[str, Any],
) -> list[dict[str, Any]]:
    frozen_rows = frozen_manifest.get("files", [])
    frozen_hashes = {
        row.get("path"): row.get("sha256")
        for row in frozen_rows if isinstance(row, dict)
    }
    copied: list[dict[str, Any]] = []
    paths: set[Path] = {FREEZE_PATH, PLAN_PATH, PROSPECTIVE_PLAN_PATH}
    for config_name in plan.get("configurations", {}):
        paths.add(RUN_ROOT / str(config_name))
    for run in plan.get("runs", []):
        manifest_rel = _safe_relative(run.get("manifest"))
        paths.add(ROOT / manifest_rel)
    for path in sorted(paths):
        if not path.is_file():
            continue
        try:
            rel = path.relative_to(ROOT)
        except ValueError:
            continue
        actual_hash = _sha256_file(path)
        if frozen_hashes.get(rel.as_posix()) != actual_hash:
            raise ValueError(f"frozen input changed after source capture: {rel.as_posix()}")
        target = export_dir / "frozen-inputs" / rel
        _copy_file(path, target, ledger, export_dir, "round-two-frozen-plan-config-or-manifest")
        copied.append({"path": target.relative_to(export_dir).as_posix(), "sha256": actual_hash, "bytes": path.stat().st_size})
    for source in sorted(SPECS_ROOT.glob("*")):
        if source.is_file() and not source.is_symlink():
            rel = source.relative_to(ROOT).as_posix()
            actual_hash = _sha256_file(source)
            if frozen_hashes.get(rel) != actual_hash:
                raise ValueError(f"frozen fixture specification changed after source capture: {rel}")
            target = export_dir / "frozen-inputs" / "docs/evidence/evaluator-loop/round2-specs" / source.name
            _copy_file(source, target, ledger, export_dir, "round-two-frozen-fixture-spec")
            copied.append({"path": target.relative_to(export_dir).as_posix(), "sha256": actual_hash, "bytes": source.stat().st_size})
    return copied


def _write_checksums(export_dir: Path) -> None:
    rows = []
    for path in sorted(p for p in export_dir.rglob("*") if p.is_file() and p.name != "SHA256SUMS"):
        rows.append(f"{_sha256_file(path)}  {path.relative_to(export_dir).as_posix()}")
    (export_dir / "SHA256SUMS").write_text("\n".join(rows) + "\n", encoding="utf-8")


def _deterministic_bundle(source_dir: Path, bundle_path: Path) -> None:
    raw_tar = io.BytesIO()
    files = sorted((p for p in source_dir.rglob("*") if p.is_file()), key=lambda p: p.relative_to(source_dir).as_posix())
    with tarfile.open(fileobj=raw_tar, mode="w", format=tarfile.PAX_FORMAT) as archive:
        for path in files:
            data = path.read_bytes()
            info = tarfile.TarInfo((Path(source_dir.name) / path.relative_to(source_dir)).as_posix())
            info.size = len(data)
            info.mtime = 0
            info.mode = stat.S_IMODE(path.stat().st_mode)
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            archive.addfile(info, io.BytesIO(data))
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    with bundle_path.open("wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0, compresslevel=9) as zipped:
            zipped.write(raw_tar.getvalue())


def create_final_export(*, completion_confirmed: bool) -> Path:
    marker = _freeze_marker()
    source_archive = EVIDENCE_ROOT / "frozen-implementation.tar.gz"
    source_manifest = EVIDENCE_ROOT / "frozen-implementation.manifest.json"
    if not source_archive.is_file() or not source_manifest.is_file():
        raise ValueError("frozen source snapshot is missing; run --capture-final-freeze after freeze")
    frozen = json.loads(source_manifest.read_text(encoding="utf-8"))
    if frozen.get("freeze_implementation_sha256") != marker.get("implementation_sha256"):
        raise ValueError("source snapshot and live freeze marker disagree")
    if frozen.get("archive_sha256") != _sha256_file(source_archive):
        raise ValueError("frozen source archive failed its manifest SHA-256")
    if frozen.get("freeze_marker_sha256") != _sha256_file(FREEZE_PATH):
        raise ValueError("round-two freeze marker changed after source capture")
    selector_addendum = validate_frozen_selector_addendum(source_archive)

    plan, configs, config_hashes = _load_plan_and_configs()
    EVIDENCE_ROOT.mkdir(parents=True, exist_ok=True)
    existing = sorted(p for p in EVIDENCE_ROOT.glob("export-[0-9][0-9][0-9]") if p.is_dir())
    number = max((int(p.name.split("-")[1]) for p in existing), default=0) + 1
    export_dir = EVIDENCE_ROOT / f"export-{number:03d}"
    export_dir.mkdir(parents=True, exist_ok=False)
    ledger: list[dict[str, Any]] = []
    _copy_file(EVIDENCE_ROOT / "README.md", export_dir / "README.md", ledger, export_dir, "round-two-evidence-readme")
    _copy_file(source_archive, export_dir / "source/frozen-implementation.tar.gz", ledger, export_dir, "round-two-frozen-source-archive")
    _copy_file(source_manifest, export_dir / "source/frozen-implementation.manifest.json", ledger, export_dir, "round-two-frozen-source-manifest")
    _copy_file(SELECTOR_ADDENDUM_ARCHIVE, export_dir / "source/frozen-selector.tar.gz", ledger, export_dir, "round-two-frozen-selector-addendum")
    _copy_file(SELECTOR_ADDENDUM_MANIFEST, export_dir / "source/frozen-selector.manifest.json", ledger, export_dir, "round-two-frozen-selector-addendum-manifest")
    copied_inputs = _copy_input_provenance(export_dir, ledger, plan, frozen)
    preflight = _copy_preflight(export_dir, ledger)
    comparison_audits = _copy_comparison_runs(export_dir, ledger, marker["implementation_sha256"])
    native_audit = _copy_native(export_dir, ledger, plan, configs, completion_confirmed=completion_confirmed)
    probes = _copy_probe_jsons(export_dir, ledger)
    chess_smoke = _copy_chess_source_smoke(export_dir, ledger)
    semantic_reference = _semantic_probe_references(export_dir, ledger)
    exporter_copy = export_dir / "provenance" / EXPORTER_PATH.name
    _copy_file(EXPORTER_PATH, exporter_copy, ledger, export_dir, "export-method-source")

    manifest = {
        "schema": "contextfish.evaluator-round2-evidence-export.v1",
        "created_at_utc": _utc_now(),
        "export_directory": export_dir.name,
        "runtime": {"python": sys.version, "platform": platform.platform()},
        "git_provenance_at_export": _git_info(),
        "frozen_source": {
            "freeze_marker_sha256": _sha256_file(FREEZE_PATH),
            "implementation_sha256": marker["implementation_sha256"],
            "archive_path": "source/frozen-implementation.tar.gz",
            "archive_sha256": _sha256_file(export_dir / "source/frozen-implementation.tar.gz"),
            "source_manifest_path": "source/frozen-implementation.manifest.json",
        },
        "frozen_selector_addendum": {
            "archive_path": "source/frozen-selector.tar.gz",
            "archive_sha256": _sha256_file(export_dir / "source/frozen-selector.tar.gz"),
            "manifest_path": "source/frozen-selector.manifest.json",
            "manifest_sha256": _sha256_file(export_dir / "source/frozen-selector.manifest.json"),
            "pipeline_source_sha256": NATIVE_PIPELINE_SHA256,
            "selector_source_sha256": NATIVE_SELECTOR_SHA256,
            "reconstructed_frozen_pipeline_sha256": selector_addendum["native_fingerprints"]["reconstructed_from_frozen_python_and_selector_bytes"]["pipeline_source_sha256"],
            "file_count": len(selector_addendum["files"]),
            "wheel_packaged_sources_match": selector_addendum["wheel_verification"]["packaged_sources_match"],
        },
        "native_batch": native_audit,
        "comparison_runs": comparison_audits,
        "preflight_artifacts": preflight,
        "frozen_inputs": copied_inputs,
        "negative_pretrained_probe_jsons": probes,
        "illustrative_chess_source_smoke": chess_smoke,
        "related_semantic_evidence": semantic_reference,
        "configuration_sha256": config_hashes,
        "files": sorted(ledger, key=lambda row: row["path"]),
        "limitations": [
            "The 16 native attempts are development adaptations, not official SWE-bench results or real held-out evaluations.",
            "The immutable round-two export-001 source archive contains the frozen Python sources but omits the Rust selector. This export-002 preserves that archive unchanged and adds the separately hashed Rust selector archive needed for source reproduction.",
            "Two small Cargo-generated serde private.rs files are included only to reconstruct the native pipeline fingerprint; Cargo.lock regenerates them during builds and they are not wheel package inputs.",
            "Upstream worktrees and grader checkouts are omitted; file hashes are recorded for each omitted tree.",
            "Raw rows retain failures, missing usage, and per-attempt logs; summaries are derived and do not replace raw records.",
            "No environment variables, model weights, or non-JSON probe payloads are bundled.",
        ],
        "hash_scope": "SHA256SUMS covers every exported file except itself; the bundle manifest separately binds the deterministic tar.gz.",
    }
    _write_json(export_dir / "manifest.json", manifest)
    _write_checksums(export_dir)

    bundle = EVIDENCE_ROOT / f"{export_dir.name}.tar.gz"
    if bundle.exists():
        raise FileExistsError(bundle)
    _deterministic_bundle(export_dir, bundle)
    bundle_json = {
        "schema": "contextfish.evaluator-round2-bundle.v1",
        "export_directory": export_dir.name,
        "bundle": bundle.name,
        "bundle_bytes": bundle.stat().st_size,
        "bundle_sha256": _sha256_file(bundle),
        "native_completion_certified": native_audit["completion_certified"],
        "source_implementation_sha256": marker["implementation_sha256"],
        "source_pipeline_sha256": selector_addendum["native_fingerprints"]["pipeline_source_sha256"],
        "frozen_selector_archive_sha256": selector_addendum["archive_sha256"],
    }
    _write_json(EVIDENCE_ROOT / f"{export_dir.name}.bundle.json", bundle_json)
    return export_dir


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument(
        "--capture-final-freeze",
        action="store_true",
        help="capture the source/spec/config snapshot bound to the explicit round-two freeze marker",
    )
    action.add_argument(
        "--capture-frozen-selector-addendum",
        action="store_true",
        help="append an immutable Rust selector source archive and bind it to native pipeline hashes",
    )
    action.add_argument(
        "--final-export-complete-confirmed",
        action="store_true",
        help="archive all planned native attempts after the parent confirms the batch finished",
    )
    args = parser.parse_args()
    if args.capture_final_freeze:
        result = capture_final_freeze()
        print(json.dumps(result, indent=2))
        return 0
    if args.capture_frozen_selector_addendum:
        result = capture_frozen_selector_addendum()
        print(json.dumps(result, indent=2))
        return 0
    result = create_final_export(completion_confirmed=True)
    manifest = json.loads((result / "manifest.json").read_text(encoding="utf-8"))
    print(json.dumps({
        "export": result.as_posix(),
        "native_attempts": manifest["native_batch"]["observed_attempt_record_count"],
        "native_completion_certified": manifest["native_batch"]["completion_certified"],
        "bundle_sha256": _sha256_file(EVIDENCE_ROOT / f"{result.name}.tar.gz"),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
