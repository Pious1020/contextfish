"""Load and materialize deterministic source-evidence evaluator fixtures.

Development cases are ordinary training material. Confirmation cases live in a
separate sealed JSON file and are only loaded after a freeze marker validates
the roster, sealed file, and evaluator implementation fingerprint.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parents[1]
SPEC_DIR = ROOT / "docs/evidence/evaluator-loop/fresh-specs"
DEV_SPEC = SPEC_DIR / "development.cases.json"
CONFIRMATION_SPEC = SPEC_DIR / "confirmation.sealed.json"
FIXTURE_SCHEMA = "contextfish.evaluator.generated-fixtures.v1"
FREEZE_SCHEMA = "contextfish.evaluator.freeze.v1"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def spec_paths(spec_dir: str | Path | None = None) -> tuple[Path, Path]:
    """Return the development and sealed paths for one selected spec root."""

    selected = Path(spec_dir).resolve() if spec_dir is not None else SPEC_DIR.resolve()
    return selected / "development.cases.json", selected / "confirmation.sealed.json"


def implementation_fingerprint(root: Path = ROOT) -> str:
    """Hash the live Contextfish Python implementation and this harness."""

    paths = sorted((root / "src/contextfish").rglob("*.py"))
    paths += [root / "bench/evaluator_compare.py", root / "bench/evaluator_fixtures.py"]
    digest = hashlib.sha256()
    for path in paths:
        if not path.is_file():
            continue
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def read_spec(
    split: str,
    *,
    freeze_marker: str | Path | None = None,
    spec_dir: str | Path | None = None,
) -> dict[str, Any]:
    if split not in {"development", "confirmation"}:
        raise ValueError("split must be 'development' or 'confirmation'")
    dev_path, confirmation_path = spec_paths(spec_dir)
    path = dev_path if split == "development" else confirmation_path
    if split == "confirmation":
        if freeze_marker is None:
            raise ValueError("generated confirmation is sealed until an evaluator freeze marker is provided")
        validate_freeze_marker(Path(freeze_marker), spec_dir=spec_dir)
    raw = path.read_bytes()
    try:
        spec = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"fixture spec is invalid JSON: {path}") from exc
    if not isinstance(spec, dict) or spec.get("schema") != FIXTURE_SCHEMA or spec.get("split") != split:
        raise ValueError(f"fixture spec schema or split is invalid: {path}")
    if split == "confirmation" and spec.get("generated_not_real_heldout") is not True:
        raise ValueError("confirmation fixtures must remain labeled generated, not real heldout")
    cases = spec.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("fixture spec must contain cases")
    ids = [case.get("id") for case in cases if isinstance(case, dict)]
    if len(ids) != len(cases) or len(ids) != len(set(ids)):
        raise ValueError("fixture cases must have unique IDs")
    return spec


def _implementation_paths(root: Path = ROOT) -> list[Path]:
    paths = sorted((root / "src/contextfish").rglob("*.py"))
    paths += [root / "bench/evaluator_compare.py", root / "bench/evaluator_fixtures.py"]
    return [path for path in paths if path.is_file()]


def freeze_manifest(
    path: str | Path,
    *,
    evaluators: list[str],
    selectors: list[str],
    retrievers: list[str] | None = None,
    spec_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Write a no-overwrite freeze record; this function never runs evaluators."""

    target = Path(path)
    if target.exists():
        raise FileExistsError(f"freeze marker already exists: {target}")
    selected_spec_dir = Path(spec_dir).resolve() if spec_dir is not None else SPEC_DIR.resolve()
    dev_path, confirmation_path = spec_paths(selected_spec_dir)
    dev_raw = dev_path.read_bytes()
    dev = json.loads(dev_raw)
    confirmation_raw = confirmation_path.read_bytes()
    confirmation = json.loads(confirmation_raw)
    if dev.get("schema") != FIXTURE_SCHEMA or dev.get("split") != "development":
        raise ValueError("development fixture spec schema or split is invalid")
    if confirmation.get("schema") != FIXTURE_SCHEMA or confirmation.get("split") != "confirmation":
        raise ValueError("confirmation fixture spec schema or split is invalid")
    if confirmation.get("generated_not_real_heldout") is not True:
        raise ValueError("refusing to freeze a confirmation set without its generated-data label")
    retriever_names = ["baseline"] if retrievers is None else list(retrievers)
    if not retriever_names or len(retriever_names) != len(set(retriever_names)):
        raise ValueError("freeze retriever list must be non-empty and unique")
    all_ids = [case["id"] for case in dev["cases"] + confirmation["cases"]]
    marker = {
        "schema": FREEZE_SCHEMA,
        "status": "frozen-before-comparison",
        "generated_confirmation_not_real_heldout": True,
        "spec_dir": str(selected_spec_dir),
        "development_ids": [case["id"] for case in dev["cases"]],
        "confirmation_ids": [case["id"] for case in confirmation["cases"]],
        "roster_sha256": _sha256(_canonical_json(sorted(all_ids))),
        "development_spec_sha256": _sha256(dev_raw),
        "confirmation_spec_sha256": _sha256(confirmation_raw),
        "implementation_sha256": implementation_fingerprint(),
        "evaluators": list(evaluators),
        "selectors": list(selectors),
        "retrievers": retriever_names,
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(marker, indent=2) + "\n", encoding="utf-8")
    return marker


def validate_freeze_marker(path: Path, *, spec_dir: str | Path | None = None) -> dict[str, Any]:
    try:
        marker = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read evaluator freeze marker: {path}") from exc
    if not isinstance(marker, dict) or marker.get("schema") != FREEZE_SCHEMA:
        raise ValueError("freeze marker schema is invalid")
    if marker.get("status") != "frozen-before-comparison":
        raise ValueError("freeze marker does not record a frozen split")
    if marker.get("generated_confirmation_not_real_heldout") is not True:
        raise ValueError("freeze marker must label confirmation as generated, not real heldout")
    marker_spec_dir = marker.get("spec_dir")
    if spec_dir is None:
        selected_spec_dir = Path(marker_spec_dir).resolve() if marker_spec_dir else SPEC_DIR.resolve()
    else:
        selected_spec_dir = Path(spec_dir).resolve()
        if marker_spec_dir and selected_spec_dir != Path(marker_spec_dir).resolve():
            raise ValueError("selected fixture spec directory differs from the frozen spec directory")
    dev_path, confirmation_path = spec_paths(selected_spec_dir)
    dev_raw = dev_path.read_bytes()
    confirmation_raw = confirmation_path.read_bytes()
    if marker.get("confirmation_spec_sha256") != _sha256(confirmation_raw):
        raise ValueError("sealed confirmation source/evidence changed after freeze")
    if marker.get("development_spec_sha256") != _sha256(dev_raw):
        raise ValueError("development fixture source/evidence changed after freeze")
    dev = json.loads(dev_raw)
    confirmation = json.loads(confirmation_raw)
    development_ids = [case["id"] for case in dev.get("cases", [])]
    confirmation_ids = [case["id"] for case in confirmation.get("cases", [])]
    all_ids = development_ids + confirmation_ids
    if marker.get("development_ids") != development_ids or marker.get("confirmation_ids") != confirmation_ids:
        raise ValueError("freeze marker task IDs do not match the frozen split")
    if marker.get("roster_sha256") != _sha256(_canonical_json(sorted(all_ids))):
        raise ValueError("freeze marker roster fingerprint is invalid")
    if not isinstance(marker.get("evaluators"), list) or not marker["evaluators"]:
        raise ValueError("freeze marker evaluator list is invalid")
    if not isinstance(marker.get("selectors"), list) or not marker["selectors"]:
        raise ValueError("freeze marker selector list is invalid")
    retrievers = marker.get("retrievers", ["baseline"])
    if not isinstance(retrievers, list) or not retrievers or len(retrievers) != len(set(retrievers)):
        raise ValueError("freeze marker retriever list is invalid")
    if marker.get("implementation_sha256") != implementation_fingerprint():
        raise ValueError("Contextfish or evaluator comparison code changed after freeze")
    return marker


def _safe_repo_path(relative: str) -> PurePosixPath:
    path = PurePosixPath(relative)
    if path.is_absolute() or not path.parts or any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError(f"unsafe generated fixture path: {relative!r}")
    return path


def _run_git(repo: Path, args: list[str], *, env: Mapping[str, str] | None = None) -> str:
    process = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=dict(os.environ, **dict(env or {})),
    )
    if process.returncode:
        raise RuntimeError(process.stderr.strip() or f"git {' '.join(args)} failed")
    return process.stdout.strip()


def materialize_case(case: Mapping[str, Any], destination: str | Path) -> dict[str, Any]:
    """Write one immutable generated source tree and commit it deterministically."""

    case_id = case.get("id")
    files = case.get("files")
    if not isinstance(case_id, str) or not isinstance(files, dict) or not files:
        raise ValueError("fixture case requires an id and a non-empty files object")
    repo = Path(destination).resolve()
    if repo.exists() and any(repo.iterdir()):
        raise FileExistsError(f"fixture destination is not empty: {repo}")
    repo.mkdir(parents=True, exist_ok=True)
    file_hashes: dict[str, str] = {}
    for relative, content in sorted(files.items()):
        if not isinstance(relative, str) or not isinstance(content, str):
            raise ValueError(f"fixture {case_id} file paths and contents must be strings")
        safe = _safe_repo_path(relative)
        target = repo.joinpath(*safe.parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        raw = content.encode("utf-8")
        target.write_bytes(raw)
        file_hashes[relative] = _sha256(raw)
    _run_git(repo, ["init", "--quiet"])
    env = {
        "GIT_AUTHOR_NAME": "Contextfish fixture generator",
        "GIT_AUTHOR_EMAIL": "fixtures@example.invalid",
        "GIT_COMMITTER_NAME": "Contextfish fixture generator",
        "GIT_COMMITTER_EMAIL": "fixtures@example.invalid",
        "GIT_AUTHOR_DATE": "2000-01-01T00:00:00+00:00",
        "GIT_COMMITTER_DATE": "2000-01-01T00:00:00+00:00",
    }
    _run_git(repo, ["add", "--all"], env=env)
    _run_git(repo, ["commit", "--quiet", "-m", "generated evaluator fixture"], env=env)
    commit = _run_git(repo, ["rev-parse", "HEAD"])
    return {
        "id": case_id,
        "split": case.get("split"),
        "archetype": case.get("archetype"),
        "repo_path": str(repo),
        "base_commit": commit,
        "source_sha256": _sha256(_canonical_json(file_hashes)),
        "file_sha256": file_hashes,
        "task": case.get("task"),
        "diagnostics": case.get("diagnostics", ""),
        "budget": case.get("budget"),
        "evidence": case.get("evidence", []),
        "negative_evidence": case.get("negative_evidence", []),
        "relationship_pairs": case.get("relationship_pairs", []),
        "expected_invariants": case.get("expected_invariants", {}),
    }


def materialize_split(
    split: str,
    destination: str | Path,
    *,
    freeze_marker: str | Path | None = None,
    spec_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    spec = read_spec(split, freeze_marker=freeze_marker, spec_dir=spec_dir)
    base = Path(destination).resolve()
    if base.exists() and any(base.iterdir()):
        raise FileExistsError(f"fixture output directory is not empty: {base}")
    base.mkdir(parents=True, exist_ok=True)
    results = [
        materialize_case(case, base / case["id"])
        for case in spec["cases"]
    ]
    manifest = {
        "schema": "contextfish.evaluator.materialized-fixtures.v1",
        "suite": spec.get("suite"),
        "split": split,
        "status": spec.get("status"),
        "generated_not_real_heldout": spec.get("generated_not_real_heldout", False),
        "spec_sha256": _sha256(spec_paths(spec_dir)[0 if split == "development" else 1].read_bytes()),
        "cases": results,
    }
    (base / "fixtures.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return results

