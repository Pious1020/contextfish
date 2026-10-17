"""Create an append-only, portable evidence bundle for evaluator-loop round one.

The frozen Contextfish sources are snapshotted on the first run and never
overwritten. Run exports are numbered; they omit upstream worktrees and include
hash inventories instead. Native coding artifacts are exported only after a
batch-specific completion signal, so the exporter does not scan live batches.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import platform
import stat
import subprocess
import sys
import tarfile
from datetime import datetime, timezone
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
RUN_ROOT = ROOT / "runs/evaluator-loop"
EVIDENCE_ROOT = ROOT / "docs/evidence/evaluator-loop/round1"
EXPORTER_PATH = ROOT / "bench/archive_evaluator_loop.py"

REPORTS = {
    "development-exploratory": RUN_ROOT / "round1-development",
    "development-frozen": RUN_ROOT / "round1-development-frozen",
    "confirmation": RUN_ROOT / "round1-confirmation",
}
SUMMARY_INPUTS = {
    "summary-development-exploratory.json": Path("/tmp/evaluator-round1-development-exploratory-summary.json"),
    "summary-development-frozen.json": Path("/tmp/evaluator-round1-development-frozen-summary.json"),
    "summary-confirmation-generated.json": Path("/tmp/evaluator-round1-confirmation-summary.json"),
}
SUMMARY_REPORTS = {
    "summary-development-exploratory.json": "development-exploratory",
    "summary-development-frozen.json": "development-frozen",
    "summary-confirmation-generated.json": "confirmation",
}
TRAINING_FIXTURE_SOURCE = Path("/tmp/contextfish-evaluator-dev-v2/fixtures.json")
TRAINING_FIXTURE_SHA256 = "c2dcb2ea1d354694267c034b0ad3461dd4dbb839881b814bccc882cf5bd0de63"

NATIVE_TASKS = {
    "more-itertools-1304": {
        "run_directory": "more-itertools",
        "origin": "https://github.com/more-itertools/more-itertools.git",
        "issue": "https://github.com/more-itertools/more-itertools/issues/1304",
        "manifest": "bench/manifests/more-itertools-1304.json",
    },
    "psf__requests-1963": {
        "run_directory": "requests-1963",
        "origin": "https://github.com/psf/requests.git",
        "issue": "https://github.com/psf/requests/issues/1963",
        "manifest": "bench/manifests/requests-1963.native.json",
    },
    "psf__requests-2317": {
        "run_directory": "requests-2317",
        "origin": "https://github.com/psf/requests.git",
        "issue": "https://github.com/psf/requests/issues/2317",
        "manifest": "bench/manifests/requests-2317.native.json",
    },
}

RUN_INPUT_FILES = (
    "round1-freeze.json",
    "round1-coding-config.json",
    "round1-coding-plan.json",
    "round1-replication-config.json",
    "round1-replication-plan.json",
)
NATIVE_BATCH_SPECS = (
    {
        "name": "initial",
        "directory": "round1-coding",
        "plan": "round1-coding-plan.json",
        "config": "round1-coding-config.json",
        "count_field": "new_agent_attempts_planned",
    },
    {
        "name": "replication",
        "directory": "round1-replication",
        "plan": "round1-replication-plan.json",
        "config": "round1-replication-config.json",
        "count_field": "new_attempts",
    },
)
SOURCE_ROOT_FILES = (
    "README.md",
    "IMPLEMENTATION_CONTRACT.md",
    "MANIFEST.in",
    "pyproject.toml",
    "uv.lock",
)
SOURCE_BENCH_FILES = (
    "bench/evaluator_compare.py",
    "bench/evaluator_fixtures.py",
    "bench/selection_quality.py",
    "bench/grade_more_itertools_1304.py",
    "bench/grade_requests_1963.py",
    "bench/grade_requests_2317.py",
    "bench/train_calibrated.py",
    "bench/summarize_evaluators.py",
    "bench/README.md",
    "bench/manifests/more-itertools-1304.json",
    "bench/manifests/requests-1963.native.json",
    "bench/manifests/requests-2317.native.json",
)
KEEP_ATTEMPT_FILES = {
    "agent.json",
    "record.json",
    "request.json",
    "prompt.md",
    "patch.diff",
    "pack.md",
}
LOG_PREFIXES = ("runner", "test", "grader", "lint", "apply")
SKIP_HASH_DIRS = {".git", ".venv", "__pycache__", "target", "node_modules"}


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


def _safe_relative(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def _frozen_source_paths() -> list[Path]:
    paths = [p for p in (ROOT / "src/contextfish").rglob("*") if p.is_file()]
    paths = [p for p in paths if not any(part in SKIP_HASH_DIRS for part in p.relative_to(ROOT).parts)]
    paths.extend(ROOT / rel for rel in SOURCE_ROOT_FILES + SOURCE_BENCH_FILES)
    tests = [p for p in (ROOT / "tests").rglob("*.py") if p.is_file()]
    paths.extend(tests)
    evaluator_docs = [
        p for p in (ROOT / "docs").glob("EVALUATOR*.md") if p.is_file()
    ]
    paths.extend(evaluator_docs)
    unique = {p.resolve() for p in paths if p.is_file()}
    return sorted(unique, key=lambda p: p.relative_to(ROOT).as_posix())


def _implementation_fingerprint() -> str:
    sys.path.insert(0, str(ROOT))
    from bench.evaluator_fixtures import implementation_fingerprint

    return implementation_fingerprint(ROOT)


def _deterministic_tar_gz(paths: Iterable[Path]) -> bytes:
    raw_tar = io.BytesIO()
    with tarfile.open(fileobj=raw_tar, mode="w", format=tarfile.PAX_FORMAT) as archive:
        for path in sorted(paths, key=lambda p: p.relative_to(ROOT).as_posix()):
            arcname = path.relative_to(ROOT).as_posix()
            data = path.read_bytes()
            info = tarfile.TarInfo(arcname)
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


def _git_provenance() -> dict[str, Any]:
    def run(args: list[str]) -> str | None:
        result = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, check=False)
        return result.stdout.strip() if result.returncode == 0 else None

    revision = run(["git", "rev-parse", "HEAD"])
    if revision and (len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision.lower())):
        revision = None
    status = run(["git", "status", "--short", "--branch"])
    return {
        "revision": revision,
        "status_summary": status.splitlines()[0] if status else None,
        "committed_revision_available": revision is not None,
    }


def capture_frozen_source(freeze: dict[str, Any]) -> dict[str, Any]:
    """Capture the frozen implementation once, before later rounds can edit it."""
    expected = freeze.get("implementation_sha256")
    if not isinstance(expected, str):
        raise ValueError("freeze marker has no implementation fingerprint")
    archive_path = EVIDENCE_ROOT / "frozen-implementation.tar.gz"
    manifest_path = EVIDENCE_ROOT / "frozen-implementation.manifest.json"
    current = _implementation_fingerprint()
    paths = _frozen_source_paths()
    file_rows = [
        {
            "path": _safe_relative(path, ROOT),
            "bytes": path.stat().st_size,
            "sha256": _sha256_file(path),
        }
        for path in paths
    ]
    if not archive_path.exists():
        if current != expected:
            raise ValueError(
                f"cannot snapshot frozen source: current implementation {current} does not match {expected}"
            )
        EVIDENCE_ROOT.mkdir(parents=True, exist_ok=True)
        archive_data = _deterministic_tar_gz(paths)
        archive_path.write_bytes(archive_data)
        manifest = {
            "schema": "contextfish.evaluator-round1-source-archive.v1",
            "captured_at_utc": _utc_now(),
            "freeze_implementation_sha256": expected,
            "current_implementation_sha256_at_capture": current,
            "archive": archive_path.name,
            "archive_bytes": len(archive_data),
            "archive_sha256": _sha256_bytes(archive_data),
            "git": _git_provenance(),
            "project_license": {
                "declared_in_pyproject": False,
                "root_license_files": [p.name for p in ROOT.glob("LICENSE*") if p.is_file()],
                "status": "No project license declaration or root license file was present at capture.",
            },
            "files": file_rows,
            "hash_scope": (
                "implementation_fingerprint is the freeze harness algorithm; file rows also inventory the "
                "packaged source, tests, selected evaluator docs, config, and task manifests."
            ),
        }
        _write_json(manifest_path, manifest)
    else:
        if not manifest_path.is_file():
            raise ValueError("frozen source archive exists without its manifest; refusing to replace it")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("freeze_implementation_sha256") != expected:
            raise ValueError("existing source archive is bound to a different freeze")
        if manifest.get("archive_sha256") != _sha256_file(archive_path):
            raise ValueError("frozen source archive failed its recorded SHA-256")
    return {
        "archive": archive_path.name,
        "manifest": manifest_path.name,
        "freeze_implementation_sha256": expected,
        "current_implementation_sha256": current,
        "current_matches_freeze": current == expected,
        "archive_sha256": _sha256_file(archive_path),
    }


def _metric_integrity(metric: Any, *, relationship: bool = False) -> tuple[bool, str | None]:
    if metric is None:
        return True, None
    if not isinstance(metric, dict):
        return False, "metric is not an object or null"
    if relationship:
        count = metric.get("requirement_count")
        items = metric.get("requirements")
        if not isinstance(count, int) or not isinstance(items, list) or len(items) != count:
            return False, "relationship requirement list/count mismatch"
        matched = sum(item.get("matched") is True for item in items if isinstance(item, dict))
        if matched != metric.get("matched_count") or matched + sum(
            item.get("matched") is False for item in items if isinstance(item, dict)
        ) != count:
            return False, "relationship matched/unmatched counts do not add to requirement_count"
        return True, None
    count = metric.get("requirement_count")
    matched = metric.get("matched_requirements")
    items = metric.get("requirements")
    if not isinstance(count, int) or not isinstance(matched, int) or not isinstance(items, list) or len(items) != count:
        return False, "evidence requirement list/count mismatch"
    matched_ids = metric.get("matched_ids")
    missed_ids = metric.get("missed_ids")
    if not isinstance(matched_ids, list) or not isinstance(missed_ids, list):
        return False, "evidence matched/missed IDs are not arrays"
    matched_rows = sum(item.get("matched") is True for item in items if isinstance(item, dict))
    missed_rows = sum(item.get("matched") is False for item in items if isinstance(item, dict))
    if matched_rows != matched or matched_rows + missed_rows != count:
        return False, "evidence matched/unmatched counts do not add to requirement_count"
    return True, None


def audit_report(run_name: str, run_dir: Path, freeze: dict[str, Any]) -> dict[str, Any]:
    plan_path, report_path, results_path = run_dir / "plan.json", run_dir / "report.json", run_dir / "results.jsonl"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    report = json.loads(report_path.read_text(encoding="utf-8"))
    rows = report.get("results")
    if not isinstance(rows, list):
        raise ValueError(f"{run_name} report has no results array")
    jsonl_rows = [json.loads(line) for line in results_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    raw_jsonl_matches = jsonl_rows == rows
    expected_split = "confirmation" if run_name == "confirmation" else "development"
    frozen_run = run_name in {"development-frozen", "confirmation"}
    expected_ids = freeze.get("confirmation_ids" if expected_split == "confirmation" else "development_ids", [])
    task_ids = [task.get("id") for task in plan.get("tasks", []) if isinstance(task, dict)]
    evaluators = plan.get("evaluators", [])
    selector_rows = plan.get("selectors", [])
    stockfish_selector = plan.get("stockfish_selector")
    stockfish_tasks = set(plan.get("stockfish_task_ids", [])) if stockfish_selector else set()
    expected_keys = set()
    for task_id in task_ids:
        selectors = list(selector_rows)
        if task_id in stockfish_tasks:
            selectors.append(stockfish_selector)
        for evaluator in evaluators:
            for selector in selectors:
                expected_keys.add((task_id, evaluator, selector))
    observed_keys: list[tuple[str, str, str]] = []
    row_map: dict[tuple[str, str, str], dict[str, Any]] = {}
    statuses: dict[str, int] = {}
    evidence_check_count = 0
    evidence_check_failures: list[str] = []
    all_sources_verified = True
    over_budget_count = 0
    for row in rows:
        key = (str(row.get("task_id")), str(row.get("evaluator")), str(row.get("selector")))
        observed_keys.append(key)
        if key in row_map:
            evidence_check_failures.append(f"duplicate result key {key}")
        row_map[key] = row
        status = str(row.get("status", "missing"))
        statuses[status] = statuses.get(status, 0) + 1
        all_sources_verified &= row.get("source_verified") is True
        budget, tokens = row.get("budget"), row.get("tokens")
        if isinstance(budget, int) and isinstance(tokens, int) and tokens > budget:
            over_budget_count += 1
        for field in ("positive_evidence", "candidate_pool_evidence_availability", "negative_evidence"):
            ok, error = _metric_integrity(row.get(field))
            evidence_check_count += int(row.get(field) is not None)
            if not ok:
                evidence_check_failures.append(f"{key} {field}: {error}")
        ok, error = _metric_integrity(row.get("relationships"), relationship=True)
        if not ok:
            evidence_check_failures.append(f"{key} relationships: {error}")
        if not isinstance(row.get("missing_source_requirements"), list):
            evidence_check_failures.append(f"{key} missing_source_requirements absent")
        if not isinstance(row.get("availability_limited_misses"), list):
            evidence_check_failures.append(f"{key} availability_limited_misses absent")

    pool_by_task: dict[str, set[str]] = {}
    objective_by_task_evaluator: dict[tuple[str, str], dict[str, set[str]]] = {}
    for row in rows:
        task_id, evaluator, selector = str(row.get("task_id")), str(row.get("evaluator")), str(row.get("selector"))
        pool = row.get("candidate_pool_sha256")
        objective = row.get("candidate_problem_sha256")
        if isinstance(pool, str):
            pool_by_task.setdefault(task_id, set()).add(pool)
        if isinstance(objective, str):
            objective_by_task_evaluator.setdefault((task_id, evaluator), {}).setdefault(selector, set()).add(objective)

    pool_checks = {
        task_id: {"candidate_pool_sha256": sorted(values), "fixed_across_treatments": len(values) == 1}
        for task_id, values in sorted(pool_by_task.items())
    }
    objective_checks = {}
    for (task_id, evaluator), selector_map in sorted(objective_by_task_evaluator.items()):
        hashes_by_selector = {selector: sorted(values) for selector, values in sorted(selector_map.items())}
        all_hashes = {value for values in selector_map.values() for value in values}
        objective_checks[f"{task_id}/{evaluator}"] = {
            "candidate_problem_sha256_by_selector": hashes_by_selector,
            "fixed_across_selectors": len(all_hashes) == 1 and all(len(v) == 1 for v in selector_map.values()),
        }

    expected_result_count = len(expected_keys)
    observed_key_set = set(observed_keys)
    missing_keys = sorted(expected_keys - observed_key_set)
    unexpected_keys = sorted(observed_key_set - expected_keys)
    duplicate_count = len(observed_keys) - len(observed_key_set)
    plan_equals_report = report.get("plan") == plan
    freeze_hash_matches = plan.get("freeze_marker_sha256") == _sha256_file(RUN_ROOT / "round1-freeze.json")
    report_spec_hash_matches_freeze = plan.get("fixture_spec_sha256") == freeze.get(
        "confirmation_spec_sha256" if expected_split == "confirmation" else "development_spec_sha256"
    )
    implementation_matches_freeze = plan.get("implementation_sha256") == freeze.get("implementation_sha256")
    ids_match_freeze = sorted(task_ids) == sorted(expected_ids)
    unique_pools = all(item["fixed_across_treatments"] for item in pool_checks.values())
    objective_stable = all(item["fixed_across_selectors"] for item in objective_checks.values())
    expected_objective_groups = len(task_ids) * len(evaluators)
    objective_groups_complete = len(objective_checks) == expected_objective_groups

    failures = list(evidence_check_failures)
    if not raw_jsonl_matches:
        failures.append("results.jsonl records differ from report.results")
    if not plan_equals_report:
        failures.append("report-embedded plan differs from plan.json")
    if frozen_run and not freeze_hash_matches:
        failures.append("run plan freeze-marker SHA differs from round1-freeze.json")
    if not report_spec_hash_matches_freeze:
        failures.append("run plan fixture-spec hash differs from freeze marker")
    if frozen_run and not implementation_matches_freeze:
        failures.append("run plan implementation hash differs from freeze marker")
    if not ids_match_freeze:
        failures.append("run task IDs differ from freeze roster")
    if missing_keys or unexpected_keys or duplicate_count:
        failures.append("result keys do not match the frozen task/evaluator/selector plan")
    if len(pool_by_task) != len(task_ids) or not unique_pools:
        failures.append("candidate pools are not fixed across evaluators and selectors")
    if not objective_stable:
        failures.append("a selector changed the candidate objective within an evaluator/task")
    if not objective_groups_complete:
        failures.append("candidate objective fingerprints are missing for a task/evaluator group")
    if any(status != "ok" for status in statuses) or report.get("errors") != 0:
        failures.append("report contains errors or non-ok result rows")
    if not all_sources_verified:
        failures.append("at least one result did not verify source content")
    if over_budget_count:
        failures.append(f"{over_budget_count} result(s) exceed their render budget")

    return {
        "run": run_name,
        "split": expected_split,
        "frozen_comparison": frozen_run,
        "report_sha256": _sha256_file(report_path),
        "plan_sha256": _sha256_file(plan_path),
        "results_jsonl_sha256": _sha256_file(results_path),
        "task_count": len(task_ids),
        "evaluator_roster": evaluators,
        "selector_roster": selector_rows + ([stockfish_selector] if stockfish_selector else []),
        "expected_stockfish_tasks": sorted(stockfish_tasks),
        "expected_result_count": expected_result_count,
        "observed_result_count": len(rows),
        "status_counts": statuses,
        "reported_error_count": report.get("errors"),
        "raw_results_jsonl_matches_report": raw_jsonl_matches,
        "report_embedded_plan_matches_plan_json": plan_equals_report,
        "freeze_hash_matches": freeze_hash_matches,
        "fixture_spec_hash_matches_freeze_metadata": report_spec_hash_matches_freeze,
        "implementation_hash_matches_freeze": implementation_matches_freeze,
        "task_ids_match_freeze_roster": ids_match_freeze,
        "all_candidate_pools_fixed_across_treatments": unique_pools,
        "candidate_pool_hashes_by_task": pool_checks,
        "all_objectives_fixed_across_selectors": objective_stable,
        "all_task_evaluator_objective_groups_present": objective_groups_complete,
        "candidate_problem_hashes_by_task_evaluator": objective_checks,
        "raw_evidence_metrics_checked": evidence_check_count,
        "raw_evidence_integrity_failures": evidence_check_failures,
        "all_source_content_verified": all_sources_verified,
        "over_budget_records": over_budget_count,
        "missing_result_keys": [list(key) for key in missing_keys],
        "unexpected_result_keys": [list(key) for key in unexpected_keys],
        "duplicate_result_key_count": duplicate_count,
        "failures": failures,
        "passed": not failures,
    }


def _summary_bytes(name: str, path: Path) -> tuple[bytes, dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    value = json.loads(path.read_text(encoding="utf-8"))
    report_name = SUMMARY_REPORTS[name]
    report_path = REPORTS[report_name] / "report.json"
    expected_sha = _sha256_file(report_path)
    if value.get("source_report_sha256") != expected_sha:
        raise ValueError(f"summary {path} does not bind the current {report_name} report")
    source_path = value.get("source_report_path")
    if isinstance(source_path, str):
        value["source_report_path"] = _safe_relative(report_path, ROOT)
    provenance = {
        "input_path": str(path),
        "input_sha256": _sha256_file(path),
        "normalized_source_report_path": value.get("source_report_path"),
        "source_report_sha256": expected_sha,
    }
    return _json_bytes(value), provenance


def _copy_file(
    source: Path,
    target: Path,
    ledger: list[dict[str, Any]],
    *,
    role: str,
    export_root: Path,
) -> None:
    if not source.is_file():
        raise FileNotFoundError(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    data = source.read_bytes()
    target.write_bytes(data)
    ledger.append({
        "path": target.relative_to(export_root).as_posix(),
        "source": source.as_posix(),
        "bytes": len(data),
        "sha256": _sha256_bytes(data),
        "role": role,
    })


def _copy_run_inputs(export_dir: Path, file_rows: list[dict[str, Any]]) -> None:
    for name, run_dir in REPORTS.items():
        for filename in ("plan.json", "report.json", "results.jsonl"):
            src = run_dir / filename
            dst = export_dir / "runs" / name / filename
            _copy_file(src, dst, file_rows, role="raw-evaluator-comparison-output", export_root=export_dir)
    for filename in RUN_INPUT_FILES:
        src = RUN_ROOT / filename
        _copy_file(src, export_dir / "run-plans" / filename, file_rows, role="round1-freeze-or-coding-plan", export_root=export_dir)
    for rel in ("bench/manifests/more-itertools-1304.json", "bench/manifests/requests-1963.native.json", "bench/manifests/requests-2317.native.json"):
        _copy_file(ROOT / rel, export_dir / "provenance" / Path(rel).name, file_rows, role="native-task-manifest", export_root=export_dir)
    _copy_file(EVIDENCE_ROOT / "README.md", export_dir / "README.md", file_rows, role="evidence-readme", export_root=export_dir)
    for rel in (
        "bench/train_calibrated.py",
        "bench/summarize_evaluators.py",
        "bench/summarize_repeated.py",
        "bench/README.md",
    ):
        src = ROOT / rel
        if src.is_file():
            _copy_file(src, export_dir / "provenance" / Path(rel).name, file_rows, role="native-runner-source", export_root=export_dir)
    source_tar = EVIDENCE_ROOT / "frozen-implementation.tar.gz"
    _copy_file(source_tar, export_dir / "source" / source_tar.name, file_rows, role="frozen-source-archive", export_root=export_dir)
    _copy_file(EVIDENCE_ROOT / "frozen-implementation.manifest.json", export_dir / "source" / "frozen-implementation.manifest.json", file_rows, role="frozen-source-manifest", export_root=export_dir)


def _hash_tree(root: Path) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    total_bytes = 0
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(root)
        if any(part in SKIP_HASH_DIRS for part in relative.parts):
            continue
        size = path.stat().st_size
        total_bytes += size
        rows.append({"path": relative.as_posix(), "bytes": size, "sha256": _sha256_file(path)})
    return {"file_count": len(rows), "total_bytes": total_bytes, "files": rows}


def _normalized_usage(record: dict[str, Any] | None, agent: dict[str, Any] | None) -> dict[str, Any]:
    usage: Any = record.get("usage") if isinstance(record, dict) else None
    if not isinstance(usage, dict) and isinstance(agent, dict):
        usage = agent.get("usage")
    if not isinstance(usage, dict):
        return {"status": "not-recorded"}
    raw = usage.get("raw")
    totals = raw.get("totals") if isinstance(raw, dict) else None
    input_tokens = usage.get("input_tokens")
    cached_tokens = usage.get("cached_input_tokens")
    output_tokens = usage.get("output_tokens")
    if isinstance(input_tokens, bool) or not isinstance(input_tokens, int):
        input_tokens = totals.get("input_tokens") if isinstance(totals, dict) else None
    if isinstance(cached_tokens, bool) or not isinstance(cached_tokens, int):
        cached_tokens = totals.get("cached_input_tokens") if isinstance(totals, dict) else None
    if isinstance(output_tokens, bool) or not isinstance(output_tokens, int):
        output_tokens = totals.get("output_tokens") if isinstance(totals, dict) else None
    uncached = totals.get("uncached_input_tokens_if_input_includes_cache") if isinstance(totals, dict) else None
    if isinstance(uncached, bool) or not isinstance(uncached, int):
        if isinstance(input_tokens, int) and isinstance(cached_tokens, int):
            uncached = max(0, input_tokens - cached_tokens)
    total = usage.get("total_tokens")
    if isinstance(total, bool) or not isinstance(total, int):
        total = input_tokens + output_tokens if isinstance(input_tokens, int) and isinstance(output_tokens, int) else None
    turns = raw.get("completed_turns", []) if isinstance(raw, dict) else []
    return {
        "status": "normalized",
        "source": (raw.get("source") if isinstance(raw, dict) else None) or (agent.get("usage_source") if isinstance(agent, dict) else None),
        "completed_turn_count": len(turns) if isinstance(turns, list) else None,
        "input_tokens_reported": input_tokens,
        "cached_input_tokens_reported": cached_tokens,
        "uncached_input_tokens_if_input_includes_cache": uncached,
        "output_tokens_reported": output_tokens,
        "total_tokens_reported": total,
        "accounting_note": "Cached input is reported as a subset when the provider's input count includes cache; it is not added again to total.",
    }


def _reduced_record_mismatches(
    record: dict[str, Any],
    reduced: dict[str, Any],
    artifact_name: str,
    *,
    comparison_group: str | None = None,
) -> list[str]:
    agent = record.get("agent") if isinstance(record.get("agent"), dict) else {}
    independent_test = record.get("independent_test") if isinstance(record.get("independent_test"), dict) else {}
    usage = record.get("usage") if isinstance(record.get("usage"), dict) else {}
    raw = usage.get("raw") if isinstance(usage.get("raw"), dict) else {}
    totals = raw.get("totals") if isinstance(raw.get("totals"), dict) else {}
    implementation = record.get("implementation") if isinstance(record.get("implementation"), dict) else {}
    expected = {
        "task_id": record.get("task_id"),
        "arm": record.get("arm"),
        "attempt": record.get("attempt"),
        "solved": record.get("solved"),
        "agent_status": agent.get("status"),
        "agent_timed_out": agent.get("timed_out"),
        "independent_test_status": independent_test.get("status"),
        "input_tokens": usage.get("input_tokens"),
        "cached_input_tokens": usage.get("cached_input_tokens"),
        "uncached_input_tokens": totals.get("uncached_input_tokens_if_input_includes_cache"),
        "output_tokens": usage.get("output_tokens"),
        "total_tokens": usage.get("total_tokens"),
        "agent_duration_seconds": agent.get("duration_seconds"),
        "attempt_elapsed_seconds": record.get("elapsed_seconds"),
        "pipeline_source_sha256": implementation.get("pipeline_source_sha256"),
        "artifact_name": artifact_name,
    }
    if comparison_group is not None:
        expected["comparison_group"] = comparison_group
    return [
        f"{key}: expected {value!r}, got {reduced.get(key)!r}"
        for key, value in expected.items()
        if reduced.get(key) != value
    ]


def _audit_combined_results(
    combined_value: dict[str, Any],
    source_records: dict[tuple[str, str, int, str], dict[str, Any]],
) -> tuple[dict[str, Any], list[str]]:
    failures: list[str] = []
    reduced_rows = combined_value.get("records")
    if not isinstance(reduced_rows, list):
        return {"declares_complete": combined_value.get("complete") is True, "record_count": None}, ["round1-combined-results.json has no records list"]

    spec_by_name = {spec["name"]: spec for spec in NATIVE_BATCH_SPECS}
    expected_by_group: dict[tuple[str, str, int, str], dict[str, Any]] = {}
    for (batch_name, task_id, attempt, arm), record in source_records.items():
        spec = spec_by_name[batch_name]
        task_directory = NATIVE_TASKS.get(task_id, {}).get("run_directory")
        if task_directory is None:
            failures.append(f"combined result source uses unknown task {task_id}")
            continue
        group = str((RUN_ROOT / spec["directory"] / task_directory).resolve())
        key = (group, task_id, attempt, arm)
        if key in expected_by_group:
            failures.append(f"duplicate raw group-aware attempt identity {key}")
        expected_by_group[key] = record

    observed_keys: list[tuple[str, str, int, str]] = []
    mismatch_count = 0
    rows_by_arm: dict[str, list[dict[str, Any]]] = {}
    for row in reduced_rows:
        if not isinstance(row, dict):
            failures.append("combined results contains a non-object record")
            mismatch_count += 1
            continue
        key = (
            str(row.get("comparison_group")),
            str(row.get("task_id")),
            int(row.get("attempt", -1)),
            str(row.get("arm")),
        )
        observed_keys.append(key)
        rows_by_arm.setdefault(key[3], []).append(row)
        source = expected_by_group.get(key)
        if source is None:
            failures.append(f"combined results contains unknown group-aware attempt {key}")
            mismatch_count += 1
            continue
        artifact_name = Path(str(source.get("artifact_dir", ""))).name
        mismatches = _reduced_record_mismatches(source, row, artifact_name, comparison_group=key[0])
        if mismatches:
            failures.append(f"combined attempt {key} projection mismatch: {'; '.join(mismatches)}")
            mismatch_count += 1

    expected_keys = set(expected_by_group)
    unique_observed = set(observed_keys)
    if len(unique_observed) != len(observed_keys):
        failures.append("combined results contains duplicate group-aware attempt identities")
    if unique_observed != expected_keys or len(reduced_rows) != len(expected_keys):
        failures.append("combined results group-aware roster differs from raw attempt records")
    if combined_value.get("complete") is not True:
        failures.append("combined results does not declare complete=true")

    metric_fields = {
        "input_tokens": "input_tokens",
        "cached_input_tokens": "cached_input_tokens",
        "uncached_input_tokens": "uncached_input_tokens",
        "output_tokens": "output_tokens",
        "total_tokens": "total_tokens",
        "agent_duration_seconds": "agent_duration_seconds",
        "attempt_elapsed_seconds": "attempt_elapsed_seconds",
    }
    summary_by_arm = combined_value.get("summary_by_arm")
    if not isinstance(summary_by_arm, dict):
        failures.append("combined results has no summary_by_arm object")
        summary_by_arm = {}
    arm_audits: dict[str, Any] = {}
    expected_arms = {key[3] for key in expected_keys}
    if set(summary_by_arm) != expected_arms:
        failures.append("combined summary arm roster differs from raw attempt records")
    for arm in sorted(expected_arms | set(summary_by_arm)):
        rows = rows_by_arm.get(arm, [])
        summary = summary_by_arm.get(arm, {})
        if not isinstance(summary, dict):
            summary = {}
        arm_failures: list[str] = []
        if summary.get("attempt_count") != len(rows):
            arm_failures.append("attempt_count mismatch")
        solved_count = sum(row.get("solved") is True for row in rows)
        error_count = sum(row.get("error") is not None for row in rows)
        if summary.get("solved_count") != solved_count:
            arm_failures.append("solved_count mismatch")
        if summary.get("error_count") != error_count:
            arm_failures.append("error_count mismatch")
        metric_audits: dict[str, Any] = {}
        metrics = summary.get("metrics") if isinstance(summary.get("metrics"), dict) else {}
        for metric_name, source_field in metric_fields.items():
            metric = metrics.get(metric_name) if isinstance(metrics.get(metric_name), dict) else {}
            values = [row.get(source_field) for row in rows]
            observed_values = [value for value in values if isinstance(value, (int, float)) and not isinstance(value, bool)]
            value_sum = sum(observed_values)
            metric_ok = (
                len(observed_values) == len(rows)
                and metric.get("observed_count") == len(rows)
                and metric.get("missing_count") == 0
                and isinstance(metric.get("sum_observed"), (int, float))
                and not isinstance(metric.get("sum_observed"), bool)
                and math.isclose(float(metric["sum_observed"]), float(value_sum), rel_tol=1e-12, abs_tol=1e-8)
            )
            if not metric_ok:
                arm_failures.append(f"{metric_name} aggregate/missing-count mismatch")
            metric_audits[metric_name] = {
                "observed_rows": len(observed_values),
                "sum_from_records": value_sum if len(observed_values) == len(rows) else None,
                "reported_sum": metric.get("sum_observed"),
                "reported_missing_count": metric.get("missing_count"),
                "passed": metric_ok,
            }
        paired = summary.get("paired_records", [])
        paired_keys = {
            (str(row.get("comparison_group")), str(row.get("task_id")), int(row.get("attempt", -1)))
            for row in paired if isinstance(row, dict)
        }
        expected_pairs = {(group, task, attempt) for group, task, attempt, _arm in expected_keys}
        paired_ok = isinstance(paired, list) and len(paired) == len(paired_keys) and paired_keys == expected_pairs
        if not paired_ok:
            arm_failures.append("paired comparison keys cross groups, duplicate, or are incomplete")
        arm_audits[arm] = {
            "record_count": len(rows),
            "solved_count": solved_count,
            "error_count": error_count,
            "paired_record_count": len(paired) if isinstance(paired, list) else None,
            "pairing_group_keys_complete": paired_ok,
            "metrics": metric_audits,
            "failures": arm_failures,
        }
        if arm_failures:
            failures.extend(f"summary_by_arm.{arm}: {item}" for item in arm_failures)
    return {
        "path": "round1-combined-results.json",
        "declares_complete": combined_value.get("complete") is True,
        "record_count": len(reduced_rows),
        "expected_record_count": len(expected_keys),
        "group_aware_identity_count": len(unique_observed),
        "attempt_projection_mismatch_count": mismatch_count,
        "arm_summaries": arm_audits,
    }, failures


def _native_attempt_dirs(batch_names: set[str]) -> list[tuple[str, Path, Path]]:
    rows: list[tuple[str, Path, Path]] = []
    for spec in NATIVE_BATCH_SPECS:
        if spec["name"] not in batch_names:
            continue
        batch_root = RUN_ROOT / spec["directory"]
        for task_dir in sorted(batch_root.iterdir()) if batch_root.is_dir() else []:
            if not task_dir.is_dir():
                continue
            attempts_root = task_dir / "attempts"
            if not attempts_root.is_dir():
                continue
            for attempt_root in sorted(attempts_root.rglob("attempt-*")):
                if not attempt_root.is_dir():
                    continue
                for arm_dir in sorted(p for p in attempt_root.iterdir() if p.is_dir()):
                    rows.append((spec["name"], batch_root, arm_dir))
    return rows


def _native_expectations(selected_batch_names: set[str] | None = None) -> dict[str, Any]:
    batches: list[dict[str, Any]] = []
    selected_expected_total = 0
    round1_expected_total = 0
    for spec in NATIVE_BATCH_SPECS:
        plan_path, config_path = RUN_ROOT / spec["plan"], RUN_ROOT / spec["config"]
        if not plan_path.is_file() or not config_path.is_file():
            batches.append({"name": spec["name"], "status": "plan-or-config-missing", "expected_attempt_count": None})
            continue
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        config = json.loads(config_path.read_text(encoding="utf-8"))
        tasks = plan.get("tasks", [])
        arms = config.get("arms", [])
        repeat_count = plan.get("attempts_per_task", config.get("attempts"))
        count = len(tasks) * len(arms) * repeat_count if isinstance(repeat_count, int) else None
        if isinstance(count, int):
            round1_expected_total += count
            if selected_batch_names is None or spec["name"] in selected_batch_names:
                selected_expected_total += count
        batches.append({
            "name": spec["name"],
            "directory": spec["directory"],
            "plan": spec["plan"],
            "config": spec["config"],
            "plan_sha256": _sha256_file(plan_path),
            "config_sha256": _sha256_file(config_path),
            "planned_task_ids": tasks,
            "planned_arms": arms,
            "attempts_per_task": repeat_count,
            "expected_attempt_count": count,
            "plan_declared_attempt_count": plan.get(spec["count_field"], plan.get("new_attempts")),
            "selected_for_this_export": selected_batch_names is None or spec["name"] in selected_batch_names,
            "status": "selected" if selected_batch_names is None or spec["name"] in selected_batch_names else "pending-not-scanned",
        })
    return {
        "batches": batches,
        "expected_agent_attempt_count": selected_expected_total,
        "round1_expected_agent_attempt_count": round1_expected_total,
        "parent_reported_round1_native_total": 48,
        "parent_reported_status": (
            "both 24-attempt batches complete"
            if selected_batch_names == {"initial", "replication"}
            else "initial 24 complete; replication 24 pending"
        ),
    }


def _copy_native(
    export_dir: Path,
    file_rows: list[dict[str, Any]],
    *,
    batch_names: set[str],
    completion_confirmed: bool,
) -> dict[str, Any]:
    attempt_dirs = _native_attempt_dirs(batch_names)
    expectations = _native_expectations(batch_names)
    native_index: list[dict[str, Any]] = []
    usage_rows: list[dict[str, Any]] = []
    complete_record_count = 0
    usage_record_count = 0
    preserved_file_count = 0
    record_keys: set[tuple[str, str, int, str]] = set()
    source_records: dict[tuple[str, str, int, str], dict[str, Any]] = {}
    solved_count = 0
    independent_test_pass_count = 0
    attempt_integrity_failures: list[str] = []
    for batch_name, batch_root, arm_dir in attempt_dirs:
        relative = arm_dir.relative_to(batch_root)
        target_root = export_dir / "native" / batch_name / relative
        record_path, agent_path = arm_dir / "record.json", arm_dir / "agent.json"
        record = json.loads(record_path.read_text(encoding="utf-8")) if record_path.is_file() else None
        agent = json.loads(agent_path.read_text(encoding="utf-8")) if agent_path.is_file() else None
        if record is not None:
            complete_record_count += 1
            record_key = (batch_name, str(record.get("task_id")), int(record.get("attempt", -1)), str(record.get("arm")))
            record_keys.add(record_key)
            source_records[record_key] = record
            solved_count += record.get("solved") is True
            test_status = (
                record.get("independent_test", {}).get("status")
                if isinstance(record.get("independent_test"), dict)
                else record.get("independent_test_status")
            )
            independent_test_pass_count += test_status == "passed"
            if test_status != "passed" or record.get("solved") is not True:
                attempt_integrity_failures.append(f"{batch_name}/{relative.as_posix()}: not independently passing")
            if not (arm_dir / "request.json").is_file() or not agent_path.is_file() or not (arm_dir / "prompt.md").is_file() or not (arm_dir / "patch.diff").is_file():
                attempt_integrity_failures.append(f"{batch_name}/{relative.as_posix()}: required raw attempt artifact missing")
            if not isinstance(record.get("usage"), dict):
                attempt_integrity_failures.append(f"{batch_name}/{relative.as_posix()}: raw usage missing from record")
        normalized = _normalized_usage(record, agent)
        if normalized["status"] == "normalized":
            usage_record_count += 1
            input_tokens = normalized.get("input_tokens_reported")
            cached_tokens = normalized.get("cached_input_tokens_reported")
            uncached_tokens = normalized.get("uncached_input_tokens_if_input_includes_cache")
            output_tokens = normalized.get("output_tokens_reported")
            total_tokens = normalized.get("total_tokens_reported")
            numeric = all(isinstance(value, int) and not isinstance(value, bool) for value in (input_tokens, cached_tokens, uncached_tokens, output_tokens, total_tokens))
            formula_ok = (
                numeric
                and input_tokens == cached_tokens + uncached_tokens
                and total_tokens == input_tokens + output_tokens
                and 0 <= cached_tokens <= input_tokens
            )
            if not formula_ok:
                attempt_integrity_failures.append(f"{batch_name}/{relative.as_posix()}: usage totals do not reconcile without double-counting cache")
        usage_rows.append({"batch": batch_name, "artifact_path": relative.as_posix(), **normalized})
        copied: list[str] = []
        original_hashes: list[dict[str, Any]] = []
        for source in sorted(p for p in arm_dir.iterdir() if p.is_file()):
            name = source.name
            is_log = name.endswith(".log") and name.split(".", 1)[0].startswith(LOG_PREFIXES)
            relative_file = source.relative_to(arm_dir)
            if name == "pack.json":
                target = target_root / relative_file.parent / "pack.json.gz"
                target.parent.mkdir(parents=True, exist_ok=True)
                raw = source.read_bytes()
                packed = gzip.compress(raw, compresslevel=9, mtime=0)
                target.write_bytes(packed)
                file_rows.append({
                    "path": target.relative_to(export_dir).as_posix(),
                    "source": source.relative_to(ROOT).as_posix(),
                    "bytes": len(packed),
                    "sha256": _sha256_bytes(packed),
                    "source_bytes": len(raw),
                    "source_sha256": _sha256_bytes(raw),
                    "role": "gzip-compressed-native-pack-json",
                })
                original_hashes.append({"name": name, "bytes": len(raw), "sha256": _sha256_bytes(raw), "exported_as": "pack.json.gz"})
                copied.append(target.name)
                preserved_file_count += 1
                continue
            if name not in KEEP_ATTEMPT_FILES and not is_log and source.suffix.lower() not in {".json", ".jsonl", ".md", ".diff", ".txt", ".log"}:
                continue
            target = target_root / relative_file
            _copy_file(source, target, file_rows, role="native-attempt-artifact", export_root=export_dir)
            original_hashes.append({"name": name, "bytes": source.stat().st_size, "sha256": _sha256_file(source)})
            copied.append(name)
            preserved_file_count += 1

        omitted_trees: dict[str, Any] = {}
        for tree_name in ("workspace", "grader_checkout"):
            source_tree = arm_dir / tree_name
            if source_tree.is_dir():
                omitted_trees[tree_name] = _hash_tree(source_tree)
        hash_inventory_path = target_root / "omitted-source-file-hashes.json"
        if omitted_trees:
            _write_json(hash_inventory_path, omitted_trees)
            file_rows.append({
                "path": hash_inventory_path.relative_to(export_dir).as_posix(),
                "source": arm_dir.relative_to(ROOT).as_posix(),
                "bytes": hash_inventory_path.stat().st_size,
                "sha256": _sha256_file(hash_inventory_path),
                "role": "hash-inventory-for-omitted-worktrees",
            })
        _write_json(target_root / "usage-normalized.json", normalized)
        file_rows.append({
            "path": (target_root / "usage-normalized.json").relative_to(export_dir).as_posix(),
            "source": record_path.relative_to(ROOT).as_posix() if record_path.is_file() else agent_path.relative_to(ROOT).as_posix() if agent_path.is_file() else None,
            "bytes": (target_root / "usage-normalized.json").stat().st_size,
            "sha256": _sha256_file(target_root / "usage-normalized.json"),
            "role": "normalized-usage-overlay",
        })
        native_index.append({
            "batch": batch_name,
            "artifact_path": relative.as_posix(),
            "task_id": record.get("task_id") if isinstance(record, dict) else relative.parts[0],
            "attempt": record.get("attempt") if isinstance(record, dict) else None,
            "arm": record.get("arm") if isinstance(record, dict) else relative.name,
            "record_present": record_path.is_file(),
            "request_present": (arm_dir / "request.json").is_file(),
            "agent_present": agent_path.is_file(),
            "patch_present": (arm_dir / "patch.diff").is_file(),
            "prompt_present": (arm_dir / "prompt.md").is_file(),
            "pack_json_present": (arm_dir / "pack.json").is_file(),
            "test_logs_present": any(p.name.startswith("test.") and p.suffix == ".log" for p in arm_dir.iterdir() if p.is_file()),
            "record_status": record.get("independent_test", {}).get("status") if isinstance(record, dict) and isinstance(record.get("independent_test"), dict) else record.get("solved") if isinstance(record, dict) else None,
            "solved": record.get("solved") if isinstance(record, dict) else None,
            "copied_files": sorted(copied),
            "source_file_hashes": original_hashes,
            "omitted_worktree_hash_inventory": bool(omitted_trees),
        })

    _write_json(export_dir / "native" / "index.json", native_index)
    file_rows.append({
        "path": "native/index.json",
        "source": "runs/evaluator-loop/round1-coding and round1-replication",
        "bytes": (export_dir / "native/index.json").stat().st_size,
        "sha256": _sha256_file(export_dir / "native/index.json"),
        "role": "native-attempt-index",
    })
    usage_summary = {
        "schema": "contextfish.evaluator-round1-native-usage.v1",
        "accounting_note": "Raw record.json and agent.json usage are preserved. Cached input is separately reported and never added to total a second time.",
        "normalized_attempts": usage_rows,
        "normalized_attempt_count": usage_record_count,
        "attempts_with_record": complete_record_count,
    }
    _write_json(export_dir / "native" / "usage-summary.json", usage_summary)
    file_rows.append({
        "path": "native/usage-summary.json",
        "source": "native attempt record/agent usage fields",
        "bytes": (export_dir / "native/usage-summary.json").stat().st_size,
        "sha256": _sha256_file(export_dir / "native/usage-summary.json"),
        "role": "normalized-native-usage",
    })
    run_output_failures: list[str] = []
    run_output_audits: list[dict[str, Any]] = []
    for spec in NATIVE_BATCH_SPECS:
        if spec["name"] not in batch_names:
            continue
        batch_root = RUN_ROOT / spec["directory"]
        task_result_rows = 0
        task_manifest: dict[str, Any] = {}
        for task_id, meta in NATIVE_TASKS.items():
            run_task_dir = batch_root / meta["run_directory"]
            if not run_task_dir.is_dir():
                run_output_failures.append(f"{spec['name']}/{task_id}: task output directory missing")
                continue
            results_jsonl = run_task_dir / "results.jsonl"
            if not results_jsonl.is_file():
                run_output_failures.append(f"{spec['name']}/{task_id}: raw results.jsonl missing")
            else:
                rows = [json.loads(line) for line in results_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
                task_result_rows += len(rows)
                seen_task_keys: set[tuple[str, str, int, str]] = set()
                for row in rows:
                    key = (spec["name"], str(row.get("task_id")), int(row.get("attempt", -1)), str(row.get("arm")))
                    seen_task_keys.add(key)
                    if source_records.get(key) != row:
                        run_output_failures.append(f"{spec['name']}/{task_id}/{key[2]}/{key[3]}: results.jsonl differs from record.json")
                expected_task_keys = {key for key in record_keys if key[0] == spec["name"] and key[1] == task_id}
                if seen_task_keys != expected_task_keys:
                    run_output_failures.append(f"{spec['name']}/{task_id}: raw results roster differs from archived attempt records")
            task_manifest[task_id] = {
                "run_directory": meta["run_directory"],
                "results_sha256": _sha256_file(results_jsonl) if results_jsonl.is_file() else None,
            }
        audit: dict[str, Any] = {
            "batch": spec["name"],
            "task_result_row_count": task_result_rows,
            "task_outputs": task_manifest,
        }
        if spec["directory"] == "round1-coding":
            combined = RUN_ROOT / "round1-coding-results.json"
            if not combined.is_file():
                run_output_failures.append("initial: round1-coding-results.json missing")
            else:
                combined_value = json.loads(combined.read_text(encoding="utf-8"))
                combined_rows = combined_value.get("records", [])
                combined_keys: set[tuple[str, str, int, str]] = set()
                mismatch_count = 0
                for reduced in combined_rows:
                    key = (spec["name"], str(reduced.get("task_id")), int(reduced.get("attempt", -1)), str(reduced.get("arm")))
                    combined_keys.add(key)
                    source_record = source_records.get(key)
                    if source_record is None:
                        run_output_failures.append(f"{spec['name']}: combined results contains unknown attempt {key[1:]}")
                        mismatch_count += 1
                        continue
                    artifact_name = Path(str(source_record.get("artifact_dir", ""))).name
                    mismatches = _reduced_record_mismatches(source_record, reduced, artifact_name)
                    if mismatches:
                        run_output_failures.append(f"{spec['name']}/{key[1]}/{key[2]}/{key[3]} reduced result mismatch: {'; '.join(mismatches)}")
                        mismatch_count += 1
                expected_batch_keys = {key for key in record_keys if key[0] == spec["name"]}
                combined_complete = (
                    combined_value.get("complete") is True
                    and combined_keys == expected_batch_keys
                    and len(combined_rows) == len(expected_batch_keys)
                )
                if not combined_complete:
                    run_output_failures.append("initial: combined results completeness/roster mismatch")
                audit["combined_results"] = {
                    "path": "round1-coding-results.json",
                    "declares_complete": combined_value.get("complete") is True,
                    "record_count": len(combined_rows),
                    "expected_record_count": len(expected_batch_keys),
                    "attempt_projection_mismatch_count": mismatch_count,
                }
        run_output_audits.append(audit)
    combined_round1_audit: dict[str, Any] | None = None
    if batch_names == {"initial", "replication"}:
        combined_path = RUN_ROOT / "round1-combined-results.json"
        if not combined_path.is_file():
            run_output_failures.append("round1-combined-results.json missing")
        else:
            combined_value = json.loads(combined_path.read_text(encoding="utf-8"))
            combined_round1_audit, combined_failures = _audit_combined_results(combined_value, source_records)
            run_output_failures.extend(combined_failures)
            _copy_file(
                combined_path,
                export_dir / "native" / "round1-combined-results.json",
                file_rows,
                role="native-all-batches-combined-results",
                export_root=export_dir,
            )
            run_output_audits.append({"batch": "round1-combined", **combined_round1_audit})
    expected = expectations["expected_agent_attempt_count"]
    expected_keys: set[tuple[str, str, int, str]] = set()
    for batch in expectations["batches"]:
        if not batch.get("selected_for_this_export") or not isinstance(batch.get("expected_attempt_count"), int):
            continue
        for task_id in batch.get("planned_task_ids", []):
            for attempt in range(1, int(batch["attempts_per_task"]) + 1):
                for arm in batch.get("planned_arms", []):
                    expected_keys.add((batch["name"], str(task_id), attempt, str(arm)))
    record_coverage_complete = expected is not None and record_keys == expected_keys and len(expected_keys) == expected
    artifacts_complete = all(
        row["record_present"] and row["request_present"] and row["agent_present"] and row["prompt_present"] and row["patch_present"]
        for row in native_index
    ) and len(native_index) == expected
    usage_complete = usage_record_count == expected and complete_record_count == expected
    selected_batch_complete = (
        record_coverage_complete
        and artifacts_complete
        and usage_complete
        and not attempt_integrity_failures
        and not run_output_failures
    )
    if completion_confirmed and not selected_batch_complete:
        raise ValueError(
            "parent-confirmed native batch failed archive audit: "
            + "; ".join(attempt_integrity_failures[:8])
            + "; " + "; ".join(run_output_failures[:8])
            + f"; coverage={record_coverage_complete}, artifacts={artifacts_complete}, usage={usage_complete}"
        )
    # Keep batch-root outputs alongside individual arm records. They contain raw
    # record summaries used by the experiment's own reducer.
    batch_results: list[dict[str, Any]] = []
    for spec in NATIVE_BATCH_SPECS:
        if spec["name"] not in batch_names:
            continue
        batch_root = RUN_ROOT / spec["directory"]
        task_manifest: dict[str, Any] = {}
        for task_id, meta in NATIVE_TASKS.items():
            run_task_dir = batch_root / meta["run_directory"]
            if not run_task_dir.is_dir():
                continue
            for filename in ("results.jsonl", "run.json", "summary.json"):
                src = run_task_dir / filename
                if src.is_file():
                    _copy_file(
                        src,
                        export_dir / "native" / spec["name"] / "task-results" / task_id / filename,
                        file_rows,
                        role="native-task-run-output",
                        export_root=export_dir,
                    )
            task_manifest[task_id] = {
                "run_directory": meta["run_directory"],
                "results_sha256": _sha256_file(run_task_dir / "results.jsonl") if (run_task_dir / "results.jsonl").is_file() else None,
            }
            # Preserve the upstream license text once per repository/task and
            # keep its original attempt path in the inventory for provenance.
            licenses = sorted((run_task_dir / "attempts" / task_id).glob("attempt-*/[0-9][0-9]-*/workspace/LICENSE"))
            if licenses:
                license_source = licenses[0]
                _copy_file(
                    license_source,
                    export_dir / "native" / spec["name"] / "upstream-licenses" / task_id / "LICENSE",
                    file_rows,
                    role="upstream-project-license",
                    export_root=export_dir,
                )
        batch_result = next((item for item in run_output_audits if item["batch"] == spec["name"]), {})
        batch_results.append({**batch_result, "task_outputs": task_manifest})
        if spec["directory"] == "round1-coding":
            combined = RUN_ROOT / "round1-coding-results.json"
            if combined.is_file():
                _copy_file(
                    combined,
                    export_dir / "native" / spec["name"] / "combined-results.json",
                    file_rows,
                    role="native-batch-combined-results",
                    export_root=export_dir,
                )
    _write_json(export_dir / "native" / "batch-results-index.json", batch_results)
    file_rows.append({
        "path": "native/batch-results-index.json",
        "source": "native task result roots",
        "bytes": (export_dir / "native" / "batch-results-index.json").stat().st_size,
        "sha256": _sha256_file(export_dir / "native" / "batch-results-index.json"),
        "role": "native-batch-result-index",
    })
    return {
        **expectations,
        "observed_arm_directories": len(attempt_dirs),
        "observed_record_files": complete_record_count,
        "observed_normalized_usage_records": usage_record_count,
        "native_artifacts_preserved": preserved_file_count,
        "record_coverage_complete": record_coverage_complete,
        "required_artifact_files_present": artifacts_complete,
        "raw_usage_present_for_all_records": usage_complete,
        "solved_record_count": solved_count,
        "independent_test_pass_count": independent_test_pass_count,
        "attempt_integrity_failures": attempt_integrity_failures,
        "run_output_integrity_failures": run_output_failures,
        "run_output_audits": batch_results + ([{"batch": "round1-combined", **combined_round1_audit}] if combined_round1_audit else []),
        "selected_batch_complete": selected_batch_complete,
        "complete_certified": completion_confirmed and selected_batch_complete,
        "round1_complete_certified": completion_confirmed and batch_names == {"initial", "replication"} and selected_batch_complete,
        "completion_certification": "Parent explicitly confirmed the selected batch complete; exporter also verifies its expected roster, artifacts, raw usage, and independent test status." if completion_confirmed else "Exporter records observable coverage only; no completion signal was supplied.",
        "status": "initial-batch-certified-replication-pending" if completion_confirmed and batch_names == {"initial"} and selected_batch_complete else "all-selected-batches-certified" if completion_confirmed and selected_batch_complete else "complete-record-coverage-awaiting-root" if record_coverage_complete and artifacts_complete else "partial-or-in-progress",
    }


def _copy_summaries(export_dir: Path, file_rows: list[dict[str, Any]]) -> dict[str, Any]:
    outcomes: dict[str, Any] = {}
    for name, source in SUMMARY_INPUTS.items():
        data, provenance = _summary_bytes(name, source)
        target = export_dir / "summaries" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        file_rows.append({
            "path": target.relative_to(export_dir).as_posix(),
            "source": str(source),
            "bytes": len(data),
            "sha256": _sha256_bytes(data),
            "source_sha256": provenance["input_sha256"],
            "role": "normalized-derived-summary",
        })
        root_copy = EVIDENCE_ROOT / name
        if root_copy.exists():
            if root_copy.read_bytes() != data:
                raise ValueError(f"refusing to overwrite existing summary {root_copy}")
        else:
            root_copy.write_bytes(data)
        outcomes[name] = provenance
    return outcomes


def _copy_exporter(export_dir: Path, file_rows: list[dict[str, Any]]) -> None:
    target = export_dir / "provenance" / EXPORTER_PATH.name
    _copy_file(EXPORTER_PATH, target, file_rows, role="export-method-source", export_root=export_dir)


def capture_training_fixtures() -> dict[str, Any]:
    """Preserve the exact temporary fit input, bound by the hash from root."""
    if not TRAINING_FIXTURE_SOURCE.is_file():
        raise FileNotFoundError(TRAINING_FIXTURE_SOURCE)
    raw = TRAINING_FIXTURE_SOURCE.read_bytes()
    actual = _sha256_bytes(raw)
    if actual != TRAINING_FIXTURE_SHA256:
        raise ValueError(f"calibrated training fixture hash mismatch: {actual}")
    target = EVIDENCE_ROOT / "training-fixtures.json.gz"
    if target.exists():
        try:
            restored = gzip.decompress(target.read_bytes())
        except OSError as exc:
            raise ValueError("existing training-fixtures.json.gz is invalid") from exc
        if _sha256_bytes(restored) != TRAINING_FIXTURE_SHA256:
            raise ValueError("existing compressed training fixture is not the frozen input")
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(gzip.compress(raw, compresslevel=9, mtime=0))
    return {
        "archive": target.name,
        "source_path_at_capture": TRAINING_FIXTURE_SOURCE.as_posix(),
        "uncompressed_bytes": len(raw),
        "uncompressed_sha256": actual,
        "compressed_bytes": target.stat().st_size,
        "compressed_sha256": _sha256_file(target),
        "restore_command": "gzip -dc training-fixtures.json.gz > fixtures.json",
    }


def _write_inventory(
    export_dir: Path,
    file_rows: list[dict[str, Any]],
    report_audits: list[dict[str, Any]],
    native_audit: dict[str, Any] | None,
    summary_provenance: dict[str, Any],
    training_snapshot: dict[str, Any],
) -> None:
    inventory = {
        "schema": "contextfish.evaluator-round1-evidence-export.v1",
        "created_at_utc": _utc_now(),
        "runtime": {"python": sys.version, "platform": platform.platform()},
        "export_directory": export_dir.name,
        "source_archive": "../frozen-implementation.tar.gz",
        "reports": report_audits,
        "native_batch": native_audit or {
            **_native_expectations(set()),
            "status": "pending-root-completion-signal",
            "complete_certified": False,
            "round1_complete_certified": False,
            "exported": False,
            "note": "Initial 24-attempt batch was subsequently certified in export-002; this earlier export remains immutable and does not archive mutable native attempts.",
        },
        "summary_inputs": summary_provenance,
        "calibrated_training_input": training_snapshot,
        "files": sorted(file_rows, key=lambda row: row["path"]),
        "omissions": [
            "Upstream grader/workspace checkout contents are omitted; when native artifacts are exported, per-file SHA-256 inventories are included instead.",
            "Sealed fixture specification contents are not copied or read; the freeze marker and run plans preserve their recorded hashes.",
            "No model-generated run is inferred from an incomplete native artifact tree.",
            "This export archives only the explicitly selected, parent-confirmed native batches; unselected batches are not scanned.",
        ],
        "manifest_hash_scope": "The file inventory covers evidence files written before this manifest; SHA256SUMS is generated afterward and excludes itself.",
    }
    _write_json(export_dir / "manifest.json", inventory)
    checksums = []
    for path in sorted(p for p in export_dir.rglob("*") if p.is_file() and p.name != "SHA256SUMS"):
        checksums.append(f"{_sha256_file(path)}  {path.relative_to(export_dir).as_posix()}")
    (export_dir / "SHA256SUMS").write_text("\n".join(checksums) + "\n", encoding="utf-8")


def _deterministic_bundle(source_dir: Path, bundle_path: Path) -> None:
    paths = [p for p in source_dir.rglob("*") if p.is_file()]
    raw_tar = io.BytesIO()
    with tarfile.open(fileobj=raw_tar, mode="w", format=tarfile.PAX_FORMAT) as archive:
        for path in sorted(paths, key=lambda p: p.relative_to(source_dir).as_posix()):
            data = path.read_bytes()
            arcname = (Path(source_dir.name) / path.relative_to(source_dir)).as_posix()
            info = tarfile.TarInfo(arcname)
            info.size = len(data)
            info.mtime = 0
            info.mode = stat.S_IMODE(path.stat().st_mode)
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            archive.addfile(info, io.BytesIO(data))
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    with bundle_path.open("wb") as raw_out:
        with gzip.GzipFile(fileobj=raw_out, mode="wb", filename="", mtime=0, compresslevel=9) as zipped:
            zipped.write(raw_tar.getvalue())


def create_export(*, native_batches: set[str] | None = None) -> Path:
    freeze = json.loads((RUN_ROOT / "round1-freeze.json").read_text(encoding="utf-8"))
    source_snapshot = capture_frozen_source(freeze)
    training_snapshot = capture_training_fixtures()
    audits = [audit_report(name, path, freeze) for name, path in REPORTS.items()]
    if any(not audit["passed"] for audit in audits):
        details = "; ".join(f"{a['run']}: {', '.join(a['failures'])}" for a in audits if not a["passed"])
        raise ValueError("evaluator evidence audit failed: " + details)

    EVIDENCE_ROOT.mkdir(parents=True, exist_ok=True)
    existing = sorted(p for p in EVIDENCE_ROOT.glob("export-[0-9][0-9][0-9]") if p.is_dir())
    number = max((int(p.name.split("-")[1]) for p in existing), default=0) + 1
    export_dir = EVIDENCE_ROOT / f"export-{number:03d}"
    export_dir.mkdir(parents=True, exist_ok=False)
    file_rows: list[dict[str, Any]] = []
    _copy_run_inputs(export_dir, file_rows)
    summary_provenance = _copy_summaries(export_dir, file_rows)
    _copy_exporter(export_dir, file_rows)
    _copy_file(
        EVIDENCE_ROOT / "training-fixtures.json.gz",
        export_dir / "training-fixtures.json.gz",
        file_rows,
        role="exact-calibrated-training-input-gzip",
        export_root=export_dir,
    )
    file_rows[-1]["uncompressed_sha256"] = training_snapshot["uncompressed_sha256"]
    native_audit = (
        _copy_native(
            export_dir,
            file_rows,
            batch_names=native_batches,
            completion_confirmed=True,
        )
        if native_batches
        else None
    )
    _write_inventory(export_dir, file_rows, audits, native_audit, summary_provenance, training_snapshot)

    bundle = EVIDENCE_ROOT / f"{export_dir.name}.tar.gz"
    if bundle.exists():
        raise FileExistsError(bundle)
    _deterministic_bundle(export_dir, bundle)
    bundle_manifest = {
        "schema": "contextfish.evaluator-round1-bundle.v1",
        "export_directory": export_dir.name,
        "bundle": bundle.name,
        "bundle_bytes": bundle.stat().st_size,
        "bundle_sha256": _sha256_file(bundle),
        "frozen_source": source_snapshot,
        "calibrated_training_input": training_snapshot,
        "native_batch_status": native_audit["status"] if native_audit else "no-native-attempts-exported",
    }
    _write_json(EVIDENCE_ROOT / f"{export_dir.name}.bundle.json", bundle_manifest)
    return export_dir


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--native-initial-complete-confirmed",
        action="store_true",
        help="archive only the initial 24-attempt coding batch after parent confirmation; never scans live replication",
    )
    parser.add_argument(
        "--native-all-complete-confirmed",
        action="store_true",
        help="archive both native batches after parent confirms all 48 attempts complete",
    )
    args = parser.parse_args()
    if args.native_initial_complete_confirmed and args.native_all_complete_confirmed:
        parser.error("choose one native completion flag")
    native_batches = None
    if args.native_initial_complete_confirmed:
        native_batches = {"initial"}
    elif args.native_all_complete_confirmed:
        native_batches = {"initial", "replication"}
    result = create_export(native_batches=native_batches)
    manifest = json.loads((result / "manifest.json").read_text(encoding="utf-8"))
    print(json.dumps({"export": result.as_posix(), "passed_reports": sum(r["passed"] for r in manifest["reports"]),
                      "native_status": manifest["native_batch"].get("status")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
