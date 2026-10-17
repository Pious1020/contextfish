"""Compare selectors by independent source-evidence coverage on frozen inputs.

This evaluation measures retrieval/selection quality.  The transparent selector
objective is reported for diagnostics only; it is not a measure of downstream
coding success or token savings.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from contextfish import __version__  # noqa: E402
from contextfish.benchmark import _pipeline_versions  # noqa: E402
from contextfish.core import core_binary  # noqa: E402
from contextfish.packing import pack  # noqa: E402
from contextfish.rendering import render, verify_sources  # noqa: E402
from contextfish.tokenizer import TokenCounter  # noqa: E402


TASKS_SCHEMA = "contextfish.selection-quality.tasks.v1"
REPORT_SCHEMA = "contextfish.selection-quality.report.v1"
DEFAULT_TASKS = ROOT / "docs/evidence/selection-quality/tasks.json"
SELECTORS = ("rank", "greedy", "beam")
_SYMBOL_BOUNDARY = r"[A-Za-z_0-9]"


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_json(value: Any) -> str:
    return _sha256_bytes(_canonical_json(value))


def candidate_problem_fingerprint(problem: Mapping[str, Any]) -> str:
    """Hash pack's frozen candidate/scorer inputs, independent of selector limits."""

    if not isinstance(problem, Mapping):
        raise ValueError("selection_problem must be an object")
    candidate_problem = {key: value for key, value in problem.items() if key not in {"selector", "limits"}}
    required = {"schema", "budget", "candidates", "relationships"}
    if not required <= set(candidate_problem):
        raise ValueError("selection_problem is missing schema, budget, candidates, or relationships")
    return _sha256_json(candidate_problem)


def _requirement_match(selected: Sequence[Mapping[str, Any]], requirement: Mapping[str, Any]) -> tuple[bool, list[str]]:
    """Match one independent evidence item against path-local selected snippet text.

    A path alone never counts as evidence.  At least one symbol, literal, or
    line-span predicate must be present, and all declared predicates must hold.
    """

    path = requirement.get("path")
    if not isinstance(path, str) or not path:
        raise ValueError("each evidence requirement needs a repository-relative path")
    symbols = requirement.get("symbols", [])
    literals = requirement.get("literals", [])
    span = requirement.get("span")
    if not isinstance(symbols, list) or not all(isinstance(item, str) and item for item in symbols):
        raise ValueError(f"evidence requirement {requirement.get('id')} symbols must be non-empty strings")
    if not isinstance(literals, list) or not all(isinstance(item, str) and item for item in literals):
        raise ValueError(f"evidence requirement {requirement.get('id')} literals must be non-empty strings")
    if not symbols and not literals and span is None:
        raise ValueError(f"evidence requirement {requirement.get('id')} cannot use a path-only match")

    path_snippets = [
        item for item in selected
        if isinstance(item, Mapping) and item.get("path") == path and isinstance(item.get("text"), str)
    ]
    text = "\n".join(str(item["text"]) for item in path_snippets)
    missing: list[str] = []
    for symbol in symbols:
        pattern = rf"(?<!{_SYMBOL_BOUNDARY}){re.escape(symbol)}(?!{_SYMBOL_BOUNDARY})"
        if re.search(pattern, text) is None:
            missing.append(f"symbol:{symbol}")
    for literal in literals:
        if literal not in text:
            missing.append(f"literal:{literal}")

    if span is not None:
        if not isinstance(span, Mapping):
            raise ValueError(f"evidence requirement {requirement.get('id')} span must be an object")
        start = span.get("start_line")
        end = span.get("end_line")
        mode = span.get("mode", "overlap")
        if (isinstance(start, bool) or not isinstance(start, int) or start < 1
                or isinstance(end, bool) or not isinstance(end, int) or end < start):
            raise ValueError(f"evidence requirement {requirement.get('id')} span needs positive ordered line bounds")
        if mode not in {"overlap", "contains"}:
            raise ValueError(f"evidence requirement {requirement.get('id')} span mode must be overlap or contains")
        span_hit = False
        for item in path_snippets:
            lo, hi = item.get("start_line"), item.get("end_line")
            if isinstance(lo, int) and isinstance(hi, int):
                if (lo <= start and hi >= end) if mode == "contains" else (lo <= end and hi >= start):
                    span_hit = True
                    break
        if not span_hit:
            missing.append(f"span:{start}-{end}:{mode}")

    return not missing, [str(item.get("id", "")) for item in path_snippets] if not missing else missing


def evidence_metrics(selected: Sequence[Mapping[str, Any]], requirements: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Return weighted and unweighted recall over predeclared source evidence."""

    if not requirements:
        raise ValueError("evidence requirements must not be empty")
    checked: list[dict[str, Any]] = []
    seen: set[str] = set()
    total_weight = 0.0
    hit_weight = 0.0
    for index, requirement in enumerate(requirements):
        ident = requirement.get("id")
        if not isinstance(ident, str) or not ident or ident in seen:
            raise ValueError("evidence requirement IDs must be non-empty and unique")
        seen.add(ident)
        weight = requirement.get("weight", 1)
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or weight <= 0:
            raise ValueError(f"evidence requirement {ident} weight must be positive")
        matched, detail = _requirement_match(selected, requirement)
        total_weight += float(weight)
        hit_weight += float(weight) if matched else 0.0
        checked.append({"id": ident, "weight": weight, "matched": matched,
                        "path": requirement.get("path"),
                        "matched_snippet_ids": detail if matched else [],
                        "missing_predicates": [] if matched else detail})
    matched_count = sum(item["matched"] for item in checked)
    return {
        "matched_requirements": matched_count,
        "requirement_count": len(checked),
        "unweighted_recall": matched_count / len(checked),
        "weighted_recall": hit_weight / total_weight,
        "matched_ids": [item["id"] for item in checked if item["matched"]],
        "missed_ids": [item["id"] for item in checked if not item["matched"]],
        "requirements": checked,
    }


def _run_git(repo: Path, args: Sequence[str], *, env: Mapping[str, str] | None = None) -> str:
    completed = subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True,
        encoding="utf-8", errors="replace", check=False, env=None if env is None else dict(env),
    )
    if completed.returncode:
        raise ValueError(completed.stderr.strip() or f"git {' '.join(args)} failed in {repo}")
    return completed.stdout.strip()


def _validate_relative_path(raw: str) -> PurePosixPath:
    path = PurePosixPath(raw)
    if not raw or path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError(f"fixture path must be a safe repository-relative path: {raw!r}")
    return path


def _materialize_fixture(repo: Path, files: Mapping[str, str]) -> tuple[str, str]:
    repo.mkdir(parents=True, exist_ok=False)
    for rel, content in sorted(files.items()):
        if not isinstance(rel, str) or not isinstance(content, str):
            raise ValueError("fixture files must map relative paths to UTF-8 text")
        path = repo.joinpath(*_validate_relative_path(rel).parts)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8", newline="")
    fixture_sha = _sha256_json(dict(sorted(files.items())))
    subprocess.run(["git", "-C", str(repo), "init", "--quiet"], check=True, capture_output=True, text=True)
    _run_git(repo, ["add", "--all", "--force"])
    env = os.environ.copy()
    env.update({
        "GIT_AUTHOR_NAME": "Contextfish Selection Quality",
        "GIT_AUTHOR_EMAIL": "selection-quality@example.invalid",
        "GIT_COMMITTER_NAME": "Contextfish Selection Quality",
        "GIT_COMMITTER_EMAIL": "selection-quality@example.invalid",
        "GIT_AUTHOR_DATE": "2001-01-01T00:00:00+00:00",
        "GIT_COMMITTER_DATE": "2001-01-01T00:00:00+00:00",
    })
    commit = subprocess.run(
        ["git", "-C", str(repo), "-c", "core.hooksPath=/dev/null", "-c", "commit.gpgSign=false",
         "commit", "--quiet", "--no-gpg-sign", "-m", "Frozen selection-quality fixture"],
        env=env, check=False, capture_output=True, text=True,
    )
    if commit.returncode:
        raise ValueError(commit.stderr.strip() or "could not commit generated fixture")
    return _run_git(repo, ["rev-parse", "HEAD"]), fixture_sha


def _freeze_source(repo: Path, expected_commit: str | None = None) -> tuple[str, str]:
    if not repo.is_dir():
        raise ValueError(f"repository does not exist: {repo}")
    commit = _run_git(repo, ["rev-parse", "HEAD"]).lower()
    if expected_commit and commit != expected_commit.lower():
        raise ValueError(f"source commit mismatch for {repo}: expected {expected_commit}, got {commit}")
    dirty = _run_git(repo, ["status", "--porcelain", "--untracked-files=no"])
    if dirty:
        raise ValueError(f"tracked source is modified in frozen repository {repo}: {dirty.splitlines()[0]}")
    tree = _run_git(repo, ["rev-parse", "HEAD^{tree}"]).lower()
    return commit, tree


def _task_spec_hash(task: Mapping[str, Any]) -> str:
    keys = ("id", "corpus", "scenario", "split", "base_commit", "task", "diagnostics", "budget", "pins", "files", "evidence", "expected_error")
    return _sha256_json({key: task[key] for key in keys if key in task})


def _run_one_pack(repo: Path, task: Mapping[str, Any], selector: str) -> dict[str, Any]:
    packed = pack(
        repo=str(repo), task=str(task["task"]), budget=task["budget"], selector=selector,
        diagnostics=str(task.get("diagnostics", "")), pins=list(task.get("pins", [])),
    )
    if packed.get("schema") != "contextfish.pack.v1":
        raise ValueError(f"{task['id']}/{selector} returned an unexpected pack schema")
    if packed.get("budget") != task["budget"]:
        raise ValueError(f"{task['id']}/{selector} returned a different token budget")
    selected = packed.get("selected")
    if not isinstance(selected, list):
        raise ValueError(f"{task['id']}/{selector} returned no selected snippet list")
    rendered = render(selected)
    counter = TokenCounter(packed.get("tokenizer"))
    exact_tokens = counter.count(rendered)
    if packed.get("text") != rendered or packed.get("tokens") != exact_tokens:
        raise ValueError(f"{task['id']}/{selector} pack token count does not match its exact rendered text")
    if exact_tokens > task["budget"]:
        raise ValueError(f"{task['id']}/{selector} rendered {exact_tokens} tokens over budget {task['budget']}")
    problem = packed.get("selection_problem")
    fingerprint = candidate_problem_fingerprint(problem)
    declared_fingerprint = packed.get("candidate_problem_sha256")
    if declared_fingerprint is not None and declared_fingerprint != fingerprint:
        raise ValueError(f"{task['id']}/{selector} candidate_problem_sha256 does not match its selection_problem")
    stats = packed.get("stats", {})
    selection_runtime = stats.get("selection_seconds")
    if isinstance(selection_runtime, bool) or not isinstance(selection_runtime, (int, float)) or selection_runtime < 0:
        raise ValueError(f"{task['id']}/{selector} has no valid selection runtime")
    total_cost = sum(int(item.get("cost", 0)) for item in selected)
    return {
        "status": "ok",
        "selector": selector,
        "candidate_problem_sha256": fingerprint,
        "declared_candidate_problem_sha256": declared_fingerprint,
        "selection_problem_sha256": packed.get("selection_problem_sha256"),
        "candidate_count": stats.get("candidate_count"),
        "selected_count": len(selected),
        "selected": [
            {key: item.get(key) for key in ("id", "path", "kind", "start_line", "end_line", "cost", "value", "mandatory")}
            for item in selected
        ],
        "exact_rendered_tokens": exact_tokens,
        "token_budget": task["budget"],
        "selected_candidate_cost_sum": total_cost,
        "selector_objective_score": packed.get("score"),
        "selection_runtime_seconds": float(selection_runtime),
        "selection_runtime_source": "pack.stats.selection_seconds",
        "pack_runtime_seconds": stats.get("total_seconds"),
        "index_runtime_seconds": stats.get("index_seconds"),
        "non_selection_pack_overhead_seconds": (
            float(stats["total_seconds"]) - float(selection_runtime)
            if isinstance(stats.get("total_seconds"), (int, float)) else None
        ),
        "pack_stats": stats,
        "search_stats": stats.get("search", {}),
        "evidence": evidence_metrics(selected, task["evidence"]),
    }


def _aggregate(records: Sequence[tuple[str, Mapping[str, Any]]]) -> dict[str, Any]:
    task_recalls: list[float] = []
    matched = total = 0
    weighted_hit = weighted_total = 0.0
    task_count = 0
    for _, result in records:
        evidence = result.get("evidence")
        if not isinstance(evidence, Mapping):
            continue
        task_count += 1
        task_recalls.append(float(evidence["unweighted_recall"]))
        matched += int(evidence["matched_requirements"])
        total += int(evidence["requirement_count"])
        for item in evidence["requirements"]:
            weight = float(item["weight"])
            weighted_total += weight
            weighted_hit += weight if item["matched"] else 0.0
    return {
        "task_count": task_count,
        "requirement_count": total,
        "unweighted_micro_recall": (matched / total) if total else None,
        "unweighted_macro_task_recall": (sum(task_recalls) / len(task_recalls)) if task_recalls else None,
        "weighted_recall": (weighted_hit / weighted_total) if weighted_total else None,
    }


def _aggregate_groups(task_rows: Sequence[Mapping[str, Any]], selectors: Sequence[str], group_key: str) -> dict[str, Any]:
    groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in task_rows:
        groups[str(row[group_key])].append(row)
    output: dict[str, Any] = {}
    for group, rows in sorted(groups.items()):
        output[group] = {
            selector: _aggregate([
                (str(row["id"]), row["selectors"].get(selector, {}))
                for row in rows
            ])
            for selector in selectors
        }
    return output


def _load_baseline(task: Mapping[str, Any], baseline_dir: Path, repo: Path) -> dict[str, Any]:
    if task["id"] != "stockfish-search-evaluation-nnue":
        return {"status": "not_applicable"}
    rows: dict[str, Any] = {}
    for selector in ("greedy", "beam"):
        path = baseline_dir / f"{selector}.json"
        if not path.is_file():
            return {"status": "unavailable", "path": str(baseline_dir)}
        packed = json.loads(path.read_text(encoding="utf-8"))
        if packed.get("schema") != "contextfish.pack.v1" or packed.get("budget") != task["budget"]:
            raise ValueError(f"historical baseline does not match the preregistered budget: {path}")
        selected = packed.get("selected", [])
        verify_sources(repo, selected)
        baseline_rendered = render(selected)
        baseline_tokens = TokenCounter(packed.get("tokenizer")).count(baseline_rendered)
        if packed.get("text") != baseline_rendered or packed.get("tokens") != baseline_tokens:
            raise ValueError(f"historical baseline rendered text/token count mismatch: {path}")
        problem_hash = candidate_problem_fingerprint(packed.get("selection_problem", {}))
        rows[selector] = {
            "status": "recorded_historical_pack",
            "selector": selector,
            "candidate_problem_sha256": problem_hash,
            "exact_rendered_tokens": baseline_tokens,
            "token_budget": task["budget"],
            "selected_count": len(packed.get("selected", [])),
            "selector_objective_score": packed.get("score"),
            "selection_runtime_seconds": packed.get("stats", {}).get("selection_seconds"),
            "selection_runtime_source": "historical pack.stats.selection_seconds",
            "pack_runtime_seconds": packed.get("stats", {}).get("total_seconds"),
            "index_runtime_seconds": packed.get("stats", {}).get("index_seconds"),
            "non_selection_pack_overhead_seconds": (
                float(packed["stats"]["total_seconds"]) - float(packed["stats"]["selection_seconds"])
                if isinstance(packed.get("stats", {}).get("total_seconds"), (int, float))
                and isinstance(packed.get("stats", {}).get("selection_seconds"), (int, float))
                else None
            ),
            "pack_stats": packed.get("stats", {}),
            "evidence": evidence_metrics(selected, task["evidence"]),
        }
    hashes = {item["candidate_problem_sha256"] for item in rows.values()}
    return {
        "status": "recorded_historical_baseline",
        "comparability": "Evaluated separately from current selectors; source and task are fixed, but a different index/scorer build may change the candidate problem.",
        "candidate_problem_equality": len(hashes) == 1,
        "selectors": rows,
    }


def _load_spec(path: Path) -> dict[str, Any]:
    try:
        spec = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read task specification JSON at {path}: {exc}") from exc
    if not isinstance(spec, dict) or spec.get("schema") != TASKS_SCHEMA:
        raise ValueError(f"task specification schema must be {TASKS_SCHEMA!r}")
    selectors = spec.get("selectors")
    if selectors != list(SELECTORS):
        raise ValueError(f"selectors must be listed in this order: {', '.join(SELECTORS)}")
    tasks = spec.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        raise ValueError("task specification must contain tasks")
    seen: set[str] = set()
    for task in tasks:
        if not isinstance(task, dict):
            raise ValueError("each task specification must be an object")
        ident = task.get("id")
        if not isinstance(ident, str) or not ident or ident in seen:
            raise ValueError("task IDs must be non-empty and unique")
        seen.add(ident)
        if not isinstance(task.get("task"), str) or not task["task"].strip():
            raise ValueError(f"task {ident} needs task text")
        budget = task.get("budget")
        if isinstance(budget, bool) or not isinstance(budget, int) or budget < 1:
            raise ValueError(f"task {ident} budget must be a positive integer")
        if not isinstance(task.get("evidence"), list) or not task["evidence"]:
            raise ValueError(f"task {ident} needs independent evidence requirements")
        # Validate the requirements before any rankings or selections are observed.
        evidence_metrics([], task["evidence"])
        if ("files" in task) == ("repo_path" in task):
            raise ValueError(f"task {ident} must define exactly one of files or repo_path")
        if "files" in task and (not isinstance(task["files"], dict) or not task["files"]):
            raise ValueError(f"task {ident} files must be a non-empty path-to-text object")
        expected_error = task.get("expected_error")
        if expected_error is not None and (not isinstance(expected_error, str) or not expected_error):
            raise ValueError(f"task {ident} expected_error must be a non-empty string")
    return spec


def run_evaluation(tasks_path: str | Path = DEFAULT_TASKS, *, stockfish_repo: str | Path | None = None) -> dict[str, Any]:
    tasks_file = Path(tasks_path).expanduser().resolve()
    spec = _load_spec(tasks_file)
    task_rows: list[dict[str, Any]] = []
    baseline_dir_value = spec.get("stockfish_baseline_dir")
    baseline_dir = (tasks_file.parent / baseline_dir_value).resolve() if isinstance(baseline_dir_value, str) else None
    repo_override = stockfish_repo or os.environ.get("CONTEXTFISH_STOCKFISH_REPO")

    # Compile/check the portable selector before recording any arm runtimes.
    # This keeps one-time Cargo build cost out of whichever selector happens
    # to run first. Process startup and the actual selector call remain timed.
    core_binary()
    pipeline_versions = _pipeline_versions()

    with tempfile.TemporaryDirectory(prefix="contextfish-selection-quality-") as temp_dir:
        workspace = Path(temp_dir)
        for ordinal, task in enumerate(spec["tasks"]):
            fixture_sha: str | None = None
            if "files" in task:
                repo = workspace / f"{ordinal:02d}-{re.sub(r'[^A-Za-z0-9_.-]+', '-', task['id'])}"
                source_commit, fixture_sha = _materialize_fixture(repo, task["files"])
                source_tree = _run_git(repo, ["rev-parse", "HEAD^{tree}"]).lower()
            else:
                supplied_repo = repo_override if task["id"] == "stockfish-search-evaluation-nnue" and repo_override else task["repo_path"]
                repo = Path(supplied_repo).expanduser().resolve()
                source_commit, source_tree = _freeze_source(repo, task.get("base_commit"))

            row: dict[str, Any] = {
                "id": task["id"],
                "corpus": task.get("corpus", "unspecified"),
                "scenario": task.get("scenario", "unspecified"),
                "split": task.get("split", "unspecified"),
                "source_commit": source_commit,
                "source_tree": source_tree,
                "source_fixture_sha256": fixture_sha,
                "source_spec_sha256": _task_spec_hash(task),
                "task": task["task"],
                "diagnostics": task.get("diagnostics", ""),
                "budget": task["budget"],
                "evidence_requirements": task["evidence"],
                "selectors": {},
            }

            if task.get("expected_error"):
                observed: dict[str, str] = {}
                for selector in spec["selectors"]:
                    try:
                        _run_one_pack(repo, task, selector)
                    except ValueError as exc:
                        observed[selector] = str(exc)
                    else:
                        observed[selector] = "<no error>"
                expected = re.compile(str(task["expected_error"]), re.IGNORECASE)
                passed = all(expected.search(message) is not None for message in observed.values())
                row.update({
                    "status": "expected_error_observed" if passed else "expected_error_mismatch",
                    "expected_error": task["expected_error"],
                    "selector_errors": observed,
                })
                if not passed:
                    raise ValueError(f"negative case {task['id']} did not fail as preregistered: {observed}")
                task_rows.append(row)
                continue

            for selector in spec["selectors"]:
                row["selectors"][selector] = _run_one_pack(repo, task, selector)
            fingerprints = {result["candidate_problem_sha256"] for result in row["selectors"].values()}
            row["candidate_problem_equality"] = len(fingerprints) == 1
            row["candidate_problem_sha256"] = next(iter(fingerprints)) if len(fingerprints) == 1 else None
            if not row["candidate_problem_equality"]:
                details = {name: result["candidate_problem_sha256"] for name, result in row["selectors"].items()}
                raise ValueError(f"selector candidate problem differs within {task['id']}: {details}")

            if baseline_dir is not None:
                row["historical_baseline"] = _load_baseline(task, baseline_dir, repo)
                if row["historical_baseline"].get("status") == "recorded_historical_baseline":
                    historical_hashes = {
                        result["candidate_problem_sha256"]
                        for result in row["historical_baseline"]["selectors"].values()
                    }
                    row["historical_baseline"]["same_candidate_problem_as_current"] = (
                        len(historical_hashes) == 1 and next(iter(historical_hashes)) == row["candidate_problem_sha256"]
                    )
            row["status"] = "evaluated"
            task_rows.append(row)

    grouped = {
        "by_corpus": _aggregate_groups(task_rows, spec["selectors"], "corpus"),
        "by_scenario": _aggregate_groups(task_rows, spec["selectors"], "scenario"),
        "by_split": _aggregate_groups(task_rows, spec["selectors"], "split"),
    }
    overall = {
        selector: _aggregate([
            (str(row["id"]), row["selectors"].get(selector, {}))
            for row in task_rows
        ])
        for selector in spec["selectors"]
    }
    return {
        "schema": REPORT_SCHEMA,
        "evaluation": "source_evidence_selection_quality",
        "scope_note": "Evidence recall and selector objective describe selected source context. This report does not measure coding-task success, downstream correctness, or token savings.",
        "selector_objective_note": "The selector score is the configured proxy objective; it is reported separately from independently specified source-evidence recall.",
        "contextfish_version": __version__,
        "implementation_provenance": pipeline_versions,
        "tasks_spec_path": str(tasks_file),
        "tasks_spec_sha256": _sha256_bytes(tasks_file.read_bytes()),
        "selectors": list(spec["selectors"]),
        "controlled_comparison": "For each task, all three selectors receive the same frozen candidate problem and token budget; rendered token counts are independently recounted from exact output text.",
        "selection_runtime_method": "The Rust selector binary is built or checked before all arms; pack.stats.selection_seconds measures the select subprocess wall time and excludes repository indexing and the one-time build.",
        "task_count": len(task_rows),
        "evaluated_task_count": sum(row["status"] == "evaluated" for row in task_rows),
        "expected_error_case_count": sum(row["status"] == "expected_error_observed" for row in task_rows),
        "overall": overall,
        "corpus_disjoint_scenario_diagnostics": grouped,
        "tasks": task_rows,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, default=DEFAULT_TASKS, help="preregistered JSON task/evidence specification")
    parser.add_argument("--stockfish-repo", type=Path, help="override the frozen Stockfish source checkout path")
    parser.add_argument("--output", type=Path, help="write JSON report here; stdout is used when omitted")
    args = parser.parse_args(argv)
    try:
        report = run_evaluation(args.tasks, stockfish_repo=args.stockfish_repo)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        print(f"selection-quality evaluation failed: {exc}", file=sys.stderr)
        return 2
    rendered = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    else:
        sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
