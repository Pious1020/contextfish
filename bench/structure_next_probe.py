#!/usr/bin/env python3
"""Fixed-pool probe for exact-name implementation-body readiness.

This is a source-only diagnostic. It reads the public issue task manifests and
the explicitly development-only fixture suite, archives public repositories at
their manifest commits into temporary directories, and never reads pack
outcomes, sealed confirmation data, or generated native attempts. The
counterfactuals alter only candidate values on deep copies of the default
retrieval pool; they never force a candidate into a pool or pin it.

Run with:
    uv run --extra dev --extra chess python bench/structure_next_probe.py
"""

from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import io
import json
import re
import subprocess
import tarfile
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from contextfish.core import select
from contextfish.evaluator_structure import (
    _compact,
    _is_complete_body,
    _is_signature,
    _source_channels,
    evaluate,
)
from contextfish.indexer import build_index
from contextfish.rendering import HEADER, render_snippet
from contextfish.retrieval import retrieve
from contextfish.tokenizer import TokenCounter


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FROZEN_BASE = Path("/tmp/contextfish-bm25-frozen-base")
IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")
COMMON_SYMBOLS = {
    "args", "kwargs", "self", "cls", "main", "run", "get", "set", "load", "save",
    "update", "create", "delete", "test", "setup", "teardown", "name", "value", "data",
    "result", "item", "items", "path", "file", "read", "write", "request", "method",
}

PUBLIC_TASKS = (
    {
        "id": "more-itertools-1304",
        "manifest": ROOT / "bench/manifests/more-itertools-1304.json",
        "git_source": DEFAULT_FROZEN_BASE / "more-itertools.git",
        "git_dir": True,
        "repo_url": "https://github.com/more-itertools/more-itertools.git",
        "body_path": "more_itertools/more.py",
        "body_symbol": "ichunked",
        "source_markers": [
            "rest = islice(iterator, n - 1)",
            "yield chain([first], rest, cache)",
        ],
        "budget": 2000,
    },
    {
        "id": "psf__requests-1963",
        "manifest": ROOT / "bench/manifests/requests-1963.native.json",
        "git_source": DEFAULT_FROZEN_BASE / "requests.git",
        "git_dir": True,
        "repo_url": "https://github.com/psf/requests.git",
        "body_path": "requests/sessions.py",
        "body_symbol": "resolve_redirects",
        "source_markers": [
            "if (resp.status_code == codes.see_other",
            "prepared_request.method = method",
            "yield resp",
        ],
        "budget": 2000,
    },
    {
        "id": "psf__requests-2317",
        "manifest": ROOT / "bench/manifests/requests-2317.native.json",
        "git_source": DEFAULT_FROZEN_BASE / "requests.git",
        "git_dir": True,
        "repo_url": "https://github.com/psf/requests.git",
        "body_path": "requests/sessions.py",
        "body_symbol": "request",
        "source_markers": [
            "method = builtin_str(method)",
            "method = method.upper()",
            "self.send(prep, **send_kwargs)",
        ],
        "budget": 2000,
    },
)


def _run(args: list[str], *, input_bytes: bytes | None = None) -> bytes:
    result = subprocess.run(args, input=input_bytes, capture_output=True)
    if result.returncode:
        detail = result.stderr.decode("utf-8", "replace")[-2000:]
        raise RuntimeError(f"command failed ({result.returncode}): {' '.join(args)}\n{detail}")
    return result.stdout


def _archive_public_tree(git_source: Path, is_git_dir: bool, commit: str, target: Path) -> None:
    """Materialize only a manifest-pinned Git tree into an isolated temp repo."""
    if is_git_dir:
        prefix = ["git", f"--git-dir={git_source}"]
    else:
        prefix = ["git", "-C", str(git_source)]
    _run([*prefix, "cat-file", "-e", f"{commit}^{{commit}}"])
    archive = _run([*prefix, "archive", "--format=tar", commit])
    target.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as tar:
        # Git archive is produced from a pinned public commit. Validate paths
        # before extraction and use tarfile's data filter where available.
        for member in tar.getmembers():
            member_path = Path(member.name)
            if member_path.is_absolute() or ".." in member_path.parts:
                raise ValueError(f"unsafe archive path: {member.name}")
        if "filter" in tarfile.TarFile.extractall.__code__.co_varnames:
            tar.extractall(target, filter="data")
        else:  # Python 3.11 compatibility; keep extraction constrained.
            for member in tar.getmembers():
                if member.issym() or member.islnk():
                    continue
                if member.isdir() or member.isfile():
                    tar.extract(member, target)
    _run(["git", "-C", str(target), "init", "--quiet"])
    _run(["git", "-C", str(target), "add", "--all"])
    _run([
        "git", "-C", str(target), "-c", "user.name=Contextfish Probe",
        "-c", "user.email=probe@example.invalid", "commit", "--quiet", "-m", "pinned source tree",
    ])


def _materialize_development_case(case: dict[str, Any], target: Path) -> None:
    files = case.get("files")
    if not isinstance(files, dict):
        raise ValueError(f"development case {case.get('id')} has no files map")
    for rel, content in files.items():
        if not isinstance(rel, str) or not isinstance(content, str):
            continue
        path = Path(rel)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"unsafe development fixture path: {rel}")
        destination = target / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(content, encoding="utf-8")
    _run(["git", "-C", str(target), "init", "--quiet"])
    _run(["git", "-C", str(target), "add", "--all"])
    _run([
        "git", "-C", str(target), "-c", "user.name=Contextfish Probe",
        "-c", "user.email=probe@example.invalid", "commit", "--quiet", "-m", "development fixture",
    ])


def _candidate_symbols(candidate: dict[str, Any]) -> set[str]:
    """Return definition names only; never count function parameters as symbols."""
    result: set[str] = set()
    for key in ("defined_symbols", "qualified_name"):
        value = candidate.get(key)
        values: Iterable[str]
        if isinstance(value, str):
            values = (value,)
        elif isinstance(value, list):
            values = (item for item in value if isinstance(item, str))
        else:
            values = ()
        for item in values:
            result.update(token.casefold() for token in IDENTIFIER.findall(item))
    signature = candidate.get("signature")
    if isinstance(signature, str):
        python_def = re.search(r"^\s*(?:async\s+)?def\s+([A-Za-z_][A-Za-z_0-9]*)\s*\(", signature)
        if python_def:
            result.add(python_def.group(1).casefold())
        else:
            # Indexer signatures are definition headers; for C/C++ this gets
            # the function immediately before the parameter list. Qualified
            # scope tokens are added separately from `qualified_name` above.
            call = re.search(r"([A-Za-z_][A-Za-z_0-9]*)\s*\(", signature)
            if call:
                result.add(call.group(1).casefold())
    return result


def _query_words(task: str, diagnostics: str = "") -> set[str]:
    return {token.casefold() for token in IDENTIFIER.findall(task + "\n" + diagnostics)}


def _task_code_lines(task: str) -> list[str]:
    """Extract standalone assignment-like code lines from otherwise plain prose."""
    result = []
    for line in task.splitlines():
        candidate = line.strip().strip("`").strip()
        if re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*\s*=\s*(?!=).+", candidate):
            try:
                parsed = ast.parse(candidate)
            except (SyntaxError, ValueError):
                continue
            # Require one parseable assignment statement so prose after a code
            # fragment (or an ordinary spaced equals sign) is not anchored.
            if len(parsed.body) == 1 and isinstance(parsed.body[0], ast.Assign):
                result.append(candidate)
    return sorted(set(result))


def _definition_name(candidate: dict[str, Any]) -> str | None:
    signature = candidate.get("signature")
    if isinstance(signature, str):
        python_def = re.search(r"^\s*(?:async\s+)?def\s+([A-Za-z_][A-Za-z_0-9]*)\s*\(", signature)
        if python_def:
            return python_def.group(1).casefold()
        call = re.search(r"([A-Za-z_][A-Za-z_0-9]*)\s*\(", signature)
        if call:
            return call.group(1).casefold()
    symbols = candidate.get("defined_symbols")
    if isinstance(symbols, str):
        raw = symbols
    elif isinstance(symbols, list) and symbols and isinstance(symbols[0], str):
        raw = symbols[0]
    else:
        return None
    tokens = IDENTIFIER.findall(raw)
    return tokens[-1].casefold() if tokens else None


def _exact_named_symbols(
    index: dict[str, Any], task: str, diagnostics: str = ""
) -> dict[str, int]:
    """Count indexed definitions whose exact symbol token occurs in plain task prose."""
    words = _query_words(task, diagnostics)
    definition_counts: Counter[str] = Counter()
    definition_candidates = 0
    for item in index.get("snippets", []):
        if not isinstance(item, dict) or not (_is_complete_body(item) or _is_signature(item)):
            continue
        names = _candidate_symbols(item)
        if names:
            definition_candidates += 1
            definition_counts.update(names)
    # A small corpus-relative frequency cutoff keeps prose words like
    # "iterable" or "response" from acting like names. The floor avoids a
    # zero-frequency effect on tiny generated development repositories.
    rare_definition_ceiling = max(5, int(definition_candidates * 0.01 + 0.999))
    return {
        name: definition_counts[name]
        for name in sorted(words & definition_counts.keys())
        if len(name) >= 5 and name not in COMMON_SYMBOLS
        and definition_counts[name] <= rare_definition_ceiling
    }


def _pool_contract_digest(retrieved: dict[str, Any]) -> str:
    candidates = []
    for item in retrieved.get("candidates", []):
        if not isinstance(item, dict):
            candidates.append(item)
            continue
        candidates.append({
            key: value for key, value in item.items()
            if key not in {"value", "covers", "reasons", "cost"}
        })
    payload = {
        "candidates": candidates,
        "relationships": retrieved.get("relationships", []),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def _cost_candidates(candidates: list[dict[str, Any]], counter: TokenCounter) -> None:
    for candidate in candidates:
        candidate["cost"] = max(1, counter.count(render_snippet(candidate)) + 2)


def _selected_ids(
    retrieved: dict[str, Any], budget: int, counter: TokenCounter, selector: str
) -> tuple[list[str], float]:
    request = {
        "schema": "contextfish.select.v1",
        "selector": selector,
        "budget": max(0, budget - counter.count(HEADER)),
        "candidates": copy.deepcopy(retrieved["candidates"]),
        "relationships": copy.deepcopy(retrieved.get("relationships", [])),
        "limits": {"beam_width": 16, "max_nodes": 10000, "deadline_ms": 1000},
    }
    start = time.perf_counter()
    response = select(request)
    return list(response.get("selected", [])), time.perf_counter() - start


def _body_candidates(items: list[dict[str, Any]], path: str, symbol: str) -> list[dict[str, Any]]:
    symbol = symbol.casefold()
    return [
        item for item in items
        if item.get("path") == path
        and symbol in _candidate_symbols(item)
        and _is_complete_body(item)
    ]


def _source_body_check(root: Path, path: str, symbol: str, markers: list[str]) -> dict[str, Any]:
    text = (root / path).read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    start = next(
        (i for i, line in enumerate(lines, start=1)
         if re.search(rf"^\s*(?:async\s+)?def\s+{re.escape(symbol)}\s*\(", line)),
        None,
    )
    # Parse-only AST inspection establishes a full Python function body when
    # possible; malformed/legacy files still retain the literal source check.
    ast_body_lines: list[int] = []
    try:
        module = ast.parse(text)
        stack: list[ast.AST] = list(module.body)
        while stack:
            node = stack.pop()
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == symbol:
                ast_body_lines.append(node.end_lineno or node.lineno)
            stack.extend(getattr(node, "body", []))
    except (SyntaxError, ValueError):
        pass
    return {
        "path": path,
        "definition_line": start,
        "parse_only_function_end_lines": ast_body_lines,
        "source_markers_found": {marker: marker in text for marker in markers},
        "all_source_markers_found": all(marker in text for marker in markers),
    }


def _selection_sweep(
    evaluated: dict[str, Any],
    target_ids: set[str],
    task_named_symbols: set[str],
    task_code_lines: list[str],
    budget: int,
    counter: TokenCounter,
    selectors: list[str],
) -> dict[str, Any]:
    base = copy.deepcopy(evaluated)
    pool = base["candidates"]
    _cost_candidates(pool, counter)
    per_selector: dict[str, Any] = {}
    focused_ids = {
        item["id"] for item in pool
        if any(
            marker in str(reason).casefold()
            for reason in item.get("reasons", [])
            for marker in (
                "source-aware exact identifier matches",
                "contains exact identifier(s)",
                "contains task expression in executable source",
                "contains task literal in executable source",
                "task evidence occurs in a complete implementation body",
            )
        )
    }
    focus_suppression: dict[str, Any] = {}
    strict_focus_ids: set[str] = set()
    for item in pool:
        if _candidate_symbols(item) & task_named_symbols:
            strict_focus_ids.add(str(item.get("id")))
            continue
        text = item.get("text", "")
        path = str(item.get("path", ""))
        if not isinstance(text, str):
            continue
        code, _, _, _ = _source_channels(text, path, partial=bool(item.get("partial", False)))
        compact_code = _compact(code).casefold()
        if any(_compact(line).casefold() in compact_code for line in task_code_lines):
            strict_focus_ids.add(str(item.get("id")))
    for selector in selectors:
        selected, elapsed = _selected_ids(base, budget, counter, selector)
        target_selected = sorted(target_ids & set(selected))
        by_id = {item.get("id"): item for item in pool}
        selector_budget = max(0, budget - counter.count(HEADER))
        selected_cost = sum(int(by_id[ident].get("cost", 0)) for ident in selected if ident in by_id)
        selected_set = set(selected)
        feasibility = []
        for ident in sorted(target_ids):
            item = by_id.get(ident)
            if not item:
                continue
            conflicts = set(item.get("conflicts", [])) & selected_set
            cost = int(item.get("cost", 0))
            slack = max(0, selector_budget - selected_cost)
            feasibility.append({
                "id": ident,
                "cost": cost,
                "individually_fits_selector_budget": cost <= selector_budget,
                "currently_selected_conflicts": sorted(conflicts),
                "selected_cost": selected_cost,
                "remaining_slack": slack,
                "additional_displacement_cost_needed": max(0, cost - slack),
            })
        first_delta: int | None = None
        if target_ids and not target_selected:
            for delta in range(25, 1001, 25):
                trial = copy.deepcopy(base)
                for item in trial["candidates"]:
                    if item.get("id") in target_ids:
                        item["value"] = min(1000, int(item.get("value", 0)) + delta)
                selected_trial, _ = _selected_ids(trial, budget, counter, selector)
                if target_ids & set(selected_trial):
                    first_delta = delta
                    break
            if first_delta is None:
                # If score saturation prevents the loop detecting a change,
                # report whether direct target utility could fit at all.
                for item in by_id.values():
                    if item.get("id") in target_ids and item.get("cost", budget + 1) > budget:
                        break
        per_selector[selector] = {
            "selected_target_ids": target_selected,
            "target_selected": bool(target_selected),
            "minimum_value_increment_to_enter_in_25_point_sweep": first_delta,
            "selected_count": len(selected),
            "selector_budget": selector_budget,
            "selected_cost": selected_cost,
            "target_feasibility_against_current_selection": feasibility,
            "selector_seconds": round(elapsed, 6),
        }

        # A separate diagnostic asks whether generic lexical utility is the
        # competing pressure: attenuate candidates without a source-level task
        # signal and remove their generic covers, while leaving focused source
        # candidates and every pool/constraint byte untouched. This is a
        # sensitivity sweep, not a proposed production parameter.
        focus_suppression[selector] = {}
        for factor in (75, 50, 25, 0):
            trial = copy.deepcopy(base)
            for item in trial["candidates"]:
                if item.get("mandatory") or item.get("id") in focused_ids:
                    continue
                item["value"] = int(item.get("value", 0)) * factor // 100
                item["covers"] = []
            selected_trial, _ = _selected_ids(trial, budget, counter, selector)
            focus_suppression[selector][str(factor)] = {
                "target_selected_ids": sorted(target_ids & set(selected_trial)),
                "target_selected": bool(target_ids & set(selected_trial)),
                "selected_count": len(selected_trial),
            }

    strict_focus_suppression: dict[str, Any] = {}
    for selector in selectors:
        trial = copy.deepcopy(base)
        for item in trial["candidates"]:
            if item.get("mandatory") or item.get("id") in strict_focus_ids:
                continue
            item["value"] = 0
            item["covers"] = []
        selected_trial, _ = _selected_ids(trial, budget, counter, selector)
        strict_focus_suppression[selector] = {
            "strict_source_focus_candidate_count": len(strict_focus_ids),
            "selected_target_ids": sorted(target_ids & set(selected_trial)),
            "target_selected": bool(target_ids & set(selected_trial)),
            "selected_count": len(selected_trial),
        }

    # Test the narrower competing-signature density cap independently. The
    # cap only applies to same-path, same-name signatures when the complete
    # task-named body is already present and individually fits the nominal
    # budget; it never inserts that body or changes candidate constraints.
    cap_result: dict[str, Any] = {}
    body_by_key: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for item in pool:
        name = _definition_name(item)
        if _is_complete_body(item) and name:
            body_by_key.setdefault((str(item.get("path", "")), name), []).append(item)
    trial = copy.deepcopy(base)
    by_id = {item["id"]: item for item in trial["candidates"]}
    capped_ids: list[str] = []
    for item in trial["candidates"]:
        if not _is_signature(item):
            continue
        name = _definition_name(item)
        key = (str(item.get("path", "")), name) if name else None
        bodies = [body for body in body_by_key.get(key, []) if body.get("id") in target_ids] if key else []
        if not bodies:
            continue
        body = max(bodies, key=lambda c: int(c.get("value", 0)))
        if int(body.get("cost", budget + 1)) > budget:
            continue
        body_utility = int(body.get("value", 0)) + 100 * len(body.get("covers", []))
        sig_covers = len(item.get("covers", []))
        # Strictly below the body's value density using integer arithmetic.
        density_ceiling = max(0, (body_utility * int(item.get("cost", 1)) - 1) // max(1, int(body.get("cost", 1))))
        max_value = max(0, density_ceiling - 100 * sig_covers)
        old_value = int(item.get("value", 0))
        if old_value > max_value:
            item["value"] = max_value
            capped_ids.append(str(item.get("id")))
    if capped_ids:
        for selector in selectors:
            selected, elapsed = _selected_ids(trial, budget, counter, selector)
            cap_result[selector] = {
                "capped_signature_ids": sorted(capped_ids),
                "selected_target_ids": sorted(target_ids & set(selected)),
                "target_selected": bool(target_ids & set(selected)),
                "selector_seconds": round(elapsed, 6),
            }
    else:
        cap_result = {selector: {"capped_signature_ids": [], "target_selected": False}
                      for selector in selectors}
    return {
        "current": per_selector,
        "generic_evidence_suppression_sweep": {
            "focused_candidate_count": len(focused_ids),
            "unfocused_candidates_have_covers_removed": True,
            "unfocused_value_factor_percent": [75, 50, 25, 0],
            "by_selector": focus_suppression,
        },
        "strict_task_anchor_only_suppression": {
            "focus_basis": "rare exact defined symbol in task prose or a standalone code-shaped assignment line in executable source",
            "unfocused_value_and_covers_zeroed": True,
            "by_selector": strict_focus_suppression,
        },
        "signature_density_cap_only": cap_result,
    }


def _public_task(task_def: dict[str, Any], counter: TokenCounter, selectors: list[str]) -> dict[str, Any]:
    manifest = json.loads(task_def["manifest"].read_text(encoding="utf-8"))
    manifest_task = next(item for item in manifest["tasks"] if item["id"] == task_def["id"])
    commit = manifest_task["base_commit"]
    task = manifest_task["task"]
    diagnostics = manifest_task.get("diagnostics", "")
    with tempfile.TemporaryDirectory(prefix="contextfish-structure-next-") as tmp:
        source_root = Path(tmp) / "source"
        _archive_public_tree(task_def["git_source"], task_def["git_dir"], commit, source_root)
        index_start = time.perf_counter()
        index = build_index(source_root)
        index_seconds = time.perf_counter() - index_start
        source_check = _source_body_check(
            source_root, task_def["body_path"], task_def["body_symbol"], task_def["source_markers"]
        )

        retrieve_start = time.perf_counter()
        retrieved = retrieve(index, task, diagnostics)
        retrieve_seconds = time.perf_counter() - retrieve_start
        pool_digest_before = _pool_contract_digest(retrieved)
        _cost_candidates(retrieved["candidates"], counter)
        eval_start = time.perf_counter()
        evaluated = evaluate(index, task, diagnostics, retrieved)
        eval_seconds = time.perf_counter() - eval_start
        _cost_candidates(evaluated["candidates"], counter)
        pool_digest_after = _pool_contract_digest(evaluated)

        index_bodies = _body_candidates(index["snippets"], task_def["body_path"], task_def["body_symbol"])
        pool_bodies = _body_candidates(evaluated["candidates"], task_def["body_path"], task_def["body_symbol"])
        names = _exact_named_symbols(index, task, diagnostics)
        body_ids = {item["id"] for item in pool_bodies}
        current_candidates = {item["id"]: item for item in evaluated["candidates"]}
        body_data = []
        for body in index_bodies:
            current = current_candidates.get(body["id"])
            render_source = {**body, "value": 0, "covers": [], "mandatory": False, "reasons": []}
            body_data.append({
                "id": body["id"],
                "signature": body.get("signature"),
                "definition_kind": body.get("definition_kind"),
                "index_complete_body": True,
                "index_body_render_cost": max(1, counter.count(render_snippet(render_source)) + 2),
                "in_default_128_pool": current is not None,
                "exact_name_mentioned_in_plain_task": task_def["body_symbol"].casefold() in names,
                "indexed_definition_count_for_name": names.get(task_def["body_symbol"].casefold()),
                "cost": current.get("cost") if current else None,
                "structure_value": current.get("value") if current else None,
                "covers": current.get("covers", []) if current else [],
                "body_reasons": [
                    reason for reason in current.get("reasons", [])
                    if "body" in reason.casefold() or "identifier" in reason.casefold()
                ] if current else [],
            })

        selection = _selection_sweep(
            evaluated,
            body_ids,
            set(names),
            _task_code_lines(task),
            int(task_def["budget"]),
            counter,
            selectors,
        )
        return {
            "id": task_def["id"],
            "source": {"repo": task_def["repo_url"], "base_commit": commit},
            "task_sha256": hashlib.sha256(task.encode("utf-8")).hexdigest(),
            "budget": task_def["budget"],
            "provenance": "public task manifest + exact manifest commit archive; no attempt/pack outcomes",
            "index": {"snippet_count": len(index.get("snippets", [])), "build_seconds": round(index_seconds, 6)},
            "default_pool": {
                "candidate_count": len(evaluated["candidates"]),
                "body_in_pool": bool(pool_bodies),
                "body_ids": sorted(body_ids),
                "retrieve_seconds": round(retrieve_seconds, 6),
                "structure_evaluation_seconds": round(eval_seconds, 6),
                "pool_source_bytes_and_constraints_sha256": pool_digest_before,
                "pool_contract_preserved_by_evaluator": pool_digest_before == pool_digest_after,
                "candidate_cost_definition": "TokenCounter.count(render_snippet(candidate)) + 2, as in pack()",
            },
            "source_body_check": source_check,
            "body_candidates": body_data,
            "task_named_rare_symbols": names,
            "task_code_lines": _task_code_lines(task),
            "fixed_pool_selection": selection,
        }


def _development_probe(counter: TokenCounter, selectors: list[str]) -> dict[str, Any]:
    spec_path = ROOT / "docs/evidence/evaluator-loop/fresh-specs/development.cases.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    results: list[dict[str, Any]] = []
    # Deliberately ignore `evidence`, `negative_evidence`, and outcomes in the
    # case records. They are not inputs to this diagnostic or to its heuristic.
    for case in spec.get("cases", []):
        if not isinstance(case, dict) or not isinstance(case.get("files"), dict):
            continue
        case_id = str(case.get("id", "unknown"))
        task = str(case.get("task", ""))
        diagnostics = str(case.get("diagnostics", ""))
        budget = int(case.get("budget", 2000))
        with tempfile.TemporaryDirectory(prefix="contextfish-structure-dev-") as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            _materialize_development_case(case, repo)
            index = build_index(repo)
            retrieved = retrieve(index, task, diagnostics)
            _cost_candidates(retrieved["candidates"], counter)
            evaluated = evaluate(index, task, diagnostics, retrieved)
            _cost_candidates(evaluated["candidates"], counter)
            mentioned = _exact_named_symbols(index, task, diagnostics)
            ready = []
            for item in evaluated["candidates"]:
                if not _is_complete_body(item):
                    continue
                matched = sorted(_candidate_symbols(item) & mentioned.keys())
                if matched:
                    ready.append({
                        "id": item.get("id"),
                        "path": item.get("path"),
                        "symbols": matched,
                        "cost": item.get("cost"),
                    })
            # Only two deterministic selector treatments are used to assess
            # activation, not development-case evidence correctness.
            selected, _ = _selected_ids(evaluated, budget, counter, "greedy")
            selected_candidates = {item["id"]: item for item in evaluated["candidates"] if item["id"] in selected}
            results.append({
                "id": case_id,
                "archetype": case.get("archetype"),
                "index_count": len(index.get("snippets", [])),
                "fixed_pool_count": len(evaluated["candidates"]),
                "plain_task_rare_name_matches": mentioned,
                "complete_named_bodies_in_fixed_pool": ready,
                "selected_named_body_ids": sorted(set(selected) & {row["id"] for row in ready}),
                "selected_unrelated_long_code_count": sum(
                    1 for item in selected_candidates.values()
                    if _is_complete_body(item) and not (_candidate_symbols(item) & mentioned.keys())
                ),
            })
    return {
        "provenance": "development-only fixture specifications; source tasks materialized in temporary Git repositories; no evidence fields consumed",
        "case_count": len(results),
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--more-git-dir", type=Path, default=DEFAULT_FROZEN_BASE / "more-itertools.git")
    parser.add_argument("--requests-git-dir", type=Path, default=DEFAULT_FROZEN_BASE / "requests.git")
    parser.add_argument("--selectors", nargs="+", choices=["rank", "greedy", "beam"], default=["rank", "greedy"])
    parser.add_argument("--skip-development", action="store_true")
    parser.add_argument("--skip-public", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    for task_def in PUBLIC_TASKS:
        if task_def["id"].startswith("more-"):
            task_def["git_source"] = args.more_git_dir
        else:
            task_def["git_source"] = args.requests_git_dir
        if not task_def["git_source"].exists():
            raise SystemExit(f"missing exact-source Git object database: {task_def['git_source']}")

    counter = TokenCounter()
    output: dict[str, Any] = {
        "schema": "contextfish.structure-next-probe.v1",
        "hypothesis": (
            "A rare exact task-name match to a complete implementation body may establish body readiness; "
            "then ordinary fixed-pool value ranking can be tested against affordable body cost. "
            "This does not solve bodies omitted from retrieval or behavior described only by synonyms."
        ),
        "method": {
            "fixed_pool_only_for_selection": True,
            "no_forced_candidates_or_pins": True,
            "body_value_counterfactual": "sweep +25 through +1000, only for source-complete target bodies already in the default pool",
            "signature_density_cap": "tested alone, only for same-path/same-symbol siblings when target body is already in pool and individually fits nominal budget",
            "native_or_confirmation_data_read": False,
            "selection_render_cost": "TokenCounter.count(render_snippet(candidate)) + 2; budget reserves HEADER exactly as pack()",
            "timing_scope": "local single-pass diagnostic; timings are not a performance claim",
        },
        "public_sources": [],
    }
    if not args.skip_public:
        for task_def in PUBLIC_TASKS:
            output["public_sources"].append(_public_task(task_def, counter, args.selectors))
    if not args.skip_development:
        output["development_control"] = _development_probe(counter, args.selectors)

    rendered = json.dumps(output, indent=2, sort_keys=True)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)


if __name__ == "__main__":
    main()
