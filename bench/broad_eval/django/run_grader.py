#!/usr/bin/env python3
"""Run the grader-only official Django regression patch in the current checkout.

This script is called by the benchmark only after the agent patch has been
applied to a fresh grader checkout and protected upstream tests/configuration
have been restored. The official SWE-bench test patch and labels are loaded
from the grader-only selective export; they are never copied into an agent
workspace or included in a task prompt.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any


HERE = Path(__file__).resolve().parent
BROAD_EVAL = HERE.parent
DATASET_PATH = BROAD_EVAL / "dataset" / "heldout-django.json"
INDEX_PATH = BROAD_EVAL / "dataset" / "index.json"
EXPECTED_EXPORT_SHA256 = "42a2b328e15aa96cdca3b767187aa90fc4ce837723e0f8a1e81d4d1c334f1594"
SUMMARY_RE = re.compile(r"^Ran (\d+) tests? in ([0-9.]+)s$", re.M)
SUITE_RE = re.compile(r"^(OK|FAILED)(?: \((.*)\))?$", re.M)
STATUS_RE = re.compile(r"\.\.\.\s*(ok|FAIL|ERROR|skipped(?:\s+.*)?|expected failure|unexpected success)\s*$", re.I)
TEST_HEAD_RE = re.compile(
    r"^(?P<method>[^\s()]+) \((?P<class>[^()]+)\)"
    r"(?:\s+\.\.\.(?:\s*(?P<status>ok|FAIL|ERROR|skipped(?:\s+.*)?|expected failure|unexpected success))?)?\s*$",
    re.I,
)
JOINED_TEST_HEADS_RE = re.compile(r"(?<=\.\.\.)\s+(?=[^\s()]+ \([^)]+\))")
FAILURE_HEADER_RE = re.compile(r"^(FAIL|ERROR): ([^\s]+) \(([^()]+)\)(?: \(.*\))?$")
TRACE_FRAME_RE = re.compile(r'^\s*File "([^"]+)", line \d+')
TRACE_FRAME_LINE_RE = re.compile(r'^\s*File "([^"]+)", line (\d+)')
EXCEPTION_LINE_RE = re.compile(r"^([A-Za-z_][\w.]*(?:Error|Exception|Warning|Exit|Interrupt))(?::|$)")
INFRA_EXCEPTION_NAMES = {
    "ImportError", "ModuleNotFoundError", "SyntaxError", "SystemExit",
    "KeyboardInterrupt",
}


def _read_metadata(task_id: str) -> tuple[dict[str, Any], str]:
    dataset_bytes = DATASET_PATH.read_bytes()
    index = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
    actual = hashlib.sha256(dataset_bytes).hexdigest()
    expected = index["export_sha256"]["django"]
    if expected != EXPECTED_EXPORT_SHA256 or actual != expected:
        raise ValueError("grader-only Django metadata digest does not match its frozen index")
    dataset = json.loads(dataset_bytes)
    if dataset.get("schema") != "contextfish.swebench.grader-metadata.v1":
        raise ValueError("unexpected grader-only metadata schema")
    if dataset.get("gold_implementation_patch_exported", False):
        raise ValueError("grader metadata must not export a gold implementation patch")
    matches = [row for row in dataset.get("tasks", []) if row.get("instance_id") == task_id]
    if len(matches) != 1:
        raise ValueError(f"expected exactly one grader metadata row for {task_id}")
    row = matches[0]
    if row.get("repo") != "django/django":
        raise ValueError(f"unexpected repository for {task_id}")
    for key in ("test_patch", "FAIL_TO_PASS", "PASS_TO_PASS"):
        if not row.get(key):
            raise ValueError(f"grader metadata field {key} is empty for {task_id}")
    return row, actual


def _parse_json_list(value: Any, key: str) -> list[str]:
    parsed = json.loads(value) if isinstance(value, str) else value
    if not isinstance(parsed, list) or not all(isinstance(item, str) for item in parsed):
        raise ValueError(f"{key} must be a JSON array of strings")
    return parsed


def _test_directives(patch: str) -> list[str]:
    """Mirror SWE-bench's Django file-based directives from grader test_patch."""
    paths: set[str] = set()
    for line in patch.splitlines():
        if not line.startswith("+++ b/"):
            continue
        path = line[6:]
        if path.startswith("tests/") and path.endswith(".py"):
            module = path[len("tests/"):-3].replace("/", ".")
            if module.endswith(".__init__"):
                module = module[:-len(".__init__")]
            if module:
                paths.add(module)
    if not paths:
        raise ValueError("official Django test patch contains no tests/*.py directive")
    return sorted(paths)


def _apply_official_test_patch(repo: Path, patch: str) -> str:
    check = subprocess.run(
        ["git", "apply", "--check", "--whitespace=nowarn", "-"],
        cwd=repo,
        input=patch,
        text=True,
        capture_output=True,
        check=False,
    )
    if check.returncode == 0:
        applied = subprocess.run(
            ["git", "apply", "--whitespace=nowarn", "-"],
            cwd=repo,
            input=patch,
            text=True,
            capture_output=True,
            check=False,
        )
        if applied.returncode:
            raise RuntimeError("could not apply official grader-only test patch: " + applied.stderr.strip())
        return "applied"
    reverse = subprocess.run(
        ["git", "apply", "--reverse", "--check", "--whitespace=nowarn", "-"],
        cwd=repo,
        input=patch,
        text=True,
        capture_output=True,
        check=False,
    )
    if reverse.returncode == 0:
        return "already_applied"
    raise RuntimeError("official grader-only test patch does not apply: " + check.stderr.strip())


def _status(value: str) -> str:
    low = value.lower()
    if low == "ok":
        return "passed"
    if low == "fail":
        return "failed"
    if low == "error":
        return "error"
    if low.startswith("skipped"):
        return "skipped"
    if low == "expected failure":
        return "expected_failure"
    if low == "unexpected success":
        return "unexpected_success"
    return "unknown"


def _combined_status(outcomes: list[str]) -> str:
    if "failed" in outcomes and "error" in outcomes:
        return "failed_and_errored"
    for value in ("error", "failed", "skipped", "unexpected_success", "expected_failure", "passed"):
        if value in outcomes:
            return value
    return "pending"


def _parse_test_results(output: str) -> tuple[list[dict[str, str]], dict[str, Any]]:
    rows: list[dict[str, str]] = []
    current: dict[str, str] | None = None

    def finish() -> None:
        nonlocal current
        if current is not None:
            current["status"] = _combined_status(current["outcomes"])
            rows.append(current)
            current = None

    for line in output.splitlines():
        segments = JOINED_TEST_HEADS_RE.split(line.strip())
        matches = [TEST_HEAD_RE.match(segment) for segment in segments]
        if any(matches):
            for segment, match in zip(segments, matches):
                if not match:
                    continue
                finish()
                current = {
                    "method": match.group("method"),
                    "class": match.group("class"),
                    "full_name": f"{match.group('method')} ({match.group('class')})",
                    "description": "",
                    "outcomes": [_status(match.group("status"))] if match.group("status") else [],
                }
            continue
        if current is None:
            continue
        status_match = STATUS_RE.search(line)
        if status_match:
            prefix = line[:status_match.start()].strip()
            if prefix:
                current["description"] = (current["description"] + " " + prefix).strip()
            current["outcomes"].append(_status(status_match.group(1)))
        elif line.strip() and not current["outcomes"]:
            current["description"] = (current["description"] + " " + line.strip()).strip()
    finish()

    # Django's unittest runner reports subTest failures and errors in the
    # final failure summary, without attaching a status to the verbose test
    # line. Recover those outcomes by their real test method and class.
    outcome_header = re.compile(
        r"^(FAIL|ERROR): ([^\s]+) \(([^()]+)\)(?: \(.*\))?$"
    )
    by_name = {row["full_name"]: row for row in rows}
    for line in output.splitlines():
        header = outcome_header.match(line.strip())
        if not header:
            continue
        status = "failed" if header.group(1) == "FAIL" else "error"
        full_name = f"{header.group(2)} ({header.group(3)})"
        row = by_name.get(full_name)
        if row is None:
            row = {
                "method": header.group(2),
                "class": header.group(3),
                "full_name": full_name,
                "description": "",
                "outcomes": [],
            }
            by_name[full_name] = row
            rows.append(row)
        # A header may report several failing subTests for one method. Keep
        # distinct kinds once while preserving both FAIL and ERROR.
        outcomes = row.setdefault("outcomes", [])
        if status not in outcomes:
            outcomes.append(status)
        row["status"] = _combined_status(outcomes)

    normalized_output = "\n".join(line.strip() for line in output.splitlines())
    summary_match = SUMMARY_RE.search(normalized_output)
    suite_match = SUITE_RE.search(normalized_output)
    skipped_match = re.search(r"skipped=(\d+)", output)
    errors_match = re.search(r"errors=(\d+)", output)
    failures_match = re.search(r"failures=(\d+)", output)
    summary = {
        "tests_run": int(summary_match.group(1)) if summary_match else None,
        "duration_seconds": float(summary_match.group(2)) if summary_match else None,
        "suite_status": suite_match.group(1) if suite_match else "unparsed",
        "failures": int(failures_match.group(1)) if failures_match else 0,
        "errors": int(errors_match.group(1)) if errors_match else 0,
        "skipped": int(skipped_match.group(1)) if skipped_match else 0,
    }
    return rows, summary


def _normalize_label(value: str) -> str:
    return " ".join(value.casefold().split()).strip().rstrip(".")


def _resolve_label(label: str, rows: list[dict[str, str]]) -> dict[str, str] | None:
    explicit = re.fullmatch(r"([^\s()]+) \(([^()]+)\)", label)
    if explicit:
        key = f"{explicit.group(1)} ({explicit.group(2)})"
        matches = [row for row in rows if row["full_name"] == key]
    else:
        target = _normalize_label(label)
        matches = [row for row in rows if target in {
            _normalize_label(row["description"]),
            _normalize_label(row["method"]),
            _normalize_label(row["full_name"]),
        }]
    if len(matches) == 1:
        return matches[0]
    return None


def _required_statuses(
    labels: list[str],
    rows: list[dict[str, str]],
    category: str,
    failure_evidence: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    results = []
    for label in labels:
        row = _resolve_label(label, rows)
        result = {
            "label": label,
            "status": row["status"] if row else "not_found_or_ambiguous",
            "observed_test": row["full_name"] if row else None,
            "observed_description": row["description"] if row else None,
            "category": category,
        }
        if row:
            evidence = failure_evidence.get(row["full_name"], [])
            production_errors = [
                item for item in evidence
                if item["outcome"] == "error" and (
                    item["has_production_frame"] or item["callable_contracts"]
                )
                and not item["infrastructure_exception"]
            ]
            if row["status"] == "passed":
                result["failure_classification"] = "passed"
            elif row["status"] == "failed":
                result["failure_classification"] = "assertion_failure"
            elif row["status"] == "error":
                result["failure_classification"] = (
                    "code_exception" if production_errors else "unverified_error"
                )
            elif row["status"] == "failed_and_errored":
                result["failure_classification"] = (
                    "assertion_failure_and_code_exception"
                    if production_errors else "assertion_failure_and_unverified_error"
                )
            else:
                result["failure_classification"] = row["status"]
            if evidence:
                result["failure_evidence"] = evidence
        results.append(result)
    return results


def _failure_evidence(output: str, repo: Path) -> dict[str, list[dict[str, Any]]]:
    """Tie unittest failure summaries to exact test cases and repository frames.

    A target exception counts as a baseline regression only when the traceback
    reaches this checkout's Django implementation, excluding test directories
    and known import/setup exception classes. We retain the exception and a
    small frame sample so the eligibility decision stays reviewable.
    """
    lines = output.splitlines()
    headers: list[tuple[int, re.Match[str]]] = []
    for index, line in enumerate(lines):
        match = FAILURE_HEADER_RE.match(line.strip())
        if match:
            headers.append((index, match))

    django_root = (repo / "django").resolve()
    evidence: dict[str, list[dict[str, Any]]] = {}
    for position, (start, header) in enumerate(headers):
        end = headers[position + 1][0] if position + 1 < len(headers) else len(lines)
        block = lines[start:end]
        production_frames: list[str] = []
        all_frames: list[str] = []
        source_contexts: list[tuple[str, int, str]] = []
        exception_class = None
        exception_summary = None
        for line_index, line in enumerate(block):
            frame_match = TRACE_FRAME_RE.match(line)
            if frame_match:
                raw_path = frame_match.group(1)
                all_frames.append(raw_path)
                try:
                    frame_path = Path(raw_path).resolve()
                    relative = frame_path.relative_to(django_root)
                    if "tests" not in relative.parts:
                        production_frames.append(relative.as_posix())
                except (OSError, ValueError):
                    pass
                detailed_frame = TRACE_FRAME_LINE_RE.match(line)
                next_line = block[line_index + 1].strip() if line_index + 1 < len(block) else ""
                if detailed_frame and next_line and not next_line.startswith(("File ", "Traceback ")):
                    source_contexts.append((raw_path, int(detailed_frame.group(2)), next_line))
            candidate = line.strip()
            exception_match = EXCEPTION_LINE_RE.match(candidate)
            if exception_match:
                exception_class = exception_match.group(1)
                exception_summary = candidate[:500]
        full_name = f"{header.group(2)} ({header.group(3)})"
        callable_contracts = []
        if exception_class == "TypeError":
            for test_path, line_number, code_line in source_contexts:
                contract = _explicit_django_callable_contract(
                    repo, test_path, line_number, code_line, exception_summary
                )
                if contract:
                    callable_contracts.append(contract)
        evidence.setdefault(full_name, []).append({
            "outcome": "failed" if header.group(1) == "FAIL" else "error",
            "exception_class": exception_class,
            "exception_summary": exception_summary,
            "has_production_frame": bool(production_frames),
            "production_frames": list(dict.fromkeys(production_frames))[-8:],
            "traceback_frames": list(dict.fromkeys(all_frames))[-8:],
            "source_contexts": [
                {"path": path, "line": number, "code": code}
                for path, number, code in source_contexts[-4:]
            ],
            "callable_contracts": callable_contracts,
            "infrastructure_exception": exception_class in INFRA_EXCEPTION_NAMES,
        })
    return evidence


def _explicit_django_callable_contract(
    repo: Path, test_path: str, line_number: int, code_line: str,
    exception_summary: str | None,
) -> dict[str, Any] | None:
    """Recognize a TypeError raised before a tested Django callable is entered.

    Python argument binding can raise before the implementation appears in a
    traceback. In that narrow case, require all three pieces of evidence:
    (1) CPython's positional-arity TypeError naming the callable, (2) an
    explicit class-method call on a test source line, and (3) that class/method
    is statically defined in a Django module imported by the test. No source is
    imported or executed for this check.
    """
    if not exception_summary:
        return None
    arity = re.search(
        r"\b([A-Za-z_]\w*)\(\) (?:takes|missing) .*?positional argument",
        exception_summary,
    )
    if not arity:
        return None
    function_name = arity.group(1)
    test_file = Path(test_path).resolve()
    repo = repo.resolve()
    try:
        test_file.relative_to(repo / "tests")
        test_tree = ast.parse(test_file.read_text(encoding="utf-8"))
        call_tree = ast.parse(code_line)
    except (OSError, SyntaxError, ValueError):
        return None

    imported_modules: dict[str, str] = {}
    for node in ast.walk(test_tree):
        if not isinstance(node, ast.ImportFrom) or not node.module or not node.module.startswith("django."):
            continue
        for name in node.names:
            imported_modules[name.asname or name.name] = node.module

    candidates: set[tuple[str, str]] = set()
    for node in ast.walk(call_tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        if node.func.attr != function_name or not isinstance(node.func.value, ast.Name):
            continue
        receiver = node.func.value.id
        module = imported_modules.get(receiver)
        if module:
            candidates.add((module, receiver))

    for module, class_name in sorted(candidates):
        definition = _find_django_class_method(
            repo, module, class_name, function_name, set()
        )
        if definition:
            symbol_module, definition_path = definition
            return {
                "symbol": f"{symbol_module}.{class_name}.{function_name}",
                "definition_path": definition_path.relative_to(repo).as_posix(),
                "test_call_path": test_file.relative_to(repo).as_posix(),
                "test_call_line": line_number,
                "test_call": code_line[:300],
            }
    return None


def _find_django_class_method(
    repo: Path, module: str, class_name: str, function_name: str,
    visited: set[str],
) -> tuple[str, Path] | None:
    """Resolve an imported Django class through simple explicit/star re-exports."""
    if module in visited or not module.startswith("django."):
        return None
    visited.add(module)
    relative = Path(*module.split("."))
    module_paths = (repo / relative.with_suffix(".py"), repo / relative / "__init__.py")
    for module_path in module_paths:
        try:
            module_path.relative_to(repo / "django")
            module_tree = ast.parse(module_path.read_text(encoding="utf-8"))
        except (OSError, SyntaxError, ValueError):
            continue
        for node in module_tree.body:
            if not isinstance(node, ast.ClassDef) or node.name != class_name:
                continue
            if any(
                isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef))
                and member.name == function_name
                for member in node.body
            ):
                return module, module_path
        for node in module_tree.body:
            if not isinstance(node, ast.ImportFrom):
                continue
            imported_module = node.module
            if node.level:
                package_parts = module.split(".")[:-1]
                if module_path.name == "__init__.py":
                    package_parts = module.split(".")
                trim = max(0, node.level - 1)
                package_parts = package_parts[:len(package_parts) - trim]
                imported_module = ".".join(package_parts + ([node.module] if node.module else []))
            if not imported_module or not imported_module.startswith("django."):
                continue
            exported_as = [
                name.name for name in node.names
                if name.name == "*" or (name.asname or name.name) == class_name
            ]
            for source_name in exported_as:
                resolved = _find_django_class_method(
                    repo, imported_module, class_name if source_name == "*" else source_name,
                    function_name, visited,
                )
                if resolved:
                    return resolved
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task_id")
    parser.add_argument("--phase", choices=("grade", "baseline"), default="grade")
    args = parser.parse_args()

    row, dataset_sha = _read_metadata(args.task_id)
    fail_to_pass = _parse_json_list(row["FAIL_TO_PASS"], "FAIL_TO_PASS")
    pass_to_pass = _parse_json_list(row["PASS_TO_PASS"], "PASS_TO_PASS")
    directives = _test_directives(row["test_patch"])
    repo = Path.cwd().resolve()
    if not (repo / "tests" / "runtests.py").is_file():
        raise SystemExit("grader must run from a Django checkout containing tests/runtests.py")

    test_patch_sha = hashlib.sha256(row["test_patch"].encode("utf-8")).hexdigest()
    patch_state = _apply_official_test_patch(repo, row["test_patch"])
    command = [
        sys.executable,
        "tests/runtests.py",
        "--verbosity", "2",
        "--settings=test_sqlite",
        "--parallel", "1",
        *directives,
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(repo), *([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])]
    )
    # These locale settings are part of the official Django 3.0 SWE-bench
    # evaluation commands and are needed for deterministic Unicode behavior.
    env["LANG"] = "en_US.UTF-8"
    env["LANGUAGE"] = "en_US:en"
    env["LC_ALL"] = "en_US.UTF-8"
    env["PYTHONIOENCODING"] = "utf8"

    completed = subprocess.run(command, cwd=repo, env=env, text=True, capture_output=True, check=False)
    output = completed.stdout + ("\n" if completed.stdout and completed.stderr else "") + completed.stderr
    sys.stdout.write(output)
    results, summary = _parse_test_results(output)
    failure_evidence = _failure_evidence(output, repo)
    f2p_results = _required_statuses(
        fail_to_pass, results, "FAIL_TO_PASS", failure_evidence
    )
    p2p_results = _required_statuses(
        pass_to_pass, results, "PASS_TO_PASS", failure_evidence
    )
    all_required = f2p_results + p2p_results
    failures = [
        test for test in results
        if test["status"] in ("failed", "error", "failed_and_errored", "unexpected_success")
    ]
    errors = [test for test in results if test["status"] == "error"]
    requested = f2p_results + p2p_results
    observed_required = {item["observed_test"] for item in requested if item["observed_test"]}
    unexpected_failures = sorted(
        test["full_name"] for test in failures if test["full_name"] not in observed_required
    )
    accepted_baseline_classes = {
        "assertion_failure", "code_exception", "assertion_failure_and_code_exception"
    }
    has_assertion_failure = any(
        item.get("failure_classification") in (
            "assertion_failure", "assertion_failure_and_code_exception"
        )
        for item in f2p_results
    )
    has_code_exception = any(
        item.get("failure_classification") in (
            "code_exception", "assertion_failure_and_code_exception"
        )
        for item in f2p_results
    )
    f2p_baseline_classified = all(
        item["status"] == "passed"
        or item.get("failure_classification") in accepted_baseline_classes
        for item in f2p_results
    )
    baseline_valid = (
        completed.returncode != 0
        and (has_assertion_failure or has_code_exception)
        and f2p_baseline_classified
        and all(item["observed_test"] is not None for item in f2p_results)
        and all(item["status"] == "passed" for item in p2p_results)
        and all(item["observed_test"] is not None for item in p2p_results)
        and not unexpected_failures
        and summary["tests_run"] is not None
    )
    grade_valid = (
        completed.returncode == 0
        and all(item["status"] == "passed" for item in all_required)
        and summary["tests_run"] is not None
        and not failures
    )
    result = {
        "schema": "contextfish.django.native-grader-result.v1",
        "instance_id": args.task_id,
        "phase": args.phase,
        "status": "baseline_valid" if args.phase == "baseline" and baseline_valid else (
            "passed" if args.phase == "grade" and grade_valid else "failed"
        ),
        "metadata_sha256": dataset_sha,
        "test_patch_sha256": test_patch_sha,
        "test_patch_state": patch_state,
        "test_directives": directives,
        "test_command": command,
        "test_command_exit_code": completed.returncode,
        "summary": summary,
        "fail_to_pass": f2p_results,
        "pass_to_pass": p2p_results,
        "failed_or_errored_tests": [item["full_name"] for item in failures],
        "unexpected_failures": unexpected_failures,
        "f2p_assertion_failure_present": has_assertion_failure,
        "f2p_code_exception_present": has_code_exception,
        "f2p_failure_classifications": {
            item["label"]: item.get("failure_classification") for item in f2p_results
        },
        "f2p_error_only": [item["label"] for item in f2p_results if item["status"] == "error"],
        "unmatched_required_tests": [
            item["label"] for item in requested if item["status"] == "not_found_or_ambiguous"
        ],
        "non_required_skips": [item["full_name"] for item in results if item["status"] == "skipped"],
    }
    print("CONTEXTFISH_DJANGO_GRADER_RESULT=" + json.dumps(result, sort_keys=True))
    if args.phase == "baseline":
        return 0 if baseline_valid else 1
    return 0 if grade_valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
