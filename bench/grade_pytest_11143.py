"""Independent offline grader for the pytest #11143 assertion-rewrite issue.

The public issue reports a numeric first expression being treated as a module
docstring and raising TypeError during collection. The grader writes tiny local
test modules and runs two focused upstream tests. It never reads a reference
patch and makes no network requests.
"""

from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile


CHECKOUT = Path.cwd().resolve()
SOURCE = CHECKOUT / "src"
VERSION_MODULE = SOURCE / "_pytest" / "_version.py"


def _ensure_archive_build_metadata():
    """Supply setuptools_scm's normally generated file for source archives.

    Exact-commit git archives omit this ignored build artifact. Its value only
    tags rewritten bytecode caches; the task regression is independent of the
    version string. A normal git worktree/build that already has the file is
    left untouched.
    """
    if not VERSION_MODULE.exists():
        VERSION_MODULE.write_text(
            'version = "7.2.0.dev0"\nversion_tuple = (7, 2, 0)\n',
            encoding="utf-8",
        )


def _environment():
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SOURCE)
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    env["PYTHONNOUSERSITE"] = "1"
    return env


def _run_probe(directory, filename, content):
    path = Path(directory) / filename
    config = Path(directory) / "pytest.ini"
    path.write_text(content, encoding="utf-8")
    config.write_text("[pytest]\n", encoding="utf-8")
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-c", str(config), str(path)],
        cwd=str(CHECKOUT),
        env=_environment(),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        universal_newlines=True,
        check=False,
    )


def _check_process(label, result, expected_returncode, required_output=(), forbidden_output=()):
    missing = [fragment for fragment in required_output if fragment not in result.stdout]
    present = [fragment for fragment in forbidden_output if fragment in result.stdout]
    ok = result.returncode == expected_returncode and not missing and not present
    print(
        json.dumps(
            {
                "case": label,
                "ok": ok,
                "returncode": result.returncode,
                "expected_returncode": expected_returncode,
                "missing_output": missing,
                "forbidden_output": present,
                "output": result.stdout,
            },
            sort_keys=True,
        )
    )
    return ok


def main():
    _ensure_archive_build_metadata()
    sys.path.insert(0, str(SOURCE))
    import pytest  # noqa: E402

    expected_package = (SOURCE / "pytest" / "__init__.py").resolve()
    if Path(pytest.__file__).resolve() != expected_package:
        raise RuntimeError(
            "grader must import pytest from the isolated checkout; got %s"
            % pytest.__file__
        )

    with tempfile.TemporaryDirectory(prefix="pytest-11143-grader-") as work:
        numeric_regression = _run_probe(
            work,
            "test_numeric_prefix.py",
            "17\n\ndef test_assertion_after_numeric_expression():\n"
            "    expected = 2\n    actual = 1\n"
            "    assert actual == expected\n",
        )
        numeric_ok = _check_process(
            "numeric-first-expression-rewritten-assertion",
            numeric_regression,
            1,
            required_output=("1 failed", "assert 1 == 2"),
            forbidden_output=("TypeError: argument of type 'int' is not iterable",),
        )

        docstring_success = _run_probe(
            work,
            "test_string_docstring_passes.py",
            '"ordinary module docstring"\n\n'
            "def test_positive_control():\n    assert 2 + 2 == 4\n",
        )
        pass_ok = _check_process(
            "string-docstring-success-control",
            docstring_success,
            0,
            required_output=("1 passed",),
        )

        docstring_failure = _run_probe(
            work,
            "test_string_docstring_failure.py",
            '"ordinary module docstring"\n\n'
            "def test_assertion_rewriting_control():\n"
            "    actual = 1\n    expected = 2\n"
            "    assert actual == expected\n",
        )
        rewrite_ok = _check_process(
            "string-docstring-rewritten-diagnostic-control",
            docstring_failure,
            1,
            required_output=("1 failed", "assert 1 == 2"),
            forbidden_output=("TypeError: argument of type 'int' is not iterable",),
        )

    env = _environment()
    upstream = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "pytester",
            "testing/test_assertion.py::TestImportHookInstallation::test_rewrite_ast",
            "testing/test_assertion.py::TestImportHookInstallation::test_register_assert_rewrite_checks_types",
        ],
        cwd=str(CHECKOUT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        universal_newlines=True,
        check=False,
    )
    print(upstream.stdout, end="")
    upstream_ok = upstream.returncode == 0 and "2 passed" in upstream.stdout
    print(
        json.dumps(
            {
                "case": "focused-upstream-assertion-rewrite-tests",
                "ok": upstream_ok,
                "returncode": upstream.returncode,
                "expected": "2 passed",
            },
            sort_keys=True,
        )
    )
    return 0 if numeric_ok and pass_ok and rewrite_ok and upstream_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
