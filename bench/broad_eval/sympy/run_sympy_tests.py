#!/usr/bin/env python3
"""Run exact SymPy function names with SymPy's native test reporter.

The selected SWE-bench records expose function names without pytest node IDs.
This adapter keeps the upstream SymPy test harness and changes only its
keyword comparison from substring to exact function-name matching. That
avoids accidentally treating e.g. ``test_sin`` as ``test_sinc``.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--paths", nargs="+", required=True)
    parser.add_argument("--selectors", nargs="+", required=True)
    args = parser.parse_args()
    repo = Path.cwd().resolve()
    if not (repo / "sympy" / "__init__.py").is_file():
        parser.error("run from the root of a frozen SymPy checkout")
    if len(set(args.selectors)) != len(args.selectors):
        parser.error("test selectors must be unique")
    if any(not (repo / path).is_file() for path in args.paths):
        parser.error("a frozen test source file is missing")

    os.environ["SYMPY_GROUND_TYPES"] = "python"
    sys.path.insert(0, str(repo))
    import sympy  # noqa: E402
    from sympy.utilities import runtests  # noqa: E402

    original_exec = runtests.exec_

    def exec_mark_selected_slow_tests(code, namespace, *positional, **keyword):
        result = original_exec(code, namespace, *positional, **keyword)
        for selector in args.selectors:
            function = namespace.get(selector)
            if callable(function):
                try:
                    function._slow = False
                except (AttributeError, TypeError):
                    pass
        return result

    def exact_name_match(self, function):
        if not self._kw:
            return True
        return getattr(function, "__name__", None) in self._kw

    runtests.exec_ = exec_mark_selected_slow_tests
    runtests.SymPyTests.matches = exact_name_match
    passed = sympy.test(
        *args.paths,
        kw=args.selectors,
        verbose=True,
        colors=False,
        force_colors=False,
        sort=True,
        seed=0,
        timeout=args.timeout,
        subprocess=False,
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
