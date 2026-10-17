"""Independent pytest entry point, launched with Python isolated mode.

Only the grader calls this process. Its test IDs and test tree never become
context candidates or provider input. Source under test is imported after Python
startup, avoiding candidate sitecustomize and inherited plugin entry points.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--identifiers", type=Path, required=True)
    parser.add_argument("--junit", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(workspace / "src"), str(workspace)]
    os.chdir(workspace)
    import pytest
    identifiers = json.loads(args.identifiers.read_text())
    return pytest.main(["-q", "-c", str(args.config), "--rootdir=" + str(workspace),
                        "--junitxml=" + str(args.junit), *identifiers])


if __name__ == "__main__":
    raise SystemExit(main())
