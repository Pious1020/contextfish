#!/usr/bin/env python3
"""Generate and run a synthetic A/B/C smoke fixture.

Example: ``python3 bench/synthetic_benchmark.py --workspace /tmp/cf-fixture``
The default output is ``<workspace>/runs``. This runs only the deterministic
fake runner and is explicitly not coding-quality evidence.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from contextfish.benchmark import run_benchmark  # noqa: E402
from synthetic_fixture import create_fixture  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", required=True, help="empty directory for generated fixture inputs")
    parser.add_argument("--output", help="benchmark output directory (defaults to WORKSPACE/runs)")
    parser.add_argument("--runner-config", help="use this runner config instead of the generated fake-runner config")
    parser.add_argument("--prepare-only", action="store_true", help="write fixture, manifest, and config without running an agent")
    args = parser.parse_args()
    root = Path(args.workspace).expanduser().resolve()
    fixture = create_fixture(root)
    manifest = {
        "schema": "contextfish.bench.v1",
        "tasks": [
            {
                "id": "synthetic-divide-zero",
                "repo_path": "./repo",
                "base_commit": fixture["base_commit"],
                "split": "synthetic-smoke",
                "task": "When the denominator is zero, divide must raise ValueError instead of returning zero.",
                "test_command": ["python3", "-m", "unittest", "discover", "-s", "tests", "-v"],
                "protected_test_paths": ["tests"],
            }
        ],
    }
    config = {
        "schema": "contextfish.runner.v1",
        "adapter": "external",
        "command": ["python3", "{bench_dir}/fake_runner.py"],
        "attempts": 1,
        "arms": ["ordinary", "greedy", "beam"],
        "pack_budget": 1500,
        "wall_time_seconds": 30,
    }
    manifest_path = root / "manifest.json"
    config_path = root / "runner.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    if args.prepare_only:
        print(json.dumps({"synthetic": True, "repo": str(fixture["repo"]), "base_commit": fixture["base_commit"], "manifest": str(manifest_path), "runner_config": str(config_path)}, indent=2))
        return 0
    output = Path(args.output).expanduser().resolve() if args.output else root / "runs"
    selected_config = Path(args.runner_config).expanduser().resolve() if args.runner_config else config_path
    result = run_benchmark(manifest_path, selected_config, output)
    print(json.dumps({"synthetic": True, **result}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

