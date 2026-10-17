# SymPy native broad-evaluation grader

This directory holds a native adaptation for the ten SymPy tasks in `heldout-sympy.json`. It uses SymPy's test runner with exact function-name matching because the selected metadata contains function names rather than pytest node IDs. It is not the official SWE-bench harness, and the experiment makes no official-harness claim.

The candidate prompt text comes byte-for-byte from `bench/manifests/pilot.issue-only.json`. Official `test_patch`, `FAIL_TO_PASS`, and `PASS_TO_PASS` values stay in the isolated grader-only tree at `/tmp/contextfish-broad-sympy-grader-only`; the implementation `patch` column was never read. `grade_task.py` applies those tests only in the separate grader checkout, after verifying its `HEAD^{tree}` equals the pinned base tree. Synthetic checkout commit IDs are allowed to differ from the upstream commit ID.

The frozen run uses Python 3.9.6 at `/tmp/contextfish-broad-sympy-py39/bin/python`, with `mpmath==1.1.0` and `pytest==7.4.4`, and reads exact base objects from the local cache `/tmp/contextfish-broad-sources/sympy.git`. The manifest freezes `PATH`, `PYTHONPATH`, timeout, source tree, and runtime script hashes. `frozen-grader.json` records the grader metadata and wrapper hashes; `eligibility-ledger.json` preserves every SymPy task's baseline result.

All ten exact-base checks qualified: every named F2P regression failed on the base, all named P2P controls passed, and no task had setup/import/collection errors or skipped tests. Two tasks produced in-test exceptions from SymPy implementation code (the matrix and permutation regressions); these are preserved as genuine baseline regressions. The fresh synthetic-checkout integration audit for `sympy__sympy-11400` independently confirmed 2/2 F2P failures, 29/29 P2P passes, no exceptions/skips, matching source tree, and Python 3.9.6.

To rerun the baseline qualification in the prepared local environment:

```sh
python3 bench/broad_eval/sympy/baseline_preflight.py --jobs 3
```

To run one isolated grader checkout, use the manifest's `test_command`; the wrapper verifies the exact base tree, injects the official test patch into that grader checkout, and checks every frozen selector. `run_sympy_tests.py` uses the upstream reporter and exact function-name selection so a selector such as `test_sin` cannot accidentally match `test_sinc`.

The detailed baseline report and raw test logs are retained under `/tmp/contextfish-broad-sympy-baseline` and `/tmp/contextfish-broad-sympy-grade-runs`, outside candidate task workspaces. The portable ledger keeps outcome counts, hashes, and evidence paths without copying test labels into the task manifest.
