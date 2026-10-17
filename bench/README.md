# Contextfish benchmark runner

`contextfish.bench.v1` manifests freeze task text, repository identity, base
commit, split, and independent test argv. `contextfish.runner.v1` configs choose
either an external JSON command or the Codex CLI adapter. Commands are argv
arrays; the runner never invokes a shell. External commands receive one JSON
request on stdin and return one JSON object on stdout. See `fake_runner.py` for
the small protocol example.

Each arm is extracted from the exact base tree into a fresh Git repository with
a single synthetic root commit and no origin or upstream refs. Every non-ordinary arm
calls `contextfish.packing.pack` and places its exact rendered `text` into the
initial prompt. Ordinary receives no Contextfish pack. A saved `prompt.md`,
`pack.md`, `pack.json`, request, raw runner logs, patch, usage, and result are
kept per attempt.

The submitted diff is applied to a second fresh base snapshot for grading.
Changed test files and test configuration are restored from the frozen base
before the manifest's test argv runs. Use `protected_test_paths` for repository
test fixtures that do not follow common `test`/`tests`/`spec` naming. Test
stdout and stderr are saved separately from agent output.

Wall time is enforced by terminating the launched process group on POSIX
systems. The external JSON adapter cannot enforce provider token or turn caps.
The installed Codex CLI emits usage at completed-turn boundaries but has no
hard total-token or max-turn option; those requested values are recorded as
unenforced. Codex JSONL `turn.completed` usage is summed across turns, retaining
raw input, cached-input, and output counts. Cached input is reported separately
and is not double-counted in total tokens. Price estimates are calculated only
when rates are supplied in the runner config.

## Synthetic smoke

This check validates the adapter, exact pack injection, patch preservation, and
independent test path. The fake runner uses a known edit and character-based
usage values; it is explicitly synthetic and cannot demonstrate coding gains.

## Controlled selector comparison

`runner.codex-selection.json` runs ordinary/rank/greedy/beam with one real Codex
attempt per arm. Use it with an eligible native manifest such as
`manifests/more-itertools-1304.json`. It consumes model usage and is a development
smoke, not a held-out estimate. Pack metadata records a selector-independent
candidate fingerprint; compare it to verify that ranking and search received
the same inputs.

`runner.codex-repeated.json` runs four repeats per arm, rotating order so each
arm occupies each run position once. The two-task development batch uses the
more-itertools manifest and `manifests/requests-2317.native.json` separately:

```sh
uv run contextfish bench \
  --manifest bench/manifests/more-itertools-1304.json \
  --runner-config bench/runner.codex-repeated.json \
  --output runs/repeated-eval-new/more-itertools
```

The Requests adaptation requires Python 3.9 and pytest 7.4.4 at
`/tmp/contextfish-requests-eval-env/bin/python`, the local path frozen in its
manifest. Its external grader uses in-memory HTTP responses and runs five
boundary test methods plus 36 selected network-free upstream tests. It does
not run the live-network suite or the official SWE-bench harness. The pristine
base preflight fails 11 boundary subtests while all 36 upstream tests pass.
The Python 3.9 environment is separate from Contextfish's Python 3.11+ runtime.

With that environment prepared, substitute the Requests manifest and a fresh
output directory in the command above. Summarize both runs with:

```sh
uv run python -m bench.summarize_repeated \
  runs/repeated-eval-new/more-itertools runs/repeated-eval-new/requests \
  --output runs/repeated-eval-new/results.json
uv run python -m unittest bench.test_summarize_repeated -v
```

The summary retains failed attempts, reports missing usage, and records paired
task/repeat token changes with correctness alongside them. Repeats of two
development issues do not constitute a held-out or broadly representative
evaluation.

## Literal chess experiment

`runner.codex-chess.json` compares ordinary, greedy, chess-material and actual
Stockfish with two repeats. Install the optional `chess` extra and provide an
external Stockfish binary on PATH or through `CONTEXTFISH_STOCKFISH`. Its
`selector_limits` object freezes board seed, nodes per board and feature
encoding. Two repeats rotate order but do not balance all four positions.

```sh
uv run --extra dev --extra chess contextfish bench \
  --manifest bench/manifests/more-itertools-1304.json \
  --runner-config bench/runner.codex-chess.json \
  --output runs/chess-mapping-new/more-itertools
```

Repeat with the Requests native manifest and its pinned Python environment.
The same `bench.summarize_repeated` command accepts these arms and retains
failures and missing usage. The separate `python -m bench.chess_experiment`
source-evidence comparison adds geometry seeds and a feature-blind control.
See [the mapping specification and results](../docs/CHESS_MAPPING_EXPERIMENT.md).

The source-evidence check is separate from coding evaluation:

```sh
uv run python bench/selection_quality.py \
  --stockfish-repo /path/to/frozen/Stockfish \
  --output runs/selection-quality/report.json
```

The checkout must match the commit in `docs/evidence/selection-quality/tasks.json`.
That specification fixes path-plus-source requirements before comparison and
includes Python/C++ fixtures, boilerplate, diagnostics, tight budgets, and a
mandatory-budget failure. The report independently recounts emitted tokens,
checks identical candidate inputs, and reports evidence recall separately from
the selector's proxy score. It does not measure complete-attempt token savings.

```sh
python3 bench/synthetic_benchmark.py --workspace /tmp/contextfish-synthetic
```

To prepare the same task for a real Codex CLI smoke, run
`python3 bench/synthetic_benchmark.py --workspace /tmp/contextfish-codex-smoke --prepare-only`,
then run `contextfish bench` with the generated `manifest.json` and
`bench/runner.codex-smoke.json`. That config uses one tiny local fixture and
three arms; it is not a full pilot. It may consume model usage, so run it only
when intentionally requested.

## Real-task pilot status

`freeze_swebench.py` converts an official SWE-bench JSONL export into a 10-task
development and 30-task held-out issue-only manifest. It requires an immutable
dataset commit ID and explicit, repository-disjoint allowlists (at least two
development repositories and three held-out repositories), rejects duplicate
instance IDs, and uses deterministic round-robin selection. It copies only
`instance_id`, `repo`, `base_commit`, and `problem_statement`; reference patches,
test patches, and outcome labels are not included. Its output explicitly
requires the official SWE-bench harness and is not directly gradeable by the
local `test_command` runner.

The 40-task candidate roster is frozen at `manifests/pilot.issue-only.json`,
binding SWE-bench Lite revision `6ec7bb89b9342f664a54a6e0a6ea6501d3437cc2`.
Environment eligibility is unverified and the held-out pilot has not run.
This environment has no Docker executable, so it cannot establish pinned,
isolated test environments for a real-task pilot. The preregistration worksheet is
`pilot_preregistration.template.md`; fill it only after selecting and verifying
real tasks, a reproducible image digest, and the official grading command. The
local runner executes the manifest's test argv directly on its independent
checkout and does not claim container isolation.

`preflight.py` reports Git, Docker, runner, manifest, and base-commit readiness
without starting an agent or executing task tests.

The native real-issue development check uses `manifests/more-itertools-1304.json`
and `runner.codex-development.json`. It passed all three arms with actual Codex
agents and fresh-checkout grading; recorded usage was higher for both packs
than ordinary search. Its external grader runs four boundary cases plus the
932 original tests. See `../docs/IMPLEMENTATION_STATUS.md` for the evidence and
limitations. The issue-only SWE-bench roster cannot launch ungraded agents via
the native runner.

