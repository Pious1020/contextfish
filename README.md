# Contextfish

Contextfish turns a coding task and a Git repository into a bundle of original source snippets within a token budget. It runs locally without an LLM call. A transparent scorer estimates task relevance; static ranking, greedy selection, or bounded beam search chooses a bundle with useful coverage and relationships.

This is a standalone Python CLI with a Rust selector and an optional experiment that translates snippet choices into legal chess captures for the actual Stockfish engine. The default selectors use a source-specific objective. Stockfish is an external executable required only for the experimental chess selectors.

The [neural research build](docs/NEURAL_IMPLEMENTATION_STATUS.md) adds a
4,640,070-parameter source-body network and an attributed Stockfish-derived
context engine. Initial source representation training and reference/export
checks are recorded; causal utility training and repeated OpenCode policy
evaluation remain in progress. Install the research dependencies with
`uv sync --extra dev --extra neural`.

## Install

Requires Python 3.11+, Git, and Rust/Cargo for the first selector build. The initial build also needs access to crates.io unless Cargo's dependencies are cached. Later runs reuse the compiled executable. The source checkout is sufficient:

```sh
uv sync --extra dev
uv run contextfish doctor
```

Or install the package with `python3 -m pip install .`. Wheels include the Rust source; Cargo builds into the user's cache on the first pack. An existing compiled selector can be supplied through `CONTEXTFISH_CORE=/path/to/contextfish-core`.

## Select source for a task

```sh
uv run contextfish index --repo /path/to/git/repo --output index.json

uv run contextfish pack \
  --repo /path/to/git/repo \
  --task 'parse_count incorrectly returns None for zero counts' \
  --budget 8000 \
  --selector greedy \
  --output context.md
```

Use `--task-file issue.txt` for a longer task, `--diagnostics-file failure.txt` for existing failure output, and repeatable `--pin AGENTS.md` for required files. Pins must fit in full; an insufficient budget gives the minimum required size. Supported untracked text files can be explicitly pinned. Ordinary indexing reads tracked files, skips symlinks/binaries/dependency and generated directories, and never executes repository code.

`--selector rank` fills the budget in a fixed order of standalone utility per token. `--selector greedy` recalculates each addition's marginal utility as the bundle grows. `--selector beam` explores bounded add/swap/linked-pair alternatives. All use the same objective and candidate pool. Packs expose a selector-independent `candidate_problem_sha256` for checking that a comparison uses identical inputs. Beam retains the greedy incumbent under that objective; this guarantees a proxy score, not coding success. Greedy remains the default until coding benchmarks demonstrate that search earns its additional overhead.

Experimental scorers are available through `--evaluator bm25`, `structure`, `graph`, `calibrated`, or `focus`; the default is `baseline`. They rerank a fixed source pool while preserving exact costs, pins and conflicts. `candidate_pool_sha256` checks that source and constraints match across scorer treatments; `candidate_problem_sha256` also includes their different ratings. The calibrated scorer is a small development-trained pairwise ranker, not a probability of task success. See [the evaluator comparison](docs/EVALUATOR_LOOP.md) for controls and current evidence.

```sh
uv run --extra dev --extra chess contextfish pack \
  --repo /path/to/git/repo --task-file issue.txt \
  --budget 2000 --selector greedy --evaluator structure \
  --format json --output structure-pack.json
```

The optional `--retriever bm25-global` scores all indexed source spans before capping the candidate pool. It can recover a useful implementation that a fixed-pool reranker never sees, at additional local CPU cost. `--evaluator focus` favors affordable complete implementations when the task supplies a rare exact definition name or an exact Python assignment; it falls back to structure scoring when those anchors are absent. Both options are experimental and use task/source inputs only. They make no provider calls and require no Stockfish executable.

```sh
uv run --extra dev --extra chess contextfish pack \
  --repo /path/to/git/repo --task-file issue.txt \
  --budget 2000 --selector greedy \
  --retriever bm25-global --evaluator focus \
  --format json --output focus-pack.json
```

Compare source-pool fingerprints only within the same retrieval policy. The combined option changes retrieval and scoring together; its behavior and limitations are documented in [global retrieval](docs/EVALUATOR_BM25_GLOBAL.md) and [focus scoring](docs/EVALUATOR_FOCUS.md).

The [64-attempt evaluator loop](docs/EVALUATOR_LOOP_REPORT.md) found no general winner. Structure used 7.4% fewer total tokens than original greedy over 48 attempts on three development issues. The final 16-attempt global-focus comparison used 0.8% more total tokens than structure, with regressions on both added issues. All native graders passed; these small development experiments do not establish equivalent success rates or heldout savings. Defaults remain unchanged.

The [frozen trained-evaluator benchmark](docs/TRAINED_EVALUATOR_BENCHMARK.md) separately tests the learned relevance scorer through the experimental OpenCode post-search adapter. This artifact is not loaded by `contextfish pack`. Its reproduced test ranking trails BM25F; the report includes real Muse Spark coding runs, full token accounting, and source-selection diagnostics.

The [neural evaluator and Stockfish integration plan](docs/NEURAL_STOCKFISH_BUILD_PLAN.md) specifies the separate, not-yet-built 4–6M source-aware bundle evaluator, a Stockfish-derived context-search engine, outcome training, and real-agent confirmation. The smaller Vista next-file neural models and the logistic benchmark above do not satisfy that integrated target.

`--format json` returns the rendered text, selected spans, reasons, file hashes, token counts, timing, warnings, and selector statistics. Source paths and line ranges accompany every span. Compact signatures and truncated definitions are labeled partial. Source hashes are checked before delivery; concurrent changes cause a retry or explicit error.

To try the literal chess mapping, install Stockfish separately and enable the optional dependency:

```sh
uv sync --extra dev --extra chess
uv run --extra chess contextfish pack \
  --repo /path/to/git/repo --task-file issue.txt \
  --budget 8000 --selector stockfish --chess-nodes 1000 \
  --chess-seed 0 --format json --output chess-pack.json
```

Use `--stockfish-binary /path/to/stockfish` if it is not on PATH. `chess-material` uses the same piece encoding without engine search; `stockfish-blind` removes the usefulness/cost features from the board as an ablation. JSON records engine identity, binary hash, network option names, positions and chosen moves. This first mapping makes captures select snippets, but does not give subsequent opponent moves coding semantics or search whole bundles. See [the experiment specification](docs/CHESS_MAPPING_EXPERIMENT.md) for the mapping, controls and results.

The default tokenizer is `tiktoken`'s `o200k_base` encoding. The **entire emitted context block** is counted, including headings, paths, fences, and pins. To choose and pin a local encoding, supply `--tokenizer-profile bench/tokenizer.json`. The recorded encoding count is exact for that encoding; it does not assert a provider's undocumented tokenizer mapping. Task, system, tool, and subsequent read tokens are separate from the pack budget and recorded through the coding runner.

## Reproduce the smoke benchmark

```sh
uv run python bench/synthetic_benchmark.py --workspace /tmp/contextfish-smoke
```

This creates a deterministic buggy Python repository and runs ordinary/greedy/beam with an explicitly fake runner. It checks pack injection, patch capture, independent tests, and result preservation. Its invented usage counters cannot demonstrate coding gains.

For an actual Codex run on the same small fixture:

```sh
uv run python bench/synthetic_benchmark.py \
  --workspace /tmp/contextfish-codex --prepare-only
uv run contextfish bench \
  --manifest /tmp/contextfish-codex/manifest.json \
  --runner-config bench/runner.codex-smoke.json \
  --output runs/codex-smoke-new
```

This requires a working, authenticated Codex CLI and consumes model usage. The configured model must be available to that account. Each attempt starts from an isolated base tree without upstream history. Grading applies its patch to a second fresh snapshot and restores protected tests and test configuration. See [bench/README.md](bench/README.md) for manifest/adapter contracts and limitations. External coding agents can use the same JSON-over-stdin adapter.

The initial smoke used GPT-6 Luna at maximum reasoning. All three arms passed independent grading on the synthetic fixture and on a real historical more-itertools issue. Both context strategies used more input tokens than ordinary search. A later four-arm run on that development issue passed all arms and recorded lower total provider tokens for greedy and beam. The opposite outcomes across these single-attempt runs do not establish reliable gains. Stockfish's independent source-evidence check still fails. See [docs/ITERATION_REPORT.md](docs/ITERATION_REPORT.md) for measurements and preserved failures.

The earlier [repeated evaluation](docs/REPEATED_EVAL_REPORT.md) completed 32 real-agent attempts across more-itertools and Requests, with four repeats per arm and rotated order. All attempts passed independent grading. Beam used 16.2% more total tokens across the more-itertools repeats and 6.9% fewer across the Requests repeats. These two development tasks do not establish reliable general gains. The [transfer study](docs/TRANSFERABLE_METHODS.md) identifies external evaluation and scoring components worth testing next.

The subsequent [literal chess experiment](docs/CHESS_MAPPING_EXPERIMENT.md) completed 16 actual-agent attempts with ordinary, greedy, material-only and Stockfish contexts. All passed grading, but Stockfish used 19.8% more total tokens than greedy on more-itertools and 23.8% more on Requests. Three board layouts also produced different source-evidence results. This first mapping works mechanically; it has not demonstrated an efficiency advantage. The next transposition must give source relationships and subsequent chess moves meaningful context semantics.

Reproduce the historical issue check with:

```sh
uv run contextfish bench \
  --manifest bench/manifests/more-itertools-1304.json \
  --runner-config bench/runner.codex-development.json \
  --output runs/more-itertools-1304-new
```

## Verify and develop

```sh
uv run --extra dev pytest -q
cargo test --locked --manifest-path src/contextfish/_rust/Cargo.toml
uv build
```

The Python tests cover source provenance, AST extraction, invalidation, conservative graph links, exact rendered budgets, pins, overlap constraints, adapters, and independent grading. Rust tests cover complementary pairs, tiny exhaustive optima, incumbent retention under tight limits, deterministic ties, invalid references, overflow, and resource limits.

Indexing uses Python ASTs and Tree-sitter for C/C++, with bounded text fallback for other supported formats. C/C++ extraction includes declarations, definitions, includes, and a bounded set of interior windows for large functions. It reads original source without preprocessing or compiling it. Local include links can be checked against indexed paths; C++ name links are syntax inferences and do not establish compiler-level resolution. Ambiguous and dynamic links remain unknown.

Retrieval uses corpus-frequency weighting, separate code/comment signals, visible-source checks, and a file-balanced candidate pool. Comments cannot claim task coverage or exact identifier boosts. Large definitions may be truncated, candidates can omit useful code, and no scoring rule establishes causal relevance. Indexing and retrieval still scale with repository size; the 128-candidate selector cap does not bound the cost of scanning the repository.

Full token/turn ceilings are not hard-enforced by the current Codex CLI adapter; the logs record that limitation and observed exceedances. Wall time is enforced. Native grading runs the chosen test command and requires the repository's dependencies; it does not supply container isolation or the SWE-bench official harness. Docker and a reproducible real-task environment are needed before the proposed held-out pilot. Its 40-task candidate roster is frozen at `bench/manifests/pilot.issue-only.json`, with reference patches excluded and environment eligibility pending. The project has not demonstrated a reliable general efficiency advantage. Its optional learned ranker is calibrated on generated development evidence rather than coding-agent utility.

See [MVP_PLAN.md](MVP_PLAN.md) for the hypothesis and planned 40-task pilot, [IMPLEMENTATION_CONTRACT.md](IMPLEMENTATION_CONTRACT.md) for module/protocol boundaries, and [docs/IMPLEMENTATION_STATUS.md](docs/IMPLEMENTATION_STATUS.md) for delivered work and remaining evaluation gates.

## Not in this repository

Benchmark run archives and integration-audit checkouts (`bench/broad_eval/archive/`, `bench/broad_eval/integration-audit/`), training partitions (`bench/neural/partitions/`), raw evidence dumps (`docs/evidence/`), source-freeze tarballs, and build output are kept locally and excluded by `.gitignore`. Reports under `docs/` that cite `docs/evidence/` paths refer to those local files.

The vendored Stockfish reference sources (`engines/contextfish-stockfish/upstream/`) and nlohmann/json header (`engines/contextfish-stockfish/vendor/json.hpp`, v3.11.3, MIT) are also excluded. `engines/contextfish-stockfish/PROVENANCE.json` records the upstream revision and file hashes; restore both directories before building the experimental engine.
