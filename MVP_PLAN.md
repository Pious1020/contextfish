# Contextfish MVP plan

Date: 2026-10-13
Status: standalone CLI, selectors, and coding runner implemented; smoke evaluations completed. The held-out pilot and evidence-of-value gates remain pending. See `docs/IMPLEMENTATION_STATUS.md`.
Chosen entry point: standalone CLI plus a controlled coding benchmark.

## Product goal

Given a repository, a coding task, and a token budget, produce a useful bundle of real source snippets that a coding agent can consume immediately. Measure whether providing that bundle reduces the total work needed to produce a correct patch.

The first demo is one command that writes context for a real bug report. The first evidence of value is a comparison using the same coding agent, task, tools, and resource limits with different context-selection strategies.

The hypothesis is **task-aware selection plus limited search over complementary snippets improves the usefulness of context per token**. Neural scoring is a later experiment. The MVP should establish the data pipeline, a credible baseline, and end-to-end measurement before training a model.

## What the earlier prototype already proves

The earlier project is at `/Users/piousvir/Developer/work/lattice/crates/contextfish`, merged in commit `a56cefa3c` on 2026-07-18. The Lattice reference tree is read-only; development for this MVP belongs in this standalone directory.

Inspected implementation:

| Existing component | Verified behavior | MVP treatment |
| --- | --- | --- |
| `src/identity.rs` | Canonical SHA-256 and advisory incremental signatures | Reuse the content-identity approach and portable helpers where useful |
| `src/eval.rs` | Incremental sum of per-piece, manually supplied integer features | Reuse the accumulator pattern; add actual task features and bundle interactions |
| `src/search.rs` | Acquisition action planning; separate alternating verification search | Reuse cancellation, deterministic ordering, and search patterns; build a bundle selector |
| `src/compiler.rs` and `src/main.rs` | Git identity capture and supplied descriptors; CLI descriptors have fixed relevance of 500 | Add automatic source indexing and candidate retrieval |
| `src/board.rs` | 64 slots, each identified by lane and evidence maturity | Keep as historical reference; bundle eligibility must not depend on chessboard collisions |
| Python coordinator integration | Default-off comparison after the ordinary tool plan has been created | Replace with a standalone benchmark that actually injects selected source text |
| ContextBench v1 | Twelve synthetic descriptor-selection cases | Preserve as historical evidence; introduce real coding tasks |

Earlier in this session, all **109 Rust tests passed**. ContextBench was also rerun with `repeat=2` and `nodes=4096`; the fresh report is preserved at `docs/evidence/contextbench-baseline.json`.

| Method | Exact expected action sets | Estimated selected tokens |
| --- | --- | --- |
| ContextFish | 12/12 | 660 |
| Transparent greedy | 11/12 | 580 |
| Authority-first | 10/12 | 532 |

This is evidence that the existing mechanisms run. It does not establish real coding quality or token savings. The existing suite uses more estimated tokens than its strongest baseline.

Two important design constraints follow directly from the code:

1. **Ranked alternatives are not a context bundle.** Acquisition `multipv` returns independently ranked root actions. Combining those outputs does not enforce a shared rendered-context budget or account for redundancy.
2. **Forecastless acquisition does not provide multi-step bundle optimization.** In `acquisition_action_value`, an action without forecasts returns its metadata prior minus cost without recursively exploring subsequent selections. We must not manufacture observations or outcome probabilities just to obtain deeper search.

## Scope of the first release

Supported tasks: diagnosing and fixing a Python bug in a Git repository, using an issue description and optional existing failure output. Python is the first language so syntax-aware extraction can use the standard-library AST. Markdown and configuration files remain searchable text. Add another language after the first evaluation.

Deliver:

- Automatic local indexing of tracked source, tests, and relevant text files.
- Task-aware candidate retrieval without a model call.
- Real function/class snippets, imports, file paths, and line ranges.
- A transparent scorer and two selectors: greedy and bounded beam search.
- A hard token limit on the complete rendered context block.
- JSON and Markdown output, with reasons and exact source hashes.
- One model-agnostic runner adapter that injects the block into a coding agent.
- A reproducible benchmark measuring actual patch correctness and total usage.

Subsequent work: a learned scorer, NNUE experiments, automatic context eviction during a conversation, multi-language parsing, agent-specific plugins, and hosted services. These are outside the first release. The earlier Builder/Skeptic game is also outside the first release.

## User experience

Implemented commands:

```sh
contextfish index --repo /path/to/repo

contextfish pack \
  --repo /path/to/repo \
  --task-file issue.txt \
  --budget 8000 \
  --tokenizer-profile bench/tokenizer.json \
  --selector beam \
  --format markdown \
  --output context.md

contextfish bench \
  --manifest bench/manifests/pilot.json \
  --runner-config bench/runner.json \
  --output runs/pilot
```

`pack` accepts optional `--diagnostics-file` and repeatable `--pin path` arguments. It can update a stale index automatically, with indexing time reported separately. `--format json` returns the same actual snippets plus machine-readable provenance and selection reasons.

The pack budget covers the entire injected block: source text, headings, paths, line labels, separators, and pinned instruction text. The task prompt, agent system instructions, and tool definitions are separately counted by the runner. The renderer does not duplicate the task prompt. A budget too small for pinned material produces an explicit error with the minimum required size.

Example selection reasons: “defines a symbol named in the failure,” “imports the selected implementation,” and “tests a selected symbol.” Reasons describe observed relationships; they do not claim that the selected file causes the bug.

## Architecture

```text
Working tree -> Python indexer -> content-addressed index
Task + diagnostics -> candidate retrieval -> candidate snippets and graph
                                            |
                                            v
                            Rust scorer + greedy/beam selector
                                            |
                                            v
                        Python renderer + exact token validation
                                            |
                                            v
                         context.md / pack.json -> coding agent
                                                      |
                                                      v
                                          patch + tests + usage report
```

Use Python for the CLI, AST extraction, rendering, token counting, and benchmark orchestration. Use a small Rust backend for shared scoring and the two selectors. Exchange one versioned JSON request/result through a subprocess; avoid an FFI layer for the MVP. Both selectors must use the same candidate pool, objective, rendering rules, and budget.

The Rust backend should have a bundle-specific model instead of requiring every snippet to occupy a chessboard square. A bundle is a set of snippet IDs with rendered cost, covered features, selected relationships, and provenance. Reuse existing portable primitives deliberately rather than importing the Lattice coordinator and the full legacy state model.

Proposed layout:

```text
pyproject.toml
src/contextfish/             CLI, indexing, retrieval, rendering, runner
crates/contextfish-core/     bundle model, scoring, greedy, beam, identity
bench/manifests/             frozen task IDs, base commits, splits
bench/                      runner and tokenizer profiles, reports
tests/                      budget, indexing, provenance, and CLI tests
docs/evidence/               existing benchmark snapshot
runs/                       generated benchmark artifacts; ignored by Git
```

### Index and candidate generation

1. Enumerate files through Git, respecting ignore rules. Exclude binary, generated, dependency, and cache content by default. User-selected untracked files can be included explicitly.
2. Parse Python without importing or executing repository code. Record functions/classes with decorators, imports, signatures, line ranges, identifiers, and module relationships. Label unresolved/dynamic links as unknown. Use bounded text windows for unsupported syntax and text files; report fallback parsing.
3. Produce candidate representations: a definition body, a signature/import block, or a bounded text span. Very large definitions get clearly identified partial spans. At most one overlapping representation should count toward a bundle; merge overlapping source ranges before final accounting.
4. Retrieve from task words, paths, exact identifiers, and diagnostic anchors. Add related definitions, callers when statically identifiable, and tests referencing those symbols. Combine lexical retrieval with bounded graph expansion.
5. Start with a pool of at most 128 snippets. Preserve explicit anchors and pins before truncating the optional pool. Record omitted candidates so retrieval failures can be diagnosed separately from selection failures.

Index entries bind repository-relative path, content SHA-256, parser version, span, symbols, and relationships. Token counts additionally bind the tokenizer profile. Changed contents invalidate dependent extraction and graph records. Query-specific scores are recalculated for each task. Warm operation can consult metadata, but source hashes are checked before producing a pack. A concurrent edit triggers bounded retry or an explicit stale-source result.

### Scoring

Start with a versioned, explainable objective using only information available before the fix:

```text
bundle usefulness =
    task and diagnostic relevance
  + coverage of distinct task concepts
  + corroborating implementation/test relationships
  + useful dependency connections
  - repeated or overlapping information

subject to: rendered tokens <= budget
```

Normalize feature terms onto compatible scales. Token capacity is a constraint. Use useful gain per added token for greedy ordering and deterministic tie-breaking; do not add unscaled token counts, action counts, and monetary units into a single score as the legacy action-cost function does.

The score must change with the bundle. Adding a second snippet covering the same concepts has diminishing benefit; adding a related test or dependency can have additional benefit. Relationship bonuses are bounded, generic, and derived from the indexed graph. They are not bespoke rules for benchmark cases.

Define a `BundleEvaluator` interface for scoring and incremental updates. This permits replacing the transparent scorer with a trained model later. The first implementation makes no learned-model claim.

### Bundle search

Greedy repeatedly selects the highest marginal gain per added token, recalculating gains after each addition. It is both a useful standalone selector and the beam search incumbent.

Beam search starts from the pinned set and the greedy incumbent. It explores additions and small swaps; linked pairs may be considered together when individually weak snippets jointly supply useful evidence. Deduplicate states by selected snippet IDs and versioned inputs. Enforce shared budget, node, and wall-time limits. Suggested initial limits: beam width 16, candidate pool 128, 10,000 expansions, and a one-second deadline. Tune only on development tasks.

The result on timeout is the best complete, valid bundle found. Under the same objective, search should never return a lower-scoring valid bundle than its greedy incumbent. This is a property of the proxy objective, not a guarantee of better coding outcomes.

Adding already indexed text is a deterministic selection operation. No hypothetical test result, semantic observation, or outcome probability is required. The selected text can still be irrelevant; the coding benchmark measures that.

### Rendering and exact accounting

Return original source with paths and line ranges. Include enough imports or enclosing signatures to interpret a selected span. Keep every pack reproducible through content hashes and a recorded selector/scorer configuration.

Use the configured model tokenizer locally. Search may use cached per-snippet counts, but the complete final block must be tokenized after merging and formatting. If formatting or token-boundary effects exceed the budget, remove the least useful optional material and revalidate. Count omissions and distinguish intentional partial spans from complete definitions.

Tokenizer profiles pin model/tokenizer identity and version. An estimated-token mode may aid development, but cannot support exact-budget acceptance or savings claims. The benchmark records provider usage separately from local pack counts.

## Benchmark design

Use the existing twelve cases for historical regression only. Create a pilot manifest of **40 real Python issue-resolution tasks**: ten development tasks and thirty held-out tasks, split by repository. Prefer at least two development repositories and three held-out repositories. Select tasks with reproducible environments before evaluating any selector.

SWE-bench Lite or Verified provides issue/base-commit tasks and a patch-evaluation harness. Freeze the chosen instance IDs, dataset revision, container/image identity, and eligibility criteria before the main run. Reproduce original failures and verify evaluation environments before admitting tasks. Do not quietly replace tasks that Contextfish fails. The official harness applies generated patches and checks repository tests: [SWE-bench evaluation](https://www.swebench.com/SWE-bench/guides/evaluation/).

Expose only the issue and the repository at its base commit to retrieval and the coding agent. Keep reference patches, test patches, fix commits, and evaluation labels outside the indexed tree and model input. Reference changed paths can provide diagnostic weak labels after selection, but are not a complete list of needed context.

Run three primary arms:

| Arm | Initial context | Purpose |
| --- | --- | --- |
| A | Ordinary model-directed repository search, without a Contextfish pack | Practical baseline |
| B | Pack selected by the task-aware scorer with greedy selection | Measure retrieval/scorer contribution |
| C | Pack selected by the same scorer with beam search | Isolate the contribution of search |

Use the same pinned coding runner, model, reasoning settings, prompts, editing/search tools, test access, and limits in all arms. All agents retain access to ordinary search and reads; recovery from a weak pack counts toward total usage. Agent configurations and credentials are runtime inputs; selection itself makes no model call. The first comparison injects one initial pack. Automatic repacking during the run is a subsequent experiment.

Use a common 8K pack budget for B and C, with 4K/16K development-only checks. Give all arms equal total token, wall-time, and turn ceilings; seeded text counts toward those ceilings. Alternate arm order and record all failures. Run three independent attempts per task for the frozen held-out comparison. This is 270 held-out agent attempts, plus development runs; estimate spend from a small development smoke run before launching the full comparison.

Record for every attempt:

- Task ID, base commit, model/runner/scorer/tokenizer versions, seed where supported, and exact pack.
- Submitted patch and independent test result, including regressions.
- Total provider input/output usage across every call, including injected context and subsequent reads. Preserve raw usage fields and avoid double-counting reasoning tokens that are a subset of another total.
- Cached versus uncached usage where available, configured prices and resulting model cost.
- Search/read counts, extra retrieval, time to first useful evidence, and invalid/stale packs.
- Selector time and index build/update time separately; report cold and warm execution.

Report results for all attempts, not just successful ones. Show paired success differences, task-level costs, cost per solved task, median and tail latency, and uncertainty intervals. Thirty tasks are a pilot: matching success counts is not proof of population-level non-inferiority. Repeated attempts from one task are not thirty new independent tasks.

The broad index cost is real even though it uses no LLM tokens. Report it per repository and amortized across tasks; include cold-start results so expensive preprocessing cannot disappear from the comparison. Do not claim that a smaller initial context block guarantees a cheaper complete run.

## Sequenced build milestones

Estimates are focused engineering days, not promises. Expect approximately 10–15 days, with the largest uncertainty in reproducible coding-runner and benchmark setup. Work on benchmark environments early.

| Milestone | Work and deliverable | Verification gate | Estimate |
| --- | --- | --- | --- |
| M0: freeze the starting point | Record source commit, preserve evidence/notices, choose portable helpers, establish standalone packaging and schemas | Clean build/install without Lattice runtime, source paths, or coordinator dependencies | 1 day |
| M1: real index | Git enumeration, Python AST spans, lexical index, bounded dependency/test links, content invalidation | Hand-inspected sample repos; edits update spans/links; unresolved syntax is reported | 1–2 days |
| M2: usable greedy pack | Candidate retrieval, transparent bundle scoring, exact renderer and pins | CLI produces real source; task changes affect selection; final budget always holds | 2 days |
| M3: bundle search | Rust beam selector, pair/swap expansion, deduplication, greedy incumbent, limits | Small exhaustive cases agree with known optimum where the configured search covers all states; timeout returns valid incumbent | 1–2 days |
| M4: offline diagnostics | Real task manifest, weak-label retrieval diagnostics, scorer and search ablation | Separate candidate-pool misses from selector misses; frozen development configuration | 1 day |
| M5: coding runner | One runner adapter, initial-pack injection, raw usage logs, patch grading | One real issue executes end-to-end in all three arms with comparable tools and accounting | 1–2 days |
| M6: frozen pilot | Run held-out comparison; publish raw artifacts and report | Independent test outcomes, identical limits, complete usage, and explicit infrastructure failures | 2–3 days |
| M7: package the MVP | CLI help, install instructions, example, reproducibility commands, limits | Fresh install can index, pack, and reproduce a small benchmark subset | 1 day |

Implementation order: **M0 -> M1 -> M2 -> M3 -> M4 -> M5 -> M6 -> M7**. The environment preflight and manifest preparation in M4/M5 can begin during M1, before any tuning results exist.

Meaningful tests should cover: token overflow after formatting, required pins exceeding budget, changed-source invalidation, incorrect dependency links, overlapping snippets counted twice, a complementary pair beating individually attractive distractors, interrupted search retaining its incumbent, and renderer/source consistency. Preserve applicable existing identity and cancellation tests when extracting those helpers. Re-run the old regression suite only if changing the old implementation; the existing tree remains a reference.

## MVP completion and evidence of value

Engineering completion:

- One installable CLI selects source automatically from a supported repository and real task.
- Both selectors produce valid, reproducible context within the exact rendered budget.
- Warm packing p95 is at most one second on a recorded reference machine and corpus; cold indexing is reported independently.
- One reproducible runner produces graded patches and complete usage artifacts for all three arms.
- The held-out report can be regenerated without reference-patch access by the selector or agent.

Preregistered pilot targets, which are hypotheses rather than promised gains:

1. **Efficiency route:** B or C reduces aggregate total input tokens by at least 25% versus A, while the average number of solved tasks across repeats is no lower. Report actual model cost, cost per solved task, regressions, and uncertainty alongside tokens.
2. **Quality route:** B or C solves at least two additional tasks on average out of thirty versus A within the same ceilings, with no increase in aggregate model cost.
3. **Search route:** C beats B on real correctness or cost while including selector overhead. Search only becomes the default if it earns that role. Otherwise ship greedy as the practical MVP and retain beam as an experiment.

Do not confuse a working implementation with demonstrated value. If all arms tie or regress, keep the report and diagnose candidate recall, scoring, pack interpretability, and runner behavior before adding model complexity.

## Learned evaluator and NNUE follow-up

The MVP records the data a learned scorer needs: task features, candidate graph, selected bundle, cost, and independent outcome. Successful-run inclusion is not a causal usefulness label. Collect controlled addition/removal/substitution experiments on development repositories before training.

First compare a small learned ranker with the transparent scorer under the same selector. Then test an NNUE-inspired bundle evaluator against a conventional small network. Keep test repositories and tasks outside training. Measure scoring quality, incremental-update cost, end-to-end outcome, and cold feature-building cost.

Use NNUE only if features remain sufficiently stable under small bundle changes and its incremental updates provide a measured advantage. Stockfish's existing chess weights are not part of the MVP.

## Sources and implementation anchors

- Existing evaluator: `/Users/piousvir/Developer/work/lattice/crates/contextfish/src/eval.rs`, especially `EvalPolicy::default` and `EvalAccumulator`.
- Existing action search: `/Users/piousvir/Developer/work/lattice/crates/contextfish/src/search.rs`, especially `acquisition_iteration`, `acquisition_action_value`, and `action_cost_score`.
- Existing descriptor path: `/Users/piousvir/Developer/work/lattice/crates/contextfish/src/main.rs`, `load_repository_descriptors`.
- Existing integration: `/Users/piousvir/Developer/work/lattice/packages/agent-orchestrator/agent_orchestrator/coordinator.py`, `_compare_contextfish_shadow` and `_contextfish_snapshot`.
- [Python AST documentation](https://docs.python.org/3/library/ast.html) for syntax extraction.
- [SWE-bench overview](https://www.swebench.com/SWE-bench/) and [evaluation guide](https://www.swebench.com/SWE-bench/guides/evaluation/) for real patch grading.
