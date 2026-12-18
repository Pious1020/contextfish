# Contextfish evaluator loop — 2026-10-13/14

This report covers a bounded evaluator research and implementation loop. It compares source evidence and actual coding-agent behavior separately. All coding tasks are development tasks graded by native adaptations; these are not official SWE-bench results or heldout generalization evidence.

## What changed

Contextfish now offers five opt-in evaluators alongside its original scorer: BM25F, source structure, graph bundles, a small calibrated ranker, and precision-focused scoring. A separate global BM25F retriever can admit useful implementations absent from the original 128-candidate pool. The CLI defaults remain baseline retrieval, baseline scoring, and greedy selection.

The central finding is that the evaluator and candidate pool constrain the search. A selector cannot choose an implementation that never enters the pool. A cheap declaration can also outrank the implementation containing the bug. Giving such an implementation the maximum numeric score alone did not fix the three diagnosed examples because coverage bonuses and value per token still favored other snippets.

The new `focus` evaluator uses strict source anchors: a rare definition name mentioned in the task, or an exact Python assignment present in an executable complete body. It promotes affordable matching bodies and reduces generic competing coverage, falling back to structure scoring when no eligible anchor exists. It does not estimate a calibrated probability of coding success. Tests cover substring collisions, negated/stale task text, comments/docstrings, declaration-only stubs, unaffordable bodies, pins, and candidate immutability.

The new `bm25-global` retriever scores all indexed non-file spans, preserves pins/direct anchors/rare named owners, and applies file-balanced capping. It makes no provider calls. It deliberately changes the candidate pool, so it is a separate retrieval treatment rather than a fixed-pool evaluator improvement.

## Round 1: competing evaluators

Implementation/harness freeze: `5abbabb51613c8411bc271410b00b692e63a61529aceebc2bb69936ad1c85d5f`. Twelve generated development cases and twelve separately authored generated confirmation cases share archetypes; they are synthetic miniature repositories. Formal development and confirmation each completed 150 pack checks without errors. Fixed source/cost/constraint fingerprints matched across evaluators, and objectives matched across selectors within each evaluator.

| Greedy evaluator | Generated confirmation weighted macro evidence recall |
| --- | ---: |
| Original baseline | 0.569 |
| BM25F | 0.652 |
| Structure | 0.686 |
| Graph | 0.486 |
| Calibrated ranker | 0.488 |

BM25F and structure advanced to 48 actual GPT-6-Luna/max coding attempts: ordinary search, original greedy, greedy BM25F, and greedy structure; three historical issues with four repeats per arm and balanced arm positions. The common initial context budget was 2,000 tokens, with 120 seconds for the agent and 90 seconds for independent grading. Every attempt passed and every usage record is present.

| Arm | Passed | Total provider tokens | Change versus original greedy |
| --- | ---: | ---: | ---: |
| Ordinary search | 12/12 | 3,859,132 | +27.8% |
| Original greedy | 12/12 | 3,019,274 | reference |
| Greedy BM25F | 12/12 | 2,837,717 | −6.0% |
| Greedy structure | 12/12 | 2,796,406 | −7.4% |

The aggregate hides task differences: structure regressed 7.3% on Requests #1963 while improving the other two issues. Early and replication batches also differed. Repeated trajectories are not additional independent issues, and all-pass results on three issues do not establish equivalent success rates. Cached input is included once in total input; these are token counts, not dollar savings.

The complete source snapshot, raw outcomes, usage, patches, grading logs, and checksum inventory are preserved in [round-one export 003](evidence/evaluator-loop/round1/export-003/).

## Round 2: retrieval plus focused utility

Implementation/harness freeze: `8e5141ab4daea578eb97384104695308766135c10f5a63d090474da4f0685ab7`. A new six-case development set and separately authored six-case generated confirmation set were written before the final implementation freeze. Each split completed 72 pack checks, zero errors, and twelve fixed source pools (two retrieval policies by six cases). Confirmation was first evaluated after the freeze. Original round-one confirmation was already open and was not treated as independent again.

| Retrieval / evaluator / selector | Fresh generated confirmation recall | Context tokens across six cases |
| --- | ---: | ---: |
| Baseline / baseline / greedy | 0.5042 | 1,371 |
| Baseline / structure / greedy | 0.8375 | 1,510 |
| Baseline / focus / greedy | 0.8375 | 1,458 |
| Global / baseline / greedy | 0.7333 | 1,605 |
| Global / structure / greedy | 0.9000 | 1,698 |
| Global / focus / greedy | 0.9000 | 1,632 |
| Global / focus / beam | 1.0000 | 4,263 |

Global focus saves 3.9% of context tokens versus global structure at the same measured recall, but uses more context than fixed-pool structure. It captures seven of eight declared decoy requirements versus eight for structure, so distractor rejection remains weak. Beam recovers the long partial implementation at additional context cost. None of these metrics measures downstream coding success.

At a 2,000-token budget, the combined treatment now includes all three previously missed complete bug-related bodies in source-only checks on exact historical base trees. Global retrieval alone admitted the absent `ichunked` implementation but still failed to select all three bodies. This distinction is why the final native treatment changes both retrieval and scoring.

The final 16-attempt native plan was registered before outcomes: `greedy-structure` versus `greedy-focus-global`, with greedy and the 2,000-token budget fixed. Three earlier issues receive two repeats each; additional Requests #2148 and pytest #11143 receive one repeat each, with opposite first-arm order. Every arm starts from an archive of its exact base commit. Independent grading uses a second checkout with protected tests/configuration restored, plus external probes. The two new graders were preflighted against both failing base code and independent positive controls.

All 16 final attempts passed, with no timeouts, runner errors, or missing usage. This brings the loop to **64 completed coding attempts, all passing their independent native grading**. Eight final attempts per treatment used the same model and limits.

| Final arm | Passed | Total provider tokens | Uncached input | Median pack time | Median full attempt time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Greedy structure | 8/8 | 1,933,128 | 266,032 | 1.41 s | 53.11 s |
| Greedy global focus | 8/8 | 1,948,775 | 204,049 | 2.26 s | 56.14 s |

Global focus used **0.81% more total tokens**, despite 23.3% fewer uncached input tokens. Cached input and output composition differ, so neither figure implies a dollar-cost change without model prices. The median matched-pair token change was −10.7%, which does not cancel the aggregate regression: the large Requests #2148 increase outweighs several smaller wins.

| Task | Structure total tokens | Global focus total tokens | Change |
| --- | ---: | ---: | ---: |
| more-itertools-1304 | 509,159 | 291,845 | -42.7% |
| psf__requests-1963 | 652,311 | 572,009 | -12.3% |
| psf__requests-2148 | 223,803 | 536,828 | +139.9% |
| psf__requests-2317 | 390,138 | 354,063 | -9.2% |
| pytest-dev__pytest-11143 | 157,717 | 194,030 | +23.0% |

The original three issues have two repetitions per arm; each additional issue has only one. Four of eight matched pairs improved and four regressed. All three familiar tasks improved in aggregate, while both additional tasks regressed. The aggregate gives familiar issues twice the weight of the additional issues, according to the registered repeats. These results are too small and variable to identify a general winner or a success-rate guarantee.

A read-only trajectory check found that the Requests #2148 global-focus pack actually included both `iter_content` and `content`; baseline structure omitted those bodies. Nevertheless, its agent executed 13 shell commands versus five for the control, including one failed test invocation under the inherited Python 3.12 environment and three passing invocations after a legacy compatibility shim. The control made no local pytest invocation; both patches passed external grading. The pytest global pack fell back to structure and both arms omitted the actual assertion-rewrite implementation from their initial context; both agents found it through search, with seven versus four shell commands. This shows why including more relevant source does not by itself prove fewer total agent tokens. It does not establish the causes of the regressions from one trajectory per new issue.

The machine-readable report retains every record, cached/uncached/output usage, elapsed and packing times, and the eight matched pairs. It is rebuilt by `runs/evaluator-loop/build_round2_summary.py`, including failures and missing usage if present; the raw logs and independent graders remain the audit authority.


## Components researched and rejected

The [pretrained code embedding probe](PRETRAINED_EVALUATOR_RESEARCH.md) tested a pinned Jina code model and pinned architecture code locally. On the 56 retrieved development snippets, positive-over-explicit-decoy ranking accuracy was 17.4%, versus BM25F's 82.6%. Removing all observed truncation with a 2,048-token pass did not improve rankings. Cached-document query scoring was about 29 ms, versus roughly 0.82 ms for the tiny BM25F pool screen; source re-embedding and model loading add further cost. These generated diagnostics reject this model for the current treatment, rather than proving all neural evaluators ineffective. No model/runtime dependency was added to Contextfish.

The graph evaluator and development-calibrated ranker also failed to improve the first confirmation screen. Their results remain preserved. The calibrated scorer was trained on generated source-evidence preferences, not on actual agent success or marginal token savings; that distinction limits what its learned scores mean.

## What remains of the chess idea

The actual Stockfish experiment remains available. In the new dependency-risk encoding, an unresolved source relationship creates a guarded capture; selecting supporting context removes the guard. Stockfish 18 demonstrated the predicted tactic: all six guarded principal variations contained the named recapture, while supplied-target boards matched the blind controls. The guarded root scored −681 to −753 cp versus +159 to +364 cp on matched blind boards.

However, across 96 generated-development source-pack arms, risk changed selected sets in only three of 48 matched pairs, including one evidence loss. Further chess moves still lack general context-action semantics. The earlier literal capture experiment also used more coding-agent tokens than greedy. These results support a working local tactical analogy, not a useful context search engine. See [the chess probe](evidence/evaluator-loop/chess-semantics-probe/README.md).

## Runtime, verification, and reproduction

The final Python suite passes 169 tests, with five additional repeated-summary checks. The Rust core was unchanged during this final iteration; its earlier 14 checks passed. An installed wheel was tested from `/tmp`: all 21 Python module files matched the frozen implementation, the emitted source and exact rendered token count were checked, and a complete `ichunked` implementation was selected in a 718/2,000-token pack for a short diagnostic task. The shorter smoke task differs from the native issue prompt.

The portable round-two export includes a separate selector-source addendum because its first frozen source tar listed Python/harness files only. The wheel's four Rust/Cargo files match the authored selector sources. The benchmark's native pipeline fingerprint also includes two generated Rust build files through a recursive glob; those exact small inputs are preserved separately to reconstruct the recorded fingerprint. They are not additional authored selector code. The implementation/harness freeze hash has a different scope and remains unchanged. Export 001 is preserved; export 002 carries this addendum and clarification.

Global retrieval adds local CPU cost. The illustrative Stockfish repository smoke indexed 3,864 spans: baseline structure packing took 1.21 s and global focus 2.58 s in one local pass. Focus fell back to structure and both global scorers emitted the same 3,911-token context. There are no labels or coding outcomes for this illustration, and it is not a stable runtime benchmark.

Try the experimental combined treatment:

```sh
uv run --extra dev --extra chess contextfish pack \
  --repo /path/to/repo --task-file issue.txt --budget 2000 \
  --selector greedy --retriever bm25-global --evaluator focus \
  --format json --output context.json
```

Use `--retriever baseline --evaluator structure` for the primary control. Neither treatment requires Stockfish. Retain JSON to inspect scorer reasons, retrieval policy, source-pool and objective fingerprints, selected spans, warnings, and local timing.

The prospective protocol and stopping bounds are in [the loop ledger](EVALUATOR_LOOP.md). Generated cases, frozen implementation snapshots, machine-readable summaries and raw native evidence are under [the evidence directory](evidence/evaluator-loop/). Native environments require their recorded Python/dependencies; Docker was unavailable, so no official container harness was run. Wall time is enforced by the adapter; full provider token/turn ceilings are not hard enforced. No price schedule was supplied.

## Decision and stopping point

Keep the new treatments opt-in. Structure is the strongest measured first-round candidate, but the experiments do not justify changing the public default or claiming a radical/general efficiency improvement. Global focus is promising for precise named implementations and repairs a genuine candidate-availability miss; the final batch does not establish aggregate token savings over structure.

The loop stops at its registered 64-attempt bound. The evidence also argues for ending the current hand-tuning cycle: graph, calibrated scoring and the pretrained embedding failed their admission screens; the next retrieval/focus iteration improved familiar implementation selection but did not repeat a total-token benefit on the added tasks. This is a practical diminishing-return judgment for these heuristics and fixtures, not proof that evaluator research is exhausted or that a globally best evaluator has been found. The provider quota interruption was idle time, not experiment time; the user-authorized resumption preserved the remaining active-work allowance.

The next useful work is a larger, preregistered heldout coding evaluation with reproducible agent-side environments, followed by training on **marginal agent utility**: whether including a span/bundle improves success and reduces subsequent work, conditional on context already present. Repeating noisy trajectories on the same few known issues or adding more hand-coded score bonuses is unlikely to answer that question. The native graders and raw trajectory collector built here supply a starting point, but their development data should not become the final test set.

For chess transposition, the unresolved requirement is still a sequence of context actions with an evaluator trained for coding outcomes. The implemented guarded-capture tactic is a concrete step, but Stockfish's chess-trained NNUE does not become a coding evaluator through file-to-piece encoding. Preserve that experiment separately until it beats matched material/blind controls and earns actual coding validation.

