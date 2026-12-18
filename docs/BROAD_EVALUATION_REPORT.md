# Broad native Contextfish evaluation

The current Contextfish methods do not demonstrate an overall improvement over ordinary agent search on this broader sample. The neural variant saves a small amount of observed model consumption while solving fewer issues; focus matches the ordinary solve count with higher token use and preparation time. The earlier development-set savings did not transfer reliably.

This campaign produced **145 primary coding-agent attempts on 29 eligible issues** across Django, SymPy, and Sphinx. An additional **30 attempted replications were affected by an account usage limit**. Their artifacts remain preserved, but they cannot establish clean repeatability. The earlier 64-attempt development campaign is separate.

## Primary results

Each method has one attempt on each of the same 29 issues. Token comparisons below use the **same 28 tasks with observed usage for every method**, including failed attempts. Solve counts and elapsed-time comparisons retain all 29 tasks. Negative changes mean less consumption or time.

| Method | Solved / 29 | Total model tokens vs ordinary, 28 matched tasks | Uncached input vs ordinary, 28 tasks | Benchmark elapsed vs ordinary, all 29 |
|---|---:|---:|---:|---:|
| Ordinary agent search | **18** | Baseline | Baseline | Baseline |
| Structure | 16 | +5.2% | +0.3% | +28.1% |
| Focus + global BM25 | **18** | +6.4% | +9.3% | +62.7% |
| New spans evaluator | 16 | +13.6% | +3.5% | +37.1% |
| New neural evaluator | 16 | −2.8% | −5.0% | +33.1% |

The ordinary agent solved two issues that structure did not, with no structure-only solve. The same 2-to-0 discordance holds for spans and neural. Focus traded one ordinary-only solve for one focus-only solve. Equal aggregate counts therefore do not mean identical issue coverage.

The preidentified Sphinx 10325 prompt mismatch also warrants a sensitivity view. Excluding that issue from cross-phase comparisons leaves 28 tasks and 27 complete token-usage pairs: spans uses 2.8% more tokens and neural 9.9% fewer than ordinary. Ordinary solves 17/28 and neural 15/28 in that subset. This does not remove the remaining symbol-order differences or restore missing timeout usage. The full primary table retains the mismatched issue. The [independent metrics audit](../bench/broad_eval/proposal-audit/terminal-primary-metrics.md) reports both views and every paired solve outcome.

Median per-task token changes were +7.0% for structure, +5.1% for focus, +11.9% for spans, and −5.1% for neural. Aggregate and median changes answer different questions; neither establishes stable savings from single attempts.

| Repository | Ordinary | Structure | Focus/global | Spans | Neural |
|---|---:|---:|---:|---:|---:|
| Django | 9/10 | 9/10 | 9/10 | 9/10 | 9/10 |
| SymPy | 4/10 | 3/10 | 5/10 | 3/10 | 3/10 |
| Sphinx | 5/9 | 4/9 | 4/9 | 4/9 | 4/9 |

All 145 task/arm outcomes, observed token components, agent time, preparation time, elapsed time, and source-record paths are in [the primary-attempt CSV](evidence/broad-eval-primary-attempts.csv). Blank token cells mean unavailable, not zero. Detailed pairwise outcomes and provenance are in [the cross-phase report](../runs/broad-eval/cross-phase/cross-phase-comparison.md) and its JSON companion. Its replication tables retain raw accounting evidence and must be read with their execution warning.

## What was measured

All arms used Codex CLI with `gpt-6-luna`, `max` reasoning, a 240-second agent limit, disabled login shells, identical task-specific native environments, and fresh agent and independent-grader trees at the exact historical source commit. Contextfish arms received an initial pack capped at 2,000 tokens and retained normal repository search tools afterward. This evaluates **initial context seeding**; it does not evaluate a dynamic Contextfish replacement for the agent's full conversation/context lifecycle.

Total model tokens are input plus output. Cached input is a subset of input and is never added twice. Uncached input is reported separately. These are token measurements, not measured dollars. Ordinary and spans each timed out on `sympy__sympy-13043` without a `turn.completed` usage event; all other primary attempts have usage. The ephemeral CLI produced no recoverable cumulative total for either timeout. Both failures stay in the 29-task solve denominator; their unavailable tokens prevent a complete all-29 token-total comparison.

Benchmark elapsed starts before checkout/setup and ends after independent grading. It is not pure product latency. Median measured pack construction was 26.1 seconds for structure, 53.7 for focus, 26.6 for spans, and 34.9 for neural. That timer excludes tokenizer initialization and import startup. Summed agent-process time alone changed by +2.4%, +10.2%, +10.4%, and −4.5%, respectively; preparation and grading account for additional elapsed time. Concurrent jobs and archival I/O also affect timing, so these elapsed differences are exploratory.

These are **native adaptations using official regression tests, not official SWE-bench harness results**. The fixed roster contained 30 issues; Sphinx 10451 was ineligible before model trials because its supplied pass-to-pass selectors were malformed and ran zero tests. It was not replaced. All three repositories are Python projects, and single attempts on 29 issues do not establish general solve-rate equivalence or performance across languages and agents.

## Research outcomes

The span proposal favors affordable implementation bodies and trusted reference relations over cheap signatures. Its generated development screen recovered one additional requirement in one case, increased selected context, and did not predict improved real-agent outcomes here.

The neural proposal is a pinned StaQC MiniLM code reranker combined with structure and lexical scores. It failed the generated development admission screen and was registered as a negative control across the complete roster. Its modest token reduction here does not compensate for two fewer solved issues and greater benchmark elapsed time. It has not been promoted to a default.

The history-based proposal safely abstains without matching prior task trajectories, so it was excluded from cold-start trials. The earlier Jina embedding probe also failed its generated screen. Proposal code, provenance, development tests, and rejected results remain in [the evaluator experiments](../experiments/evaluators-v3/) and [proposal audits](../bench/broad_eval/proposal-audit/). No scorer weights or source algorithms were tuned against these natural-task outcomes.

The evidence favors improving and validating the usefulness evaluator before investing in deeper chess-style bundle search. A more optimized search engine cannot make a weak usefulness signal reliable. These results also do not justify a whole Rust/C rewrite: preparation hotspots deserve profiling, while a faster implementation would still need to demonstrate coding-quality gains.

## Comparability and operational limitations

**One cross-phase prompt differs.** Actual Phase A Sphinx 10325 used the ready03 runtime hint; Phase B used a later hint. Source, interpreter, and grader match, but the prompt/query and retrieval pool differ: 114/128 candidate IDs are shared. Its original Phase A triad remains internally comparable. Keep the task in primary totals and treat its A-to-B comparison as exploratory. Phase C v3 copied the actual A hint before launch.

**Pool metadata is not fully deterministic.** All 116 reconstructed A/B pack hashes match their recorded originals. Of 58 structure-to-experimental pairs, only four original pool fingerprints are exactly equal; 56 have matching IDs and match after diagnostic symbol sorting, while the other two are Sphinx 10325. The neural serializer's document strings differ for 101 of 3,698 common candidates across 22/29 pairs. The audit did not test tokenizer truncation or score effects. Diagnostic sorting was never applied to experiment inputs and does not prove equivalent neural inputs. See the [terminal pool audit](../bench/broad_eval/proposal-audit/pool-consistency.md).

**Replication failed operationally.** All 30 Phase C processes ended with a usage-limit error and no final token total. Three produced partial patches that passed grading before the process failed; those passes are preserved without being presented as clean completed replications. The dispatcher continued its queued jobs after quota failure instead of implementing the registered stop-on-model-unavailability intention. This is a protocol deviation. No replacement or outcome-selected reruns were launched; the campaign remains at 175/180 attempts. The final audit was also delayed beyond the approximately 07:31 UTC target by the same account limit.

**Reproducibility and timing have limits.** Source/configuration hashes and current package inventories are preserved, but complete native prelaunch dependency locks were not captured. Recorded inventories cannot retroactively prove every dependency stayed unchanged. Task workers shared machine load and compaction I/O. Dispatcher timestamps have unmeasured observation lag: their nominal over-four overlap clusters are under 19 ms, so retained logs establish neither an actual cap violation nor a strict global maximum of four. Controller-reported invocations are labeled separately; Sphinx's actual worker argument was not retained. See the [operational timing audit](../bench/broad_eval/operational-timing-audit.md).

## Preserved evidence and reproduction

The [protocol](../bench/broad_eval/PROTOCOL.md), amendments, frozen plans, dataset exports, source archives, grader wrappers, runner configurations, prompts, packs, logs, opaque agent patches, and native grading evidence remain on disk. The [final artifact manifest](../bench/broad_eval/final_artifact_manifest.json) covers all 175 arms and distinguishes unavailable usage. The [archive verification](../bench/broad_eval/archive-verification-final.json) validates all 28 compacted ordinary working-copy bundles. Archived trees can be restored with the companion manifests' commands.

The [terminal grading and provenance audit](../bench/broad_eval/archive/terminal-175-20261014T142156Z/terminal-audit.json) independently reconciles all 175 grading outputs: 87 pass and 88 native test failures, with no setup/incomplete classifications. These include the three quota-interrupted partial-patch passes. Its archive preserves native grader logs, selector evidence, baseline controls, current environment inventories, and file hashes. The [archive index](../bench/broad_eval/archive/terminal-audit-index.json) identifies superseded audit-script development snapshots. The [completion checklist](../bench/broad_eval/completion-audit.md) records the final evidence and protocol deviations.

Sphinx's wrapper retains selector counts rather than individual passing node IDs. SymPy's exact selector/path identities and wrapper execution totals match; 13 console outcome-line parser discrepancies remain recorded alongside that evidence. These are limits of the retained grading evidence, not grounds for silently discarding failed trials.

Rebuild the primary accounting with:

```sh
uv run --extra dev --extra chess python bench/broad_eval/summarize.py runs/broad-eval/phase-a bench/broad_eval/phase-a-plan.json
uv run --extra dev --extra chess python bench/broad_eval/summarize.py runs/broad-eval/phase-b bench/broad_eval/phase-b-plan.json
uv run --extra dev --extra chess python -m bench.broad_eval.compare_phases --pool-consistency-audit bench/broad_eval/proposal-audit/pool-consistency.final-ab-20261014T0606Z.json
```

Supplying the registered C-v3 root/plan additionally reproduces the quota-affected replication accounting. It does not make those attempts valid clean replications. The practical recommendation from this campaign is to keep ordinary agent search as the reference workflow and treat the current Contextfish evaluators as research prototypes.
