# Evaluator research and experiment loop

Started 2026-10-13 22:48:42 UTC. User authorized research, implementation, evaluator teams and actual coding-agent testing, with a stopping condition of **diminishing returns**. The coordinator sets a three-hour ceiling, ending by 2026-10-14 01:48:42 UTC, and a ceiling of 64 new coding-agent attempts. These are operational bounds, not a promise to spend the entire allowance.

## Objective and controls

Find a context evaluator that helps an agent solve tasks with fewer total provider tokens while preserving correctness, including evaluation/packing overhead. Preserve meaningful chess transposition as the larger objective. Evidence recall alone does not establish coding efficiency. All source must remain original and verifiable; budgets, pins and overlap constraints remain enforced externally.

First-round teams own BM25F retrieval scoring, source completeness and literal anchoring, dependency/coverage bundle scoring, and a small calibrated ranker. A separate worker owns fresh evidence specifications and an additional native Requests grading task. Another worker investigates conditional dependency risk in chess encoding. Root integrates and runs comparisons. No worker changes a shared integration module.

The first phase freezes the baseline candidate pool. Evaluators receive exact rendered candidate costs and may alter values, concept coverage, explanatory reasons and bounded source relationships. They cannot change source bytes, IDs, paths/spans, hashes, costs, mandatory status or overlap conflicts. A new `candidate_pool_sha256` proves these properties across evaluators. The existing `candidate_problem_sha256` includes ratings and relationships, so it is expected to differ between evaluator treatments; it must still match across selectors using the same evaluator.

Default behavior stays `--evaluator baseline` and `--selector greedy`. New candidates are opt-in until evidence earns a change. Prior frozen experiments stay intact under `docs/evidence/chess-mapping/` and `docs/evidence/repeated-eval/`.

## Sequence

1. Research primary sources and build four inexpensive source/task evaluators. Record provenance, calibration data and parameters; preserve failures.
2. Run source-evidence screening on existing development cases and new training/development cases. Validate exact full rendered budgets, source hashes, immutable pools, error behavior and evaluator timing. Compare greedy, beam and bounded actual Stockfish controls.
3. Freeze implementation and shortlist before revealing independent generated confirmation cases. Label synthetic confirmation clearly; no claims of real held-out generalization.
4. Run matched actual coding agents on the two existing development issues and one newly preflighted issue where eligible. Include ordinary search, baseline context and promising evaluator treatments, with rotated arm order and repeat attempts. Preserve all usage, failures and missing observations. Keep graders outside agent checkouts and restore protected tests/configuration in fresh grading trees.
5. Diagnose results. Permit a second frozen iteration using only development feedback, then evaluate fresh confirmation evidence and repeat coding checks where useful. If a candidate pool bottleneck dominates, test that as a separately labeled retrieval treatment rather than disguising it as a scorer improvement.
6. Stop and report a defensible best measured candidate, an inconclusive comparison, or the concrete external prerequisite that prevents further progress.

## Stopping rule

Stop early for diminishing returns after two successive frozen iterations fail to produce a credible improvement worth a further test: unchanged or worse independent evidence, failure to preserve coding success, or coding token gains that do not repeat or are offset by overhead. A positive source-evidence result warrants coding validation, not an efficiency claim. A single noisy agent trajectory cannot establish a best evaluator.

If a benefit is promising but uncertainty remains, spend the remaining bounded attempts on replication rather than adding more evaluator features. Stop at the three-hour or 64-attempt bound and state any remaining work explicitly. Missing credentials, unsupported model access, native environment incompatibilities and absent official harnesses are recorded as external prerequisites; they must not be labeled successes. Docker remains unavailable, so native grading is not official SWE-bench scoring or container isolation.

No price schedule is configured. Total tokens include cached input and output; cached input is not double-counted. Record uncached input separately and make no dollar-cost claims. Evaluator CPU time and complete attempt elapsed time are recorded. None of the current local source scorers makes provider calls at inference.

## Run ledger

- Initial reference: literal captures v1, pipeline `f74f3c061dd6113b188b6309bc1e494f02552cf89c93266fd026dbff5d11891f`; all 16 agent attempts passed, Stockfish used 19.8%/23.8% more total tokens than baseline greedy on the two issues.
- Integration in progress: fixed-pool evaluator interface, CLI option, evaluator/selector benchmark arms, evaluator timing and immutable-pool fingerprints.
- Results and decisions will be appended after each frozen batch, separately from earlier measurements.

### Round 1 freeze and native plan

Full Python suite: 138 passed. Freeze implementation `5abbabb51613c8411bc271410b00b692e63a61529aceebc2bb69936ad1c85d5f`; all five evaluator treatments predeclared for both generated splits. The pre-freeze development screen is exploratory because structure fixes were ongoing. Formal development and confirmation each completed 150 packs, zero errors and 12 identical source pools across arms.

Generated confirmation macro weighted evidence recall, greedy: baseline 0.569; BM25 0.652; structure 0.686; graph 0.486; calibrated 0.488. These generated cases share archetypes with development and are not real heldout repositories. Structure and BM25 advance to native coding validation. All negative scorer results remain recorded.

Before native outcomes, choose a common 2,000-token pack budget, four arms (ordinary, greedy, greedy-bm25, greedy-structure), three native development issues and two repeats: 24 new attempts. Model GPT-6-Luna/max, 120s agent and 90s grader bounds. Compare within this batch, not directly against prior 8,000-token experiments. See `runs/evaluator-loop/round1-coding-plan.json`.

### Round 1 replicated coding results

All 48 attempts passed the independent native graders, with four repeats per arm/task and balanced arm positions. All usage is present. Frozen implementation validation succeeded before source release. Total provider tokens: ordinary 3,859,132; greedy 3,019,274; BM25 greedy 2,837,717; structure greedy 2,796,406. Versus greedy, BM25 is -6.0% and structure -7.4%; structure regressed +7.3% on the redirect-chain task, while improving the other two. Three development issues are not generalization evidence or a success-rate noninferiority study. Aggregate savings do not establish a best scorer for every task.

A further source audit found ichunked missing from the 128-candidate pool, while two affordable Requests implementation bodies were present but lost to cheap generic snippets. Score boosts to the 1,000 ceiling and signature caps alone failed to select those bodies. Next hypothesis: global BM25 candidate generation with rare source definition anchors plus conservative precision-focused utility; it is a separate retrieval-and-scoring treatment. Prototype source probes use task/source inputs only. Fresh round-two generated development and confirmation specifications were separately authored before this treatment is frozen.

The isolated pretrained Jina code embedding probe performed worse than BM25 on generated development evidence and added preprocessing overhead; it is not admitted. The missing-import chess guard creates the predicted actual Stockfish tactic, but the 96 source-pack arms changed few selections and included evidence loss. It remains experimental and is not advanced to coding validation in this loop.

### Quota interruption and user-directed resume

The first 48 coding attempts and export-003 finished before a provider usage limit interrupted evaluator teams at about 23:32 UTC. No coding outcome is relabeled as a failure because of this interruption. The user explicitly requested continuation at 2026-10-14 03:56 UTC. Resume the remaining active-work allowance (about 2h15m), retaining the 64-new-attempt ceiling: 48 completed and at most 16 remaining. The idle quota gap is excluded from active research time; the resumed active-work ceiling is approximately 06:12 UTC. The original absolute deadline elapsed during the interruption and this user-directed continuation renews the remaining work window.

Export-003 was independently re-audited after resume: all 48 attempts, usage, raw/result projections, 659 checksums and frozen source archive match; no worktrees copied. Source release for round two happened only after that audit.

### Round 2 final freeze and source confirmation

Cross-review fixed assignment-substring matches, assignment anchors in negated/stale clauses, globally preserved excluded names, and relationship endpoint substring metrics. Final Python suite: 169 passed. The final implementation/harness fingerprint is `8e5141ab4daea578eb97384104695308766135c10f5a63d090474da4f0685ab7`; both fresh six-case generated splits ran 72 packs with zero errors and 12 fixed source pools (two policies by six tasks).

Fresh generated confirmation, greedy weighted macro evidence recall: default baseline 0.5042; fixed-pool structure 0.8375; global BM25 + structure 0.9000; global BM25 + focus 0.9000. Global focus used 1,632 total context tokens across six cases versus global structure's 1,698 (-3.9%), but more than fixed-pool structure's 1,510. Focus reduced declared decoy captures only from 8/8 to 7/8; this remains a weak distractor filter. Beam reached 1.000 recall with global retrieval, using 4,263 tokens for focus. These generated source results do not establish actual coding utility.

The registered final native stage compares `greedy-structure` with `greedy-focus-global`, holding the 2,000-token budget and greedy selector fixed. Three earlier development issues receive two repeats; two additional independent native adaptations receive one repeat with opposite first-arm order. Sixteen new attempts bring the loop to its 64-attempt operational bound. Plans and config hashes were recorded before outcomes; all errors, failures and usage gaps will remain in the report. The treatment changes retrieval and scoring together, so the native result cannot isolate their causal contributions.

### Final native results and stop

All final 16 attempts completed and passed native independent grading; all usage is present. The complete loop has 64 new attempts, all passing. In the final comparison, structure used 1,933,128 total provider tokens and global focus 1,948,775 (+0.81%). Uncached input fell from 266,032 to 204,049 (-23.3%), but no prices were supplied and total-token savings were not demonstrated. All three familiar issues improved in aggregate; the two single-repeat additions regressed +139.9% and +23.0%. Four of eight matched pairs improved. Median full attempt time rose from 53.11 to 56.14 seconds, with median packing time 1.41 to 2.26 seconds.

Stop at the registered 64-attempt bound and end hand-tuning on these fixtures. This is a practical diminishing-return judgment for the current approach, not a claim of a globally optimal evaluator. Defaults remain unchanged; global focus is experimental. The next evidence needed is a diverse preregistered heldout coding evaluation and context interventions that label actual marginal coding utility. See `docs/EVALUATOR_LOOP_REPORT.md` for the complete results, negative probes, provenance and limitations.
