# Additional broad native agent evaluation

Registered 2026-10-14 04:40 UTC, before any new coding-agent attempt.

This campaign follows the completed 64-attempt evaluator loop. Counts and
results from that development loop are separate. The user explicitly requested
more testing and research teams building better evaluators, and reiterated
that evaluation must use real agents.

## Scope and stopping rule

Target all 30 repository-disjoint held-out issues already frozen in
`bench/manifests/pilot.issue-only.json`: ten each in Django, SymPy, and Sphinx.
No substitution based on treatment outcomes. Record every task's environment
eligibility, including failures. These are native adaptations using official
regression tests; they are **not official SWE-bench harness results**.

Pre-launch clarification: baseline regressions may fail by assertion or by a
genuine exception in the code under test matching the reported bug. Import,
collection, and environment/setup errors do not qualify. All requested
pass-to-pass labels must pass without skips; all requested fail-to-pass labels
must pass after the agent's fix. Preserve baseline exception classifications.

End launches by 2026-10-14 07:20 UTC and finish/audit by approximately 07:31 UTC.
Cap this additional campaign at 180 coding-agent attempts. Stop earlier if
model usage becomes unavailable, infrastructure cannot yield valid tests, or
all planned comparisons are complete. Do not repeatedly tune against outcomes.

## Phase A: frozen current methods

For every eligible issue, one attempt per arm:

* `ordinary`: normal agent repository exploration, no initial Contextfish pack.
* `greedy-structure`: baseline retrieval and the current structure evaluator.
* `greedy-focus-global`: global BM25 retrieval and the current focus evaluator.

Use Codex CLI, `gpt-6-luna`, reasoning `max`, 2,000-token initial pack budget,
240-second agent wall limit, and identical task-specific native environments
for all arms and independent graders. No enforceable model token/turn cap is
claimed. Keep the task prompt and privileges identical apart from initial
context. Rotate arm order by the issue's original position in the 30-task
round-robin roster. Up to four independent tasks may run concurrently.
Set `allow_login_shell=false` uniformly so shell startup does not replace the
pinned interpreter paths. Include a common per-task absolute Python runtime
hint; do not disclose grader-only test labels in that hint.

Freeze and hash package sources after the environment propagation and Cargo
fingerprint fixes, before launches. No evaluator/source changes during Phase A.
Every attempt starts from the exact source commit in a fresh one-commit agent
repository, without upstream history. Grade its patch in another fresh tree,
restore protected upstream tests/configuration, then apply grader-only official
test patches. Official solution patches must never be read or used.

## Phase B: new evaluators

Research teams work only on the old development traces and explicitly labeled
generated development fixtures. They must not access this campaign's issue
roster, grading data, or outcomes. Each proposal must freeze code, provenance,
adversarial contract tests, development quality, and latency before admission.

Admit at most two distinct runnable cold-start proposals, ordered by generated
development evidence: higher positive evidence recall subject to no increased
explicit-decoy selection, then lower runtime. Do not admit proposals that
require unavailable task-specific prior trajectories or that silently mutate
the source candidate pool. Preserve rejected proposals and negative results.

Evaluate admitted proposals on the same complete eligible roster, one attempt
each; freeze/hash the experimental adapter separately. Keep sources, model,
native environment, task, initial budget, and agent limits identical. Phase A
outcomes must not determine scorer weights or admission. Cross-phase comparisons
are exploratory and may be affected by time/provider variability.

If time remains after completing these comparisons, replicate all three
Phase A arms once on the first ten eligible issues in original roster order,
with the arm-order rotation advanced by one. This is fixed by roster order,
not by favorable or unfavorable outcomes.

## Measurement and reporting

Primary measures are independent regression pass rate and all-attempt total
model tokens, including failed attempts and available usage from timeouts.
Also report input, cached input (a subset of input), uncached input, output,
elapsed agent time, context construction time, and task/repository breakdowns.
Never add cached input to input again. Flag unavailable usage rather than
counting it as zero. Preserve raw logs, prompts, selected packs, patches, grade
stdout/stderr, source trees/hashes, task/config hashes, and environment versions.

Show paired issue comparisons, including solved-by-one-arm cases. Any
both-solved-only token comparison is secondary and labeled conditional.
Single attempts per task do not establish general solve-rate equivalence or
stable per-task savings. Distinguish model tokens from measured dollars and
pack tokens from total agent consumption. Do not claim gains before grading
and independent usage/provenance checks.
