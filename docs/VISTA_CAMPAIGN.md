# Vista sustained experiment campaign

The campaign reserves one 144-core GG node for a maximum of two hours under
allocation IRI25015. Persistent files remain in `~/psv/contextfish`; temporary
source trees, task runtimes and worker state are node-local.

The planned agent study contains 96 attempts: eight previously used tasks,
three policies (ordinary search, lexical attachments, conservative exact-name
anchor plus local callee attachments), and four replications. Concurrency ramps
2 → 4 → 8 → 16 only after the preceding wave passes integrity and provider
checks. There are no automatic retries or model fallbacks. Independent grading
restores original tests and configuration in a separate source tree. Timeouts
and partial usage remain visible rather than being dropped.

In parallel, up to 112 CPU processes extract deduplicated static source features
and fit a 96-setting linear-ranker grid on the 12 generated development fixtures
with archetype-held-out folds. This is an offline sensitivity study. It does not
train causal utility, provide independent confirmation, or deploy weights.

Local contract verification: 22 checks passed. Source bundles include pinned
file hashes and no local credentials, upstream implementation patches, Git
history, sealed fixtures, old working trees or Mac binaries.

The first job, 1072976, halted during native preflight before any provider calls.
More-itertools uses Python match/case and needs the Python 3.11 runtime; the
historical Requests/Django/pytest tasks use Python 3.9. The initial infrastructure
classifier also incorrectly classified pytest's intended numeric-expression
collection regression as an environment error. Both issues were corrected and
covered by checks; the failed evidence and source revision remain preserved.

Use the current job's `results/campaign-JOBID/summary.json`, `waves.jsonl`,
`resources.jsonl`, `offline/summary.json` and `attempts/*/outcome.json` for status.
Do not compare incomplete-case token totals as if they established an all-task
cost improvement. Repeated attempts are nested within eight tasks, not 96
independent tasks. These results cannot establish correctness parity or fresh
repository generalization.

The job continues if SSH disconnects. It releases the node when useful work
finishes, or halts on provider/integrity/environment failures or storage bounds.
