# Frozen source-relevance logistic evaluator benchmark

Protocol fixed 2026-10-15 before inspecting the new agent outcomes.

**Scope correction:** this benchmark tests the later logistic source-relevance
artifact only. It does **not** test the neural checkpoints trained on Vista in
job 1073730. Those models do exist: see
[the neural training results](VISTA_TEXT_TRAINING_PLAN.md). The selected neural
checkpoint is `dense-d32-s31.pt`, a next-source-choice model with a different
22-feature input protocol and an OTHER action. The failed agent-efficiency
result below must not be presented as a result for that neural model, or as
evidence that no neural evaluator was trained. The earlier user-facing statement
that a neural evaluator remained untested omitted its completed offline test;
its real coding-agent intervention benchmark remains missing.

**Verdict:** this frozen trained evaluator did not improve efficiency in either
host's completed development benchmark. All policies passed all four issues,
but the trained arm used more model calls, more total tokens, and more agent
time than control on both hosts. Its relevance ranking also trailed fixed BM25F.
These are 24 attempts on the same four reused tasks, not 24 independent issues
or proof of general inferiority. No model or threshold was retuned after seeing
the results.

## What is being benchmarked

The frozen `logistic-relevance-0.1` source scorer, with 41 deterministic source,
task and lexical features. Artifact SHA-256:
`d58d3f12723327c1ebffaf412441b7b82ea88db083e708aba2bc32ac9c69a65b`.
This is the trained model, not the deterministic search-intent baseline from the
previous screen. No parameters, thresholds or test split are retuned here.

The model learns retrieval relevance, not causal utility or snippet interactions.
Its current integration is the experimental OpenCode post-search adapter; the
main `contextfish pack` CLI does not load this joblib artifact.

## Ranking reproduction

Recompute features and predictions on the 73 frozen test queries from Sphinx
and scikit-learn. Verify features equal their original frozen arrays. Compare
with plain BM25 and fixed BM25F (body + 2×path + 2×header), using the same
constructed candidate pools. This is reproduction of an already inspected test
set, not new independent evidence or unrestricted repository search.

| Method | Relevant first | MRR | nDCG@5 |
|---|---:|---:|---:|
| Plain BM25 | 90.41% | 0.9366 | 0.9455 |
| BM25F | 98.63% | 0.9890 | 0.9893 |
| Trained evaluator | 97.26% | 0.9840 | 0.9791 |

Trained-minus-BM25F nDCG@5 is −0.01024, query-bootstrap 95% interval
[−0.02438, +0.00091], conditional on these two test repositories.
The measured per-query median is 4.67 ms for feature generation and 0.074 ms for
model prediction. It excludes retrieval, parsing, tokenizer initialization,
model loading, delivery, and hosted-agent work.

Evidence: `runs/teacher-training/trained-benchmark-ranking-v1/` includes full
rankings with evaluation labels separated from feature inputs.

## Real coding-agent benchmark

Use native `opencode/muse-spark-1.3-contributor-free` through pinned OpenCode
2.0.29. Four real development tasks across three repositories:

- more-itertools-1304: lazy chunk-size boundary behavior.
- Requests-2148: transport exception translation during response-body reading.
- Requests-1963: method preservation across a redirect chain.
- pytest-11143: assertion rewriting after a numeric first expression.

All are reused project development issues. The model trained on Requests and
pytest repositories, so this is not a repository-held-out agent comparison.
The selected exact issue IDs are checked against the frozen model dataset.
Requests-2317 was excluded before running this benchmark because its exact
issue appears in the training partition. Code/semantic overlap for the chosen
issues is not ruled out.

Each host runs one attempt per task/policy: 12 attempts per host. Local and
Vista runs are kept separate, because their system prompts and runtimes differ.
They are full-task comparisons, not identical checkpoint forks. A task can take
a different search path in each run, or make no search at all.

Policies are ordinary search (instrumented control), fixed BM25F source
expansion, and the trained evaluator. Both expansion policies share the same
live candidate generator, original-source rendering, visible-evidence checks,
query-specificity gate, 1,500-token cl100k delivery budget and two-span cap.
The trained classifier's frozen admission threshold remains 0.5; it is a
relevance threshold, not a calibrated causal gate. Selection sees issue prose
without execution-environment boilerplate. The full agent prompt is unchanged.
Control computes a shadow BM25F choice but delivers nothing.

Use archived source without reference patches, isolated disposable worktrees,
240 seconds per agent attempt, and independent grading with protected test
paths reset. Every unpatched task must first fail its grader for the intended
regression. The pytest source archive's missing generated `_version.py` receives
the same documented cache-tag-only build shim before every policy snapshot.
Provider failures halt collection; no automatic retry or model fallback.

Record solves/all attempts, all provider token components (cached input,
uncached input, output and included reasoning), calls, elapsed time, actual
insertions, reranks, later reads and source hashes. Unknown usage is never zero.
An abstaining or never-invoked selector remains in the all-attempt denominator.
Do not attribute natural cost variation in a no-insertion run to context gains.
Provider pricing stays symbolic; this free model's tokens are not a measured
dollar bill. Report raw token totals and caching separately.

Local evidence: `runs/teacher-training/trained-benchmark-agents-local-v1/`.
Vista job: 1074989, source archive SHA-256
`85a4abf5b34a97f66c0e3569bd4ad2301d61ed4719ddd3a7823864292525534b`.
This small study
can describe current behavior and gross regressions; it cannot prove tight
correctness parity or general efficiency gains.

## Agent results: local

All 12 attempts completed, passed independent grading, and passed independent
provider/session/payload reconciliation. No timeout, provider error, or missing
usage occurred. The actual trained artifact and selector version were verified
in the delivered student selections.

| Policy | Passing patches | Model calls | Total input + output | Uncached input | Cached input | Output | Agent seconds | Insertions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Control | 4/4 | 78 | 3,177,933 | 272,657 | 2,877,166 | 28,110 | 314.51 | 0/4 |
| BM25F | 4/4 | 70 | 3,392,317 | 322,964 | 3,042,278 | 27,075 | 397.37 | 3/4 |
| Trained evaluator | 4/4 | 81 | 3,215,575 | 647,017 | 2,539,841 | 28,717 | 338.57 | 3/4 |

Relative to control, the trained evaluator used **3.8% more calls, 1.2% more
total tokens, and 7.6% more agent time**. Its uncached input increased 137.3%.
Relative to BM25F it used 5.2% fewer raw tokens, but 100.3% more uncached input
and 15.7% more calls. The lower raw total is not evidence of lower provider cost.
Agent seconds include in-loop selection and session export, but exclude
one-time runner/model startup, setup, independent grading, and fixed engineering
costs. Control includes shadow selection overhead. Wall time reflects provider
and tool variation, rather than an isolated scorer speed measurement.

For arbitrary nonnegative prices per uncached input, cached input, and output
token (`pu`, `pc`, `po`), the trained-minus-control provider-cost difference is:

`374360*pu - 337325*pc + 607*po`.

If uncached input costs at least as much as cached input, this local run cannot
be a provider-token cost saving. This is a sensitivity statement, not an actual
price assumption or measured bill for Muse Spark. Included reasoning tokens
are already in output and must not be charged twice.

| Issue | Control calls | BM25F calls | Trained calls | Trained delivery |
|---|---:|---:|---:|---|
| more-itertools-1304 | 13 | 15 | 13 | `chunked`, rather than the target `ichunked` |
| Requests-2148 | 18 | 21 | 16 | None; no native search in this arm |
| Requests-1963 | 27 | 17 | 27 | Correct `resolve_redirects` implementation |
| pytest-11143 | 20 | 17 | 25 | `AssertionRewriter.run` |

All three trained-delivery attempts subsequently made a native read overlapping
the delivered source before their first native edit/write. These are syntactic
range checks, not proof that every read was unnecessary. The iterator model
assigned `chunked` 0.8623 and the actual target `ichunked` 0.4842, below the frozen
0.5 threshold. The redirect case shows that selecting the correct implementation
alone does not establish that agent work disappears. Requests-2148 delivered no
context in any local arm; its cost differences cannot be attributed to delivery.

Machine-readable aggregates, actual rankings and source ranges, read-overlap
diagnostics, and independent re-audits are retained alongside the raw attempts:
`benchmark.json`, `ranking-examples.json`, `analysis.json`, and
`independent-reaudit.json` in the local evidence directory.

## Agent results: Vista repeat

Slurm job **1074989 completed with exit 0**, elapsed 18:37. GG allocated the
whole 144-CPU node; the experiment was constrained by hosted-agent turns rather
than local model training. Remote and local source versions are frozen in the
source archive above. The 12 remote attempts all completed, passed grading, and
passed a fresh independent audit after retrieval. There were no timeouts,
provider errors, or missing usage.

| Policy | Passing patches | Model calls | Total input + output | Uncached input | Cached input | Output | Agent seconds | Insertions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Control | 4/4 | 85 | 1,880,063 | 203,562 | 1,644,421 | 32,080 | 313.44 | 0/4 |
| BM25F | 4/4 | 70 | 1,930,467 | 250,108 | 1,652,725 | 27,634 | 352.97 | 3/4 |
| Trained evaluator | 4/4 | 93 | 2,698,917 | 234,207 | 2,433,293 | 31,417 | 333.78 | 4/4 |

Relative to control, the trained evaluator used **9.4% more calls, 43.6% more
total tokens, and 6.5% more agent time**. Uncached input increased 15.1%, cached
input increased 48.0%, and output decreased 2.1%. Its symbolic provider-cost
difference is `30645*pu + 788872*pc - 663*po`; actual Muse Spark prices are not
assumed. Relative to BM25F, trained selection used 32.9% more calls and 39.8%
more total tokens, while taking 5.4% less agent time. This again shows why neither
calls nor raw token totals alone establish the full economic result.

| Issue | Control calls | BM25F calls | Trained calls | Trained delivery |
|---|---:|---:|---:|---|
| more-itertools-1304 | 17 | 14 | 14 | `chunked` and target `ichunked` |
| Requests-2148 | 21 | 17 | 22 | Vendored urllib3 exception range and `create_connection` |
| Requests-1963 | 24 | 23 | 32 | Correct `resolve_redirects` implementation |
| pytest-11143 | 23 | 16 | 25 | `AssertionRewritingHook.exec_module` |

The iterator and redirect student arms reread overlapping delivered code before
their first native edit/write. The exception and pytest student arms had no
later native-read overlap with their attached ranges. Neither observation alone
establishes comprehension, relevance, or avoided causal work; the complete
outcomes above remain the policy comparison. Native reads are only one tool:
shell commands can also inspect source.

Retrieved evidence: `runs/teacher-training/student-agents-1074989/`, including
`benchmark.json`, `ranking-examples.json`, `analysis.json`, and
`independent-reaudit.json`. The transferred raw evidence archive contains 706
files / 93,643,403 uncompressed bytes. Its SHA-256 is
`83a3dcfb038a3bc496683882d8c51a8de44ea1400c02da700c227cd8e7ed6005`;
hash, member paths/types, and size were validated before extraction.

## Interpretation

This is a negative result for the current frozen relevance classifier and
delivery policy. High offline relevance accuracy did not translate into saved
agent work. BM25F used fewer calls than control on both hosts, but more total
tokens and more agent time, so it also has no demonstrated overall efficiency
win here. Equal 4/4 pass counts are useful regression checks, not established
correctness parity.

The comparison does not isolate whether the limiting factor is candidate
generation, relevance scoring, threshold calibration, delivery timing,
representation, or the continuation agent's response. Different full-task
trajectories, known development issues, only four distinct tasks, and observed
cache variation limit causal and generalization claims. No significance claim
is made. Keep the current model experimental; this benchmark does not justify
deployment or a larger training campaign on its own. A stronger follow-up would
use untouched tasks and matched post-search forks to isolate actual avoided
work, with scorer and rendering controls held fixed.

## Reproduction

```sh
PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  runs/teacher-lab/venv/bin/python -m bench.teacher_lab.agent_pilot \
  --project runs/teacher-training \
  --artifact runs/teacher-training/local-fit-v1/models/logistic-relevance-0.1.joblib \
  --artifact-sha256 d58d3f12723327c1ebffaf412441b7b82ea88db083e708aba2bc32ac9c69a65b \
  --output runs/teacher-training/NEW-UNUSED-OUTPUT \
  --model opencode/muse-spark-1.3-contributor-free \
  --query-gated --issue-only \
  --tasks more-itertools-1304 psf__requests-2148 psf__requests-1963 pytest-dev__pytest-11143 \
  --policies control bm25f student
```
