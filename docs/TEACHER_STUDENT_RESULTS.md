# Source evaluator training and agent mechanism screen

Follow-up: [search-intent repair and Muse Spark screen](SEARCH_INTENT_REPAIR.md).
That repair leaves the frozen learned model and held-out ranking results below
unchanged; it does not establish that the evaluator is finished.

2026-10-15. Research artifacts are under `runs/teacher-training/` locally and
`~/run_ext_mega/contextfish/results/` on Vista.

## Verdict so far

A small source relevance evaluator is trained, serialized, and integrated at
the real OpenCode search-output boundary. It has **not beaten fixed BM25F** on
the repository-held-out ranking test. It is not a trained evaluator of causal
context utility or snippet combinations. No default selector was changed.
The completed agent screen did not establish an efficiency gain. Its timeout
rate prevents a trustworthy total-cost estimate. Broad-search admission was
repaired after a concrete bad selection, without changing the held-out model.

## Actual data generation

Vista GPU job **1073926** completed with exit code zero. Qwen3.5-9B with the
released CICL LoRA produced 311 unique checkpoint judgments and 6,840 unique
public-corpus judgments. There were two public response-parse failures, 15
public input-length exclusions, and no checkpoint parse failures. Resume records
were verified rather than counted twice.

Across both sets the stored prompts total **8,914,309 input tokens** and
**917,505 generated non-padding tokens**. These are local model token counts,
not hosted-agent usage or independent utility observations. Generation used
BF16 on GH200; earlier samples showed 81–100% GPU utilization. The public
generation manifest reports 4,120 seconds, including model loading and resumed
records. This is not a measured training speedup or whole-job utilization.

Base revision: `c202236235762e1c871ad0ccb60c8ee5ba337b9a`.
Adapter revision: `f9c9ecf6c114a368fc89c6a56ba2b631177a282d`.

Teacher judgments, public relevance labels, and real intervention outcomes stay
separate. The teacher's prompt does not encode already visible agent context.
Its predicted outcome uplift is a weak label, not an observed causal effect.

## Audit and frozen split

The training audit verifies prompt hashes, parsed raw responses, source hashes,
and candidate joins. Unknown/malformed judgments are excluded, not treated as
negative labels. IDs, positions, qrels, teacher responses, future patches and
grading outcomes are not input features. Candidate order is content-hash based;
the public benchmark's positive-first ordering cannot become a rank feature.

All 457 original benchmark tasks were mapped to repository identities using
only original issue text and instance/repository metadata. The mapping source
is SWE-bench Verified revision `c104f840cc67f8b6eec6f759ebc8b2693d585d4a`.
Solution patches and test patches were not used for this mapping.

After exclusions: **456 queries and 6,838 candidate rows**.

| Partition | Repositories | Queries | Candidate rows |
|---|---|---:|---:|
| Train | Nine repositories, including Django, Requests, pytest, matplotlib | 317 | 4,753 |
| Validation | SymPy | 66 | 990 |
| Test | Sphinx and scikit-learn | 73 | 1,095 |

No repository crosses these partitions. One validation repository and two test
repositories limit claims of broad transfer. The upstream teacher may have seen
this public benchmark during its own training. This is not a contamination-free
test of that teacher. The candidate sets are constructed relevance pools, not
an unrestricted repository retrieval challenge.

There are 1,327 unique exact source bodies across the repeated query/candidate
rows, with **zero exact body-hash collisions across partitions**. Repeated
candidates within a repository mean 6,838 rows are not independent observations.
Semantic duplicates and upstream pretraining contamination are unmeasured.

## Fitted models

The protocol fixes 41 cheap lexical/structural task-source features and 11
configurations before fitting: three ridge teacher-distillation models, four
logistic relevance models, and four shallow gradient-boosted regressors targeting
either teacher preference or relevance. Every query has equal training weight.
There are no learned token embeddings and no learned pair interactions.

Selection uses validation query-macro nDCG@5, then a fixed tie order. The winning
configuration is **logistic-relevance-0.1**: it learns benchmark relevance,
**not** the LoRA teacher's utility score. Testing the chosen model does not
establish that distillation is helpful. Test results were not used to retune it.

Local execution used eight independent workers: 3.94 seconds wall time for
audit, feature preparation, fitting and reporting, with 8.65 child CPU seconds. A
144-core allocation cannot usefully accelerate this tiny fit. The expensive
work was teacher inference and collecting defensible outcomes.

Artifact:
`runs/teacher-training/local-fit-v1/models/logistic-relevance-0.1.joblib`.
SHA-256: `d58d3f12723327c1ebffaf412441b7b82ea88db083e708aba2bc32ac9c69a65b`.
Only load this trusted, hash-verified artifact; the runtime also requires the
exact feature protocol. Measured median warm probability scoring for 15
candidates is **0.057 ms**, excluding source parsing, feature extraction,
tokenization and delivery. The original training JSON's 0.065 ms timed class
prediction; `probability-timing.json` records the corrected operation. The
training script now times probability scoring. Neither is end-to-end latency.

## Held-out ranking results

| Method | Relevant first | MRR | nDCG@5 | Budgeted positive recall proxy |
|---|---:|---:|---:|---:|
| Body-only BM25 | 90.41% | 0.9366 | 0.9455 | 0.7829 |
| Fixed BM25F: body + 2×path + 2×header | **98.63%** | 0.9890 | **0.9893** | **0.8514** |
| Direct 9B teacher | 100.00% | 1.0000 | 0.9968 | 0.8651 |
| Selected small student | 97.26% | 0.9840 | 0.9791 | 0.8343 |

Student-minus-BM25 nDCG@5: +0.0335, query-bootstrap 95% interval
[+0.0037, +0.0650]. Student-minus-BM25F: **−0.0102**, interval
[−0.0244, +0.0009]. These intervals condition on the two test repositories;
they do not establish repository-population transfer. The budget recall column
uses a token/framing proxy, unlike the exact retokenized runtime guard.

Two student top-hit failures are logged in `local-fit-v1/heldout-misses.json`.
Both select `utils/bump_version.py` on Sphinx tasks; BM25F avoids one of those
errors. This is useful failure analysis, not permission to tune on this test set.

The learned model's largest standardized coefficient is path BM25 (+1.54).
Other large coefficients include the document-path indicator (−1.25) and class
count (+1.03). Coefficients are saved in `linear-weights.json`; correlated
features make these unsuitable as causal importance scores. This learner has
mainly acquired statistical retrieval preferences, not program semantics.

## Real agent screen

The bounded protocol compares ordinary search, BM25F expansion, and student
expansion on two reused development issues, one continuation each: six attempts.
The model is explicitly `opencode/longcat-2.5-preview-free`, OpenCode 2.0.29;
there is no silent paid/model fallback. Each attempt has a 240-second limit.
This screen does **not** use Muse Spark or test cross-model transfer.

All policies retain ordinary search, editing and tests. Both selectors use the
same live Python AST span pool, at most two spans, exact source and line numbers,
overlap filtering and a 1,500-token cl100k framing budget. This tokenizer is a
delivery proxy, not the provider's billing tokenizer. There is no claim of
complete call-graph resolution or learned complementarity.

The intervention is at the first eligible grep/glob result; empty unsupported
searches defer. Student admission uses the frozen 0.5 relevance threshold, with
an empty option. It is not an outcome-calibrated admission gate. Full rankings,
scores, selected spans and source hashes are retained. Control computes a
shadow BM25F choice without delivering it, so it is an instrumented control.

Provider-boundary payloads, terminal usage, session exports and CLI events are
reconciled. Tests/configuration are restored before independent grading; the
unpatched source must first fail the grader. Timeouts and incomplete usage stay
censored/unknown. Policy order is prespecified and shuffled within each task.

These are **full-task policy runs, not identical checkpoint forks**. Two reused
issues cannot establish correctness parity, causal utility, or production
efficiency. Results are recorded in `local-agent-pilot-v2/summary.json`.
The first local setup attempt was aborted after detecting relative patch-path
ambiguity; its partial provider requests are preserved and excluded from outcome
claims. The restarted runner normalizes all evidence and patch paths.

The timeout audit initially handled Responses tool completions but not Chat
Completions cancellations. The repaired auditor verifies finished Chat tool IDs
against the final provider response. For an interrupted partial tool call it
requires the exact streamed ID/name, empty exported inputs, no execution time,
and an explicitly unexecuted aborted placeholder. Such attempts remain censored;
missing usage is unknown. Original failed audits/outcomes are retained before
reconciliation. Resume validates the frozen protocol and skips completed attempts.
The repair has 32 focused passing checks, including rejection of mismatched,
executed, and partially populated placeholders.

Read counts alone cannot prove eliminated model turns because tools can run in
parallel. The summary retains actual provider-request counts and read-span
overlaps separately. Exposure filtering is a line-content heuristic; it is not
a complete provenance-aware model of active context or compaction.

Vista job **1074874** started on GG node `i614-012`. A separate eight-worker
Slurm step inside that allocation reproduced the fit in 4.05 seconds, with the
same winner and all reported held-out metrics. The redundant queued fit job
1074859 was canceled after reproduction. Artifacts and reproduction checks are
in `vista-fit-v1/` locally and `results/student-training-1074874/` remotely.

The remote and local six-attempt agent screens run separately. Their system
prompts/runtimes and stochastic continuations can differ; do not pool them as
matched identical-checkpoint replicates. The batch owns its allocation and does
not depend on the laptop's SSH connection.

## Reproduction

Use the pinned scientific packages from `vista_train_student.sbatch`. To repeat
the audit/fit against the saved data, write to a new output directory:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  runs/teacher-lab/venv/bin/python -m bench.teacher_lab.train_student \
  --inputs runs/teacher-training/inputs \
  --repository-map runs/teacher-training/repository-map.json \
  --output runs/teacher-training/reproduced-fit --workers 8
```

Runtime entry points are `StudentSelector` and `BM25FSelector` in
`bench/teacher_lab/student_selector.py`, used by `agent_pilot.py`. They are
research adapters; the public Contextfish CLI default is unchanged.

## Next decision

Require actual eliminated work and independently graded outcomes before a
larger training campaign. If BM25F delivers equivalent behavior more cheaply,
keep it. If both expansions merely add prompt tokens and the agent repeats its
reads, change the boundary or stop this insertion policy. Do not add neural pair
factors without joint outcome labels. A larger held-out agent study requires
reliable telemetry and fresh tasks; these reused issues cannot provide it.

## Completed policy screen

Both hosts completed the frozen six-attempt schedule. `*` means the agent hit
the 240-second limit; grading still checks its resulting patch. Call counts are
observed provider requests, including a possibly unfinished final request.

| Host | Bug | Control | BM25F expansion | Learned expansion |
|---|---|---|---|---|
| Local | more-itertools #1304 | Pass, 11 calls | Pass, 15 calls | Pass, 19 calls |
| Local | Requests #2148 | Pass, 19 calls* | Fail, 4 calls* | Fail, 7 calls* |
| Vista | more-itertools #1304 | Pass, 13 calls* | Pass, 10 calls | Pass, 11 calls |
| Vista | Requests #2148 | Pass, 18 calls* | Fail, 7 calls* | Fail, 12 calls* |

There are **12 policy attempts on only two reused issues**, with seven timeouts.
Six attempts have complete provider usage; six have only partial observed usage.
One timed-out local control has complete provider usage because the canceled
work was a tool action after the final reported model completion. All saved
attempts re-audit as complete or censored, with no remaining unexplained audit
failure. Correctness grading is independent of those usage qualifications.

This is unfavorable evidence for deploying either expansion. It is insufficient
to estimate an efficiency percentage or a population correctness loss. Do not
reward the failed treatments for their lower partial token totals. The Requests
learned policy on Vista delivered **no snippets**, yet failed under the time
limit: stochastic trajectories and long model calls also matter. The two hosts
use the same policy order and different runtimes/prompts, so neither pooling
them nor attributing every failure to insertion is justified.

Recorded selector events took 17.6–241.0 ms, median 80.7 ms, across these runs.
These include source parsing and feature extraction for the selected checkpoint;
they exclude earlier unrecorded deferrals and hosted-model work. Local evaluator
speed is much less concerning than whether its choices eliminate useful work.

The local BM25F run supplied `ichunked` and `chunked`; the agent subsequently
read a range containing the full supplied `ichunked` body before editing. The
local learned run supplied `chunked` but not `ichunked`, then did extra search.
On Requests, a broad file glob let the learner preload `resolve_redirects`,
which was not the target streaming implementation. That reveals an admission
failure masked by the easy offline relevance benchmark.

Results, full rankings and selected source text are in:

- `local-agent-pilot-v2/{analysis,ranking-examples,reaudit-final}.json`.
- `student-agents-1074874/{analysis,ranking-examples,reaudit-final}.json`.
- Original provider messages, streams, independent grades, patches, and audit
  backups under each `attempts/` directory.

Vista's initial batch 1074874 and audit-repair continuation batch **1074907**
have both completed. The continuation retained all four existing attempts and
ran only the two unattempted policies. Node environments were disposable;
source and result artifacts remain under `~/run_ext_mega/contextfish`.

## Query-gate repair

`SpecificSearchGate` is an optional conservative development repair. It defers
searches such as `**/*.py`, `**/test_*.py`, `def |class`, and `**/__init__.py`
until the query contains a specific identifier. It leaves the fitted weights
unchanged. Gate decisions are logged independently, including deferred searches.
This is a heuristic input gate, not an outcome-trained utility admission rule.

The focused check count is now **38**, covering the additional gate contracts.
A single explicitly labeled development smoke ran via `--query-gated --tasks
psf__requests-2148 --policies student`; it is not a retest of the 73-query held-out
ranking set and cannot establish a coding improvement. The original policy
results above remain unchanged.

The smoke correctly deferred `*.py`, then abstained at a later identifier query.
It delivered no context and still failed to produce a fix within 240 seconds,
after six model calls. Its cost remains censored. This verifies the gate's
behavior; it supplies no evidence of improved coding performance. Evidence is in
`query-gate-smoke-v1/{analysis,ranking-examples}.json`, with explicit decisions in
`attempts/psf__requests-2148--student/search-gate.json`.

The final count is **12 planned policy attempts plus one targeted development
smoke**, with a separate aborted setup attempt excluded from outcome claims.
No further training or agent sweep is running. The next useful experiment needs
fresh tasks, reproducible common checkpoints and reliable continuations; repeating
these two bugs or fitting more weights to this relevance pool will not establish
conditional utility.
