# Build plan: neural context evaluator and Stockfish-derived search

Status: proposed implementation plan, 2026-10-15. No new training or Slurm jobs
were launched while writing this plan.

User acceptance amendment, 2026-10-16: the end goal is **at least 25% lower total
provider input tokens on each agent task**, with correctness preserved. An
overall average reduction alone does not meet this requirement. Total input is
cached plus uncached input over the reconstructed complete attempt, including
its prefix once, repeated context delivery, and failed attempts. A smaller
injected pack alone does not qualify. Every confirmation task below 25% is a
reported miss; unavailable selection and incomplete accounting are not quietly
excluded. Keep per-task results, the fraction meeting the target, worst cases,
and uncertainty alongside the aggregate. Finite held-out evidence cannot prove
a universal guarantee for every future task; do not label it one.

Latency amendment, 2026-10-16: the user's acceptable ceiling is **10 seconds
per Contextfish invocation**, including retrieval, preparation, evaluation and
search, plus cold loading/encoding when incurred by that invocation. The earlier
100 ms warm target is a stretch optimization target. Measure the full call and
use a safe, source-feasible fallback when its deadline expires; an engine-only
50 ms budget does not establish compliance with the whole-call ceiling.

Implementation began after this plan was approved. Live progress and evidence
are in [NEURAL_IMPLEMENTATION_STATUS.md](NEURAL_IMPLEMENTATION_STATUS.md).
Scope clarification from the user: the first integrated version makes repeated
decisions after eligible searches. Each outcome checkpoint therefore records
the continuation policy used after the randomized bundle. The initial default
is a 1,500-token active Contextfish pack, replaced at the next decision; the
alternative per-decision accumulation setting is explicit in the v2 contract.

The delivery target is a **4–6 million parameter, source-aware neural evaluator
of conditional file/snippet bundles, integrated with context search derived
from Stockfish, and benchmarked inside OpenCode with Muse Spark**. Smaller
next-file predictors and standalone ranking experiments are baselines, not
substitutes for this deliverable. Model size is an implementation requirement;
it is not evidence that the evaluator understands code or improves efficiency.

## 1. Define the engine integration precisely

Build a modified Stockfish-derived engine whose positions are context bundles
and whose moves change those bundles. The context network supplies its leaf
evaluation. This is a source-level port/fork, not an ordinary UCI Stockfish
executable accepting a different `.nnue` file.

Stockfish's existing position, move generation, evaluation and search are tied
to chess. Its search calls chess position/move/NNUE interfaces; replacing its
network weights does not change those interfaces. See the pinned official
[search implementation](https://github.com/official-stockfish/Stockfish/blob/sf_18/src/search.cpp)
and [evaluation implementation](https://github.com/official-stockfish/Stockfish/blob/sf_18/src/evaluate.cpp).

The initial source audit uses the existing local research clone at commit
`31275420c720e98fa5061c4e2a0bb4e716a85561`. Record its exact provenance before
vendoring/porting; record any different chosen revision before implementation.
Maintain a file/function-level ledger of code copied, adapted, and replaced,
with original attribution and license notices. Preserve the historical chess
adapter as its own experiment.

| Engine component | Context implementation |
|---|---|
| Position | Immutable checkpoint identity plus hypothetical selected bundle |
| Legal move | Add, remove, swap, or finish a feasible source bundle |
| Evaluation | Frozen neural predictions of success and remaining resources |
| Accumulator | Cached source/state projections and selected-pair summaries |
| Move ordering | Predicted marginal benefit, pair seeds, prior search results |
| Transposition cache | Identical bundles reached by different move sequences |
| Iterative deepening / limits | Increasing bundle-edit depth with deadlines, node caps, valid incumbent |
| Principal variation | Actual sequence of source include/remove/swap decisions |

The incremental evaluation and cache design are motivated by Stockfish's
[accumulator code](https://github.com/official-stockfish/Stockfish/blob/sf_18/src/nnue/nnue_accumulator.h)
and [transposition-table interface](https://github.com/official-stockfish/Stockfish/blob/sf_18/src/tt.h).
They still require context-specific implementations and measurement.

**Search semantics:** bundle construction is initially a single-player
optimization problem. There is no invented opponent. Do not carry over negamax
sign flips, mate scores, chess null moves, tablebases, or chess-tuned pruning
constants. Stockfish's alpha-beta pruning is not automatically valid here.
Use bounded maximization with cached evaluations; prune infeasible/duplicate
states exactly, and label any score-based heuristic pruning as approximate.
The neural evaluation is not an admissible upper bound.

The deliverable must be labeled a **Stockfish-derived context engine**, with
the reuse ledger available. Neither ordinary beam search with a new name nor
the unchanged chess-capture adapter satisfies this integration milestone.
If source reuse proves impractical, report that implementation finding and
revise this plan explicitly; do not silently replace the engine target.

## 2. One state, evaluator and search contract

Create a new `contextfish.position.v2` / `contextfish.select.v2` contract. The
existing v1 nonnegative additive values and relationship bonuses cannot express
the required learned bundle evaluator.

Checkpoint state contains:

- Task, current search intent and recent observable test/error feedback.
- Repository commit, dirty-source snapshot and per-range content hashes.
- Exact ordered provider-visible messages for experiment reproduction.
- Source ranges currently visible, separately from historical exposures.
- Candidate source text, boundaries, completeness, roles and structural edges.
- Agent/model/harness versions, remaining budget and intervention boundary.

The runtime predictor consumes a compact representation of this observable
state. It does not claim to recover the hosted model's hidden beliefs. Visibility
must come from the actual next request after compaction, not a global set of
everything ever read. If reliable visibility is unavailable, mark it unknown.

Start with Python, at most 32 candidates and four selected spans, with a
1,500-token fully rendered delivery budget. A candidate is a complete affordable
file, function/method, test, or explicitly marked source range. Larger files can
provide multiple bounded spans. File-level diagnostics aggregate actual
feasible span choices; they must not sum overlapping snippet scores as if
independent. Pins, source integrity, overlaps and token limits remain hard
constraints, separate from predicted utility.

Candidate generation combines lexical retrieval, exact identifiers and
conservatively resolved one-hop definitions/tests. Measure missing-evidence
recall separately. Unsupported/dynamic relationships are unknown, not exact
call-graph facts. Do not reject a useful body merely because parsing fails.

Define `E(s,B)` for a complete candidate bundle, including the empty bundle.
It returns success probability plus expected remaining uncached input, cached
input, output, model calls and elapsed time, with calibration/support metadata.
Reasoning included in provider output is never charged twice. Resource heads
include failed continuations, not only successful attempts.

For specified correctness value lambda and configured resource prices/weights,
search can optimize:

`gain(s,B) = lambda * [p(s,B)-p(s,empty)]
             - weights · [costs(s,B)-costs(s,empty)] - incremental_local_overhead`.

Keep the underlying success/resource predictions in all reports. With unknown
provider pricing, report component differences and sensitivity; do not invent a
measured dollar saving. The deployed selector must retain an explicit empty
action and a prespecified correctness/support admission rule. Task-local model
uncertainty is not a correctness guarantee.

Search edits change the hypothetical bundle only. They do not simulate a hosted
agent turn. Their exact transition function is source inclusion/removal; their
leaf outcome estimate remains statistical. Rendering order is canonical in v1
of this new system so the evaluator and cache do not ignore a changing order.

## 3. Build the actual 4–6M neural network

Use a roughly **4.7M-parameter reference architecture**, with an executable
parameter-count assertion in `[4_000_000, 6_000_000]`. Most weights belong to the
source/task encoder; explicitly report how many were trained, frozen, or only
weakly supervised in each phase.

| Block | Initial design |
|---|---|
| Shared vocabulary | 65,536 train-partition subword tokens, 64-dimensional embeddings: 4.19M parameters |
| Source/task encoder | Small local convolution branches and pooled 128-dimensional representations; preserve identifiers, operators and literals |
| Task-conditioned source projection | Task, source, their interaction, and lexical/structural/exposure features |
| Bundle representation | Sum of cached task-conditioned source vectors, explicit counts/costs, and cached selected-pair vectors |
| Pair encoder | Shared small network over both source vectors, task and relation features; symmetric construction |
| Outcome heads | Separate success and resource predictions; nonlinear bundle head with signed effects |

The remaining encoder/projection/head parameters should total roughly 0.5–1M;
the implementation emits the exact count rather than relying on this estimate.
Token vocabulary is learned on the training partition only. This avoids the
earlier hash-bucket model being mistaken for source-semantic learning, but it
does not eliminate representation collisions or guarantee generalization.

Source bodies are mandatory inputs. Window long bodies, retain window/source
provenance and truncation flags, and account for cold encoding cost. Source-only
vectors are cached by content and encoder version. Task conditioning happens
once per checkpoint/candidate. Task changes invalidate conditioned projections;
source edits invalidate affected encodings and structural metadata.

For a fixed checkpoint, cache source vectors `a_i` and symmetric pair vectors
`r_ij`. Maintain:

`A(B) = sum(i in B) a_i`

`R(B) = sum(i<j, i,j in B) r_ij`.

Adding `i` updates these by `a_i` and `sum(j in B) r_ij`; removals undo the same
terms. A small nonlinear head evaluates `(state, A(B), R(B), costs, counts)`.
All source and pair encoders remain outside the search-node inner loop.
With at most four spans, these updates are bounded and small. This permits
redundancy and complementary pairs, including pairs rejected individually.
An unrestricted signed dot product is not labeled a guaranteed positive or
negative factor. Conjunction/duplicate behavior must be measured.

Visible evidence has its own projected summary and exact provenance features;
it is not silently pooled with hypothetical additions. Canonical input ordering
and symmetric pair features make bundle scores permutation-invariant. The model
is not assumed to represent arbitrary higher-order dependencies perfectly.

A PyTorch reference implementation owns the full weights. Export the small
search-time head and projections to the engine, initially in FP32. Verify
reference/export agreement and delta-versus-full recomputation. Quantization
is a later measured optimization, not a prerequisite or an accuracy assumption.

## 4. Data and training: distinguish three different products

### A. Source/behavior representation training

Reuse the checksum-verified public trajectory cache and extraction pipeline.
The existing 80,348 decisions / 560,554 candidate rows contain task/query/path
features, not implementation bodies. Reconstruct checkpoint source only when
repository/base revision and intervening modifications can be verified. Never
join future final patches as if they were checkpoint source. Unreconstructible
rows remain usable for path-choice training, separately from source training.

Add verified task-source relevance pairs, body-aware hard negatives, tests,
callers/callees, signatures versus implementations and duplicate ranges.
Use train-repository source windows for an auxiliary self-supervised encoder
objective so the large embedding table is not fitted solely on a few hundred
issue labels. Record source-token volume and unique-task/repository counts.
Teacher scores are explicitly weak labels, not measured intervention utility.

Start with a bounded reconstruction audit of 200 trajectories before scaling
downloads. Set the source-corpus/fit scale after measuring join yield and
validation learning curves; a planning range is 10–50M training source tokens.
This is a collection target, not a sample-complexity guarantee. Training on
only the 317-query source-ranking split is not a credible standalone plan for
a 4–6M network.

Split by repository and issue before fitting vocabulary/normalization. Keep
repeated traces and exact duplicate source groups together. Audit semantic and
upstream-pretraining contamination limits. Historical development repositories
and issues cannot become independent confirmation by renaming their IDs.

Output: `neural-source-pretrain-v1`. This is a neural relevance/behavior model,
not yet an outcome-trained utility evaluator.

### B. Randomized outcome data and causal refinement

First implement reproducible observable checkpoints immediately after a
substantive search and before the next provider call. Snapshot workspace and
OpenCode session/tool state. Forking must preserve tool-call identities and
already-completed side effects without replaying mutations. The first outgoing
requests in arms must differ only by the intended context payload, aside from
explicitly logged transport metadata. Hosted nondeterminism remains.

Reuse the request/usage audit transport, protected independent graders and
immutable source snapshots. Existing exported views and independently evolving
randomized runs do not automatically provide this fork facility.

Run **eight new checkpoints × four arms × two continuations = 64 continuations**
as a plumbing/mechanism pilot: empty, A, B, A+B. Use admissible pairs selected
from checkpoint evidence, including duplicates, complementary roles, already
visible evidence and lexical decoys. Hidden tests/reference patches never enter
the candidate pool or teacher selector. Log actual assignment probabilities.
Randomize branch execution order and record cache/runtime conditions.

This pilot does not prove tight correctness parity or fit millions of causal
parameters. It checks that the treatment changes only context, that enough
candidate/agent response variation exists, and that usage/grades are complete.
A weak selector's null result is not an oracle impossibility proof.

Then collect a planning tranche of **128 distinct training checkpoints × four
arms × two continuations = 1,024 continuations**, subject to verified task
environments and provider throughput. Diversify tasks/repositories rather than
repeating four familiar issues. Reserve train/validation groups before outcomes.
Include some model-proposed pairs and checkpoint-admissible explored alternatives
so the model cannot learn only its own favorites. Log the supported action space.

Freeze most of the pretrained source encoder initially. Fit strongly regularized,
low-capacity outcome/calibration heads on success and each resource component,
using matched contrasts and/or known-assignment centered features with
cross-fitted baseline nuisance estimates. Binary loss targets success; resource
loss/calibration must target expected all-attempt cost, not merely the median.
Only unfreeze larger blocks when independent validation and data support justify
it. A 1,024-continuation dataset is not enough to claim that all 4.7M weights
learned arbitrary causal semantics.

Estimate A+B interactions against identical additive and nonlinear-additive
controls. Probability-scale nonadditivity alone is not evidence of learned pair
semantics. Evaluate redundancy and complementarity separately, and evaluate
bundles selected by the optimizer, not just random pairs.

Output: `neural-utility-v1`, with exactly documented causal supervision, support,
calibration and failures. This may still fail held-out prediction or economics.

### C. Real coding-agent policy evaluation

After selecting/fixing the network and engine on development data, lock an
untouched confirmation list. A planning run is **60 new issues × four policies
× two continuations = 480 attempts**, split and clustered by issue/repository:

1. Ordinary OpenCode/Muse Spark.
2. Strong deterministic BM25F/structural selection.
3. The same frozen neural evaluator with marginal greedy selection.
4. The same frozen neural evaluator with the Stockfish-derived context engine.

Use the same candidate pool, source rendering, token budget, gate and continuation
limits in policies 2–4 for scorer/search isolation. Separately report policy
applicability and candidate recall. Within-policy search never calls the hosted
agent to create fake cheap successors. A planned larger repeat on a second
qualified coding model tests policy transfer only after Muse results exist.
For checkpoint forks, record pre-checkpoint cost as well as branch cost; assign
the same prefix once to each reconstructed full-task attempt. Keep
post-checkpoint mechanism estimates separate from complete-attempt economics.

Report all attempts: independently graded success, agent completion, full
cached/uncached input, output, provider calls, wall time, local CPU time,
encoding/indexing amortization and failed/censored cases. Training and engineering
amortization are separate deployment-scale calculations. Agent time excludes
neither prep nor search in the final end-to-end comparison.

Use paired task estimates and task/repository-clustered uncertainty. Do not count
two hosts or repeated continuations as new independent issues. Select the primary
resource metric and correctness margin before confirmation; no favorable metric
switch after results. Unknown provider prices require component/sensitivity
reporting. A small confirmation cannot establish a 1% correctness margin.

For user acceptance, target at least 25% lower complete-attempt input tokens on
**each** confirmation task versus ordinary OpenCode/Muse Spark, with no observed
solve-count loss and uncertainty reported. Prespecify each task's token estimate
as its mean across the two assigned continuations; also report every attempt's
ratio and the sampling limits of that task estimate. A task below the threshold
is a miss even if the overall mean passes. Incomplete usage is missing/censored,
never zero. For a research advance, also target at least 10% lower configured
total resource cost. These are acceptance/planning gates, not promised gains or
proofs of correctness noninferiority. Search must
also beat neural greedy under the same evaluator after its overhead to justify
the Stockfish-derived part. If the network works and search does not, say so.

## 5. Sequenced build milestones

| Milestone | Concrete deliverable | Verification / exit condition |
|---|---|---|
| M0: scope and provenance | This plan; inventory of models, datasets and engine; v2 schema; locked development/confirmation identities | Existing neural, logistic and chess experiments labeled separately; model count/target/hash mandatory in every new report |
| M1: actual neural bundle evaluator | `src/contextfish/neural/` reference architecture, source encoder, pair cache and signed bundle heads; `bench/neural/train.py` | 4–6M count; body/implementation discrimination probes; permutation and cache-invalidation checks; full/delta parity; real source forward/backward smoke |
| M2: engine port | `engines/contextfish-stockfish/` pinned source/attribution ledger, ContextPosition, reversible moves, evaluator callback, bounded maximization and PV | Every search leaf calls the exported neural head; legal source transitions preserve constraints; tiny exhaustive reference checks; no chess-score substitution |
| M3: source-data pretraining | Verified body joins, corpus manifest, frozen partitions, learning curves and pretrained checkpoint | Baselines and hard negatives; no label/future-source leakage; source body ablation; report data shortfalls rather than relabel path imitation |
| M4: checkpoint forks | `bench/neural/checkpoints.py`, branch replay, exact payload audits and 64-continuation pilot | No prompt leakage/worktree contamination; reproducible observable prefix; independent grades and usage coverage; no unlogged replayed side effects |
| M5: utility refinement | Randomized outcome tranche, regularized calibrated heads, admission rule, `neural-utility-v1` | Held-out success/cost and pair-effect diagnostics versus additive controls; uncertainty/support limits; frozen model/engine manifests |
| M6: integrated CLI and agent adapter | One evaluator/engine API shared by `contextfish pack` and OpenCode post-search delivery | Demonstrably same model hashes and scores in CLI, engine leaves and agent logs; original-source integrity and full rendering budget |
| M7: actual confirmation | Frozen four-policy 480-attempt plan, full artifacts and reproducible report | All-attempt resource/correctness results; overhead and clustering; explicit neural-versus-baseline and search-versus-greedy verdicts |

M1, M2 and checkpoint engineering can overlap after the schema is fixed.
Pretraining starts after the first verified source-body shard. Outcome collection
and head refinement depend on audited forks, not on an optimistic status update.
The older 11k neural checkpoint can remain an offline behavioral baseline; it
does not replace M1, M5 or M7.

## 6. Engine and model tests that matter

- Exact small contexts: compare exhaustive feasible bundles with unpruned engine
  search; bounded production search must preserve its valid greedy incumbent.
- Add/remove/swap and undo restore budget, source IDs, pair summaries and network
  output. Reaching the same set through different moves gives the same score.
- Test signature/body confusion, duplicate evidence, complementary pairs,
  visible versus historical context, empty optimal, and misleading dependency
  edges. Synthetic capacity checks are not labeled coding-efficiency evidence.
- Count neural leaf evaluations, transposition hits, nodes, depth and actual
  elapsed time. Test stale model/source/task/tokenizer cache keys explicitly.
- Verify PyTorch versus engine-export inference across real captured states;
  retain maximum absolute errors and action-order changes.
- Full-call user ceiling: 10 seconds; warm total retrieval/conditioning/search
  stretch target: p95 below 100 ms on a recorded reference workload, with an
  initial 50 ms search deadline. These are engineering
  budgets to benchmark, not measured performance. Cold indexing/encoding and
  model loading are always reported separately and included when unamortized.

## 7. Use Vista for the work it can accelerate

Keep all remote work under
`/home1/11613/archishman770/run_ext_mega/contextfish` in immutable versioned jobs.
Do not move the remote root. Use content-addressed source snapshots, bounded
worktrees, compressed logs, shared object stores and disposable dependency
environments. Set disk-retention limits before source reconstruction expands.

- CPU allocation: source/AST extraction, body joins, hard-negative construction,
  batched embedding preparation, replay/exhaustive engine tests and independent
  grading. Measure throughput at 16/32/64/128 workers before choosing concurrency.
- GPU allocation when available: representation pretraining and a small fixed
  hyperparameter/seed comparison. Record actual utilization, model updates,
  checkpoint hashes and data throughput. Teacher inference is separately labeled.
- Small-model inference/engine search: run locally in the agent; no GPU required
  for every context decision. Compare CPU and available accelerators empirically.
- Hosted-agent continuations: concurrency is set by provider health and grader
  contention, not the number 144. Respect actual quota responses and record
  deferred work; more local CPU does not remove hosted inference limits.
- Jobs checkpoint to persistent storage and survive SSH disconnection. Reusing
  an allocation requires verifying remaining time/resources and preserving all
  checkpoints if its parent job ends.

The baseline schedule contains 64 + 1,024 + 480 = **1,568 continuations**, before
environment failures or additional confirmation. At an illustrative three
minutes each and four effective concurrent runs, execution alone is 19.6 hours;
queueing, prefix collection, setup, grading and retries of infrastructure failures
are additional. This is arithmetic, not a measured Muse throughput forecast.
Calibrate with the pilot before reserving a large collection campaign.

Engineering planning allowance: roughly 3–5 working weeks for the complete
research prototype and evaluation, with source reconstruction and engine porting
as the largest uncertainties. Small-network fitting may take minutes to hours;
data validity and real continuations dominate the calendar. A faster coding
prototype is not the same as a trained, calibrated, validated evaluator.

## 8. Completion and scope controls

Every artifact records architecture, exact parameter count, feature protocol,
training target and partitions, model hash, engine revision, source snapshot,
tokenizer/rendering version, agent policy and intervention boundary. A benchmark
must refuse a mismatching model kind/hash or head/encoder version. Reports use
distinct statuses: implemented, pretrained, outcome-refined, integrated,
agent-tested, and efficiency-validated. None implies the next.

The final demonstration must show one real task, its initial context, candidate
file/span rankings, changed marginal scores after adding evidence, duplicate and
complementary bundle evaluations, the engine's decoded source-move sequence,
the exact delivered pack and independently graded agent outcome/cost.

M1–M6 establish a built and integrated research prototype even if the efficiency
test fails. Only a successful M7 result supports an efficiency claim. Preserve
that distinction rather than making an unfavorable result disappear behind the
word "unfinished."

If this complete system fails, preserve the negative result. Do not silently
substitute a linear ranker, a next-read predictor, teacher inference, tiny toy
checks or the old chess-capture mapping and declare the intended neural
Stockfish system finished. Model size and engine provenance establish what was
built; held-out agent outcomes establish whether it was useful.

First implementation batch: freeze v2 schemas/manifests; add the 4–6M network
with full/delta evaluation; add a source-state engine harness and reuse ledger;
audit one small source-body shard and one replayable checkpoint. The first
reviewable result is this connected vertical slice, with actual neural scores
inside the search trace, before a large training campaign.
