# Neural Contextfish implementation status

Updated 2026-10-16. The persistent goal covers M0–M7 of
[the build plan](NEURAL_STOCKFISH_BUILD_PLAN.md). Work is paused at the user's
requested clean shutdown; the plan is unfinished. See the
[handoff](SESSION_HANDOFF_2026-10-16.md). Repeated
post-search decisions are the integration target from the first version.

User acceptance target (2026-10-16): **at least 25% lower complete-attempt input
tokens on each agent task**, with correctness preserved. Every task below the
threshold is a reported miss; an aggregate average alone does not pass. This
has not been demonstrated. Exact rendered-cost preprocessing has now replaced
the 17.5-second bottleneck in the neural export path: the same captured
32-candidate checkpoint takes **0.600 seconds cold / 0.377 seconds warm median**
for export, exact feasibility, engine invocation and search. Model loading adds
0.166 seconds. All 23,773 feasible bundle costs match the exhaustive whole-render
reference. These samples exclude retrieval, indexing and process import and
were collected while the test suite ran; they are neither a p95 benchmark nor a
whole-call deadline guarantee. See the [latency evidence](evidence/neural/decision-latency-32-fast-costs-v1.json).
The user accepts up to **10 seconds per complete Contextfish invocation**;
the earlier 100 ms warm target is now a stretch target. Retrieval and cold work,
when incurred, count toward this ceiling. A whole-call deadline/fallback remains
to be implemented and measured.

The current result is a connected **development prototype**, with actual trained
source representations, neural scores in an attributed C++ context engine,
restartable live OpenCode checkpoints, and repeated post-search delivery.
Two independently graded historical-task development continuations exercise
the adapter. The neural utility model is not outcome-refined or tested for
coding efficiency; those development runs are not evidence of neural benefit.

| Area | Evidence and current limit |
| --- | --- |
| Network | `src/contextfish/neural/`: **4,640,070 parameters**, executable 4–6M assertion; source bodies, shared task/source CNN, symmetric pair encoder, nonlinear success and five-resource heads. |
| Parameter supervision | **4,317,568** encoder parameters received self-supervised masked-token/contrastive training. The subsequent weak relevance phase trained **100,928** source-projection parameters with the encoder frozen. **221,574** pair/state/outcome parameters remain unrefined. No causal outcome training. |
| Contracts | Frozen JSON shapes in `schemas/`, with hash lock; immutable position, distinct current/historical exposure, canonical rendering, pins/overlap/source/budget checks. Complete semantic validation also runs in Python and C++. |
| Engine | [Provenance](../engines/contextfish-stockfish/PROVENANCE.json), [reuse ledger](../engines/contextfish-stockfish/REUSE_LEDGER.md), pinned official revision `31275420c720e98fa5061c4e2a0bb4e716a85561`. Executed adaptations cover PV propagation, root iteration/order records, and clustered transposition lookup; context moves, FP32 evaluation and maximization replace chess interfaces. |
| Search | Add/remove/swap/finish, exact bundle keys, cached neural leaf values, bounded iterative maximization, valid greedy incumbent. No negamax, chess score, invented opponent, or score-based pruning. The feasible rendered-cost table uses exact cl100k pretokenizer boundary transitions and a bounded cache; unrecognized pretokenizers fall back to complete-render counting. This preserves cross-span token interactions. |
| Source joins | All 12 trajectory shard checksums verified. After the bounded 200-trace audit, Vista job **1075105** scanned 80,036 trajectories and audited 3,994 traces for a hash-selected 2,000-task roster: 1,406 admissible traces, 923 tasks, 575 repositories. Verified Git source collection yielded 1,532 files across 914 tasks/570 repositories; exclusions and 22 collection failures remain recorded. |
| Frozen source corpus | [Corpus manifest](evidence/neural/frozen-source-corpus-v3/manifest.json): **7,587 distinct bodies, 61,444,718 source bytes** after bounded auxiliary source expansion and duplicate quarantine. Train: **6,151 bodies/471 repositories**; validation: **1,436 bodies/103 repositories**. One exact and three AST-normalized duplicate groups crossing partitions were quarantined. This is not proof against arbitrary semantic or upstream model-pretraining contamination. |
| Representation fit | [Completed broader CPU fit](evidence/neural/representation-broad-learning-curve-v3/training.json): **12,448,576 training source tokens**, 24,801 optimizer updates/three epochs. Training, validation and checkpoint serialization took **1,241.06 seconds** on four CPU threads; vocabulary/window preparation preceded this timer. Held-out representation loss **5.905 → 5.519 → 5.286**. This phase is source-only MLM/contrastive training. The subsequent weak body-relevance phase is recorded separately below. Three passes are an initial learning curve, not a convergence claim. |
| Weak source relevance | [Training and data](evidence/neural/weak-body-relevance-v1/training.json): 1,086 training/290 repository-held-out validation queries, weak returned-path membership labels and lexical hard unlabeled alternatives. Twelve epochs/408 updates trained 100,928 source-projection parameters; cold encoding took 161.26 seconds and fitting 3.02 seconds (204.83 seconds overall). Held-out weak-label top-1 is 76.90%; path-only is 47.59%. Whole-body versus signature-only ablation changes lexical features too, so it does not isolate the neural source representation. The [new engine check](evidence/neural/weak-body-relevance-v1/engine-report.json) evaluates 163 neural leaves and matches FP32 reference within 2.980232238769531e-7; utility heads remain uncalibrated and abstain. |
| Overnight Vista work | [Slurm job **1075254**](evidence/neural/overnight-source-1075254/submission.json) has an eight-hour limit on one `gg` node. Immutable source `85c1a214ff84` includes 1,095 verified files and 1,052 license artifacts. It targets 128 additional training/32 validation repositories, verifies exact Git blobs, quarantines cross-partition duplicate groups, bounds actual training source to 50M tokens, measures CPU throughput at 4/16/32/64/128 threads, then runs two fixed seeds × three epochs plus weak source relevance. Recovery is saved every 1,000 updates; persistent/disposable retention is capped at 10 GB. Submitted before the 01:00 CDT SSH cutoff; pending priority at 00:16 CDT, not claimed running or complete. Slurm owns lifetime, with no SSH dependency. |
| Effective vocabulary | The broader training partition fits the full **65,536-entry** vocabulary; **61,640** non-control embedding rows occurred as training inputs. Input coverage and tied-decoder supervision are separate. Row count alone does not establish semantic learning. |
| Vista GPU fit | Primary [Blackwell job **1075187**](evidence/neural/gpu-source-training-v1/submission-1075187.json) uses one `gb` node, a checksum-pinned official ARM64 PyTorch **2.8.0/CUDA 12.9** wheel, three epochs on the same corpus/vocabulary/batch size, and a 30-minute allocation cap. Hopper job **1075175** is a failure-dependent fallback. Both remain queued at this update; scheduler estimates changed between 07:00 CDT and unavailable. CPU fallback is forbidden for either GPU fit. Actual GPU utilization, updates and runtime must precede any GPU-training claim. |
| Connected demonstration | [Captured real-source example](evidence/neural/connected-slice-v2/report.json): eight affordable candidates, actual C++ neural trace/PV, all feasible bundles checked against PyTorch; maximum absolute error **1.1920928955078125e-7**. Utility heads are unrefined; the proposed pack is recorded and agent admission abstains. This is not the final real-agent demonstration. |
| Checkpoint engineering | [Live capture](evidence/neural/live-checkpoint-v3/summary.json) preserves source/tool/runtime state. A later multi-task audit found a workspace-config reload could unload the relay plugin during restore: one fork continued outside the wire audit. That attempt is excluded, with nine native usage records [retained in the correction](evidence/neural/checkpoint-pilot-engineering-v2/initial-bypass-corrected.json). New captures use private global configuration outside the restored workspace and reassert routing on every request. [Two live forks](evidence/neural/checkpoint-pilot-engineering-v2/global-transport-audit.json) and [process restart](evidence/neural/checkpoint-pilot-engineering-v2/global-transport-restart.json) pass exact request/tool parity and native no-generation checks with zero branch provider calls. All eight pilot checkpoints also pass independent restart audits. |
| Repeated integration | Shared v2 candidates, rendering, neural scorer/engine and explicit empty gate are wired into `contextfish pack --selector neural-stockfish` / `neural-greedy` and the repeated post-search adapter. The CLI [real-checkpoint run](evidence/neural/neural-cli-real-checkpoint-v1.json) checks model hash and current source integrity; unrefined neural heads abstain. Persistent engine transport, reliable current-visibility extraction, calibrated support and latency optimization remain. |
| Agent mechanism checks | Historical more-itertools development continuations with first empty or deterministic context and a common later repeated policy both pass protected independent tests, with complete terminal usage: [empty](evidence/neural/live-continuation-empty-v1/summary.json), [context](evidence/neural/live-continuation-lexical-v1/summary.json). Three repeated decisions each; 11/12 provider calls. Neither is randomized pilot data or a neural utility result. |
| Task environments | **Ten tasks** have passed independent base/reference grader audits. The [amended eight-task pilot roster](../bench/neural/manifests/mechanism-pilot-roster-v2.json) replaces two prefixes with no eligible substantive search, before randomized outcomes; original failures/costs remain recorded. Twenty-four native qualification attempts, including failures, are retained. Candidate test/config edits cannot redefine the protected grading surface; this is native pytest qualification, not official Docker scoring or an adversarial-code sandbox. |
| Frozen pilot actions | [Eight checkpoint pairs](evidence/neural/checkpoint-pilot-engineering-v2/pair-audit.json), four feasible arms each, canonical rendering, and two continuations per arm were frozen before outcomes. Randomized branch order is retained. Pair categories are observable-source hypotheses; one already-visible hypothesis was unavailable and is marked unknown. Another pair has verified source already present in the actual request. Utility heads are not deployed by the deterministic pilot treatment/later policy. |
| Outcome/confirmation runs | Mechanism pilot: **22 recorded slots, 21 fully audited outcomes, nine independent passes**. The remaining record is a censored Pyflakes-668 continuation with 20 dispatched calls but incomplete terminal usage/native parity; it is retained and excluded from training. The campaign stopped cleanly on this audit failure, with 42 slots untouched. Reviewed complete 20-call policy endpoints retain both coding passes and failures without retries. Prior zero-dispatch midnight parity failure and protocol amendments remain preserved; different runtime strata are not pooled as causal evidence. Utility tranche: **0/1,024**; frozen confirmation: **0/480**. Historical experiments do not count toward these totals. |

The earlier expanded representation checkpoint is
`runs/neural/representation-expanded-learning-curve-v1/best.pt`, with weights hash
`d074a4d25e0fc79fdf40bcc8fe0771cbf62547a053bc81d605c7fc6c4924f66e`.
Its [training record](evidence/neural/representation-expanded-learning-curve-v1/training.json)
preserves partitions, tokenizer/model/component hashes, updates and learning
curves. Source auxiliary training uses committed Python bodies at the audited
task bases. Original licenses accompany the ignored corpus. GitHub archive
substitution in `pyls/_version.py` was detected and replaced with the verified
original Git blob before fitting.

The completed broader source checkpoint is
`runs/neural/representation-broad-learning-curve-v3/best.pt`, weights hash
`2191d22714b152c45b38c4642b1f60e0ae33ca5bc447c65f54247d0a7f56a390`.
Its [connected engine check](evidence/neural/connected-broad-pretrain-v3/report.json)
made 163 neural leaf evaluations across eight actual-source candidates and
matched PyTorch/FP32 C++ within **1.1920928955078125e-7**. Its uncalibrated
utility heads still abstain from agent delivery.
The weights, optimizer, vocabulary, original trainer source and engine example
are preserved on Vista in immutable `neural-source-fit-7758fdba4048`;
[remote verification](evidence/neural/gpu-source-training-v1/completed-cpu-fit-remote-preservation.json)
checks all 20 files. The corpus and licenses are shared by content with the
immutable GPU source bundle.

The initial source audit jobs were **1075043** and **1075054** under the unchanged Vista
root `/home1/11613/archishman770/run_ext_mega/contextfish`; immutable source
identities and report hashes are retained. The broader audit was **1075105**.
GPU job **1075187** uses immutable `neural-gpu-a3ab43b66cbb`, with all 1,052
original license artifacts included. Vista's default PyTorch 2.6.0/CUDA 12.6
predates Blackwell support, so the `gb` job installs the pinned official 2.8.0
CUDA 12.9 wheel in a disposable environment. Hardware/runtime metadata and
subsequent export parity are mandatory. Queue time and training time are separate
measurements. Job **1075186** was cancelled before allocation to add an explicit
NumPy dependency; it produced no GPU training result.

The checkpoint, tokenizer, corpus, licenses and source bundle are also preserved
under that root in `neural-representation-6bbd0260f447`.
[Remote verification](evidence/neural/representation-bundle-remote-verification.txt)
checks all 70 files against the
[bundle manifest](evidence/neural/representation-bundle.json).

OpenCode 2.0.29 forks rewrite message IDs and preserve tool-call IDs. Its public
idempotent prompt operation does not resume an imported history without pending
input. The current mechanism admits an explicitly logged harness control, then
removes that exact control using a native context hook before provider assembly.
The control remains in the internal harness transcript. Original live-request
equality, process restart, source/tool preservation, first-context-only payload
differences and independent continuation grading have now passed development
audits. The eight-checkpoint randomized pilot is now collecting outcomes. Protected test and
reference patches are read only by the separate grader/environment-qualification
pipeline; they never enter the source corpus, candidates, or provider requests.

For repeated decisions, every checkpoint binds a continuation-policy identity.
Outcome targets must identify the policy used after the randomized action;
changing the later selector is a policy shift. Development must validate that
shift before claiming calibrated support. The initial empty/A/B/A+B experiment
does not establish support for arbitrary three/four-span actions. The deployed
gate must enforce the measured support limit or collect the missing actions.

The immediate work is collecting and auditing the frozen mechanism pilot,
isolating body-encoder contributions in the weak-relevance ablations, and measuring the queued
Vista GPU comparison when it starts. Basic fitting does not require that GPU:
the measured four-thread local source fit took about 21 minutes. The final
confirmation identities and historical overlap audit remain outstanding.
Only audited checkpoints can launch outcome collection. The full 4–6M architecture and source-derived
engine remain required even if later experiments find no efficiency gain.

Verification at shutdown: **309 Python tests passed** after the exact rendered-cost
optimization and endpoint audit changes; **14 Rust tests** and Rust formatting previously
passed. Source/wheel builds include the engine source,
attribution, upstream audit files and license notices. No warm p95 below 100 ms
or enforced full-call 10-second ceiling has been established. The earlier
eight-candidate CLI selection took about 1.48 seconds; the optimized 32-candidate
measurement is scoped separately above. Engine-only timing is never a total
latency claim.
An [isolated wheel install](evidence/neural/installed-wheel-check.json) compiled
the bundled C++ sources outside the checkout and evaluated the recorded model's
empty bundle successfully.
