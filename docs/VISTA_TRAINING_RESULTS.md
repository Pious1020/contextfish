# First Vista behavioral training result — October 14, 2026

The first training comparison and frozen Muse transfer check are complete.
The remote project is `~/run_ext_mega/contextfish`.

This trains a small histogram-gradient-boosting file-choice model. It predicts
the next explicit source-open request, including OTHER (none of the returned
paths). It does not predict causal context value, snippet combinations, coding
success or downstream savings. No model was deployed into agent runs.

## Data and split

[Nebius SWE-agent trajectories](https://huggingface.co/datasets/nebius/SWE-agent-trajectories),
pinned revision `68195a1450865274106246d0d0296a1d6807b88e`, supplied 80,036
trajectories in twelve checksum-verified shards (1,114,367,701 bytes). Only
instance ID, generating-model name and trajectory columns were read; generated
patches, grading logs and final success fields were excluded. Logged commands
were parsed as text and never executed.

The extraction produced 80,348 deduplicated search-choice examples, containing
560,554 candidate/OTHER rows, from 3,544 issues in 1,268 repositories.
Of 220,921 parsed searches, 106,591 had empty/unparsed/oversized pools, 972 lacked
the immediate observation and 3,539 lacked a parsed next action. These omissions
limit coverage; the examples are not a random sample of all search behavior.
29,471 identical state/choice observations were deduplicated.

| Partition | Repositories | Issues | Decisions |
|---|---:|---:|---:|
| Train | 883 | 2,247 | 47,849 |
| Validation | 121 | 770 | 22,062 |
| Test | 264 | 527 | 10,437 |

Repository sets were checked for zero overlap. Repeated trajectories of an issue
stay together. Training weights give each issue equal total leverage; metrics
average within an issue before averaging issues. All trajectories, including
failed attempts, are eligible. Four Muse-development repository identifiers are
excluded from source training. Twenty-two numeric features describe printed
rank, path/query/task overlap, path role, and prior exposure; implementation
bodies are not encoded by this model.

## Training and held-out result

Three regularized linear models and twelve histogram-gradient-boosting
configurations were fitted. Validation accuracy selected a 250-iteration,
15-leaf model with L2 regularization 1.0. Test outcomes were not used to choose
the model.

| Policy | Test top-1 choice accuracy | Top-1 when a listed source is opened |
|---|---:|---:|
| First printed result | 48.42% | 65.78% |
| Fixed lexical path heuristic | 51.32% | 69.75% |
| Always OTHER | 26.73% | 0% |
| Selected trained model | **69.11%** | **75.94%** |

These are behavioral ranking metrics on 527 test issues, not coding solves.
The lexical baseline here is a fixed path/query heuristic, not a comparison
against every existing Contextfish scorer or a body-aware BM25 system.

## Frozen transfer to recorded Muse behavior

Without further fitting, the selected model was evaluated on 60 parsed choices
from 16 audited, usage-complete control attempts across eight reused development
issues. Five incomplete/provider-failed attempts and eight unparsed/oversized
searches were excluded. Exact trace/request hashes are in the transfer manifest.
Parallel reads permit multiple positive labels, and incomplete next messages are
censored.

| Policy | Overall choice accuracy | When a listed source is opened |
|---|---:|---:|
| First result / lexical path | 59.70% | 80.21% |
| Trained model | **73.43%** | **80.21%** |

The Muse gain comes from predicting OTHER, not from better discrimination among
files in source-open cases. OTHER includes additional searching, commands and
other actions; predicting it is not proof that source insertion would be harmful.
This suggests investigating an abstention gate, rather than claiming improved
Muse evidence selection or context utility. The eight reused issues are too few
for a broad transfer or correctness claim. No new agent continuations were run.

## Speed and utilization

* Full extraction: **28.89 seconds** using a bounded queue and 96 configured
  parser workers. The sampled mean node CPU utilization was only **1.94%**:
  process count did not imply useful saturation.
* A full-training-table, 40-iteration fitting probe took **1.362 s** at one
  thread, **0.437 s** at four, and **0.247 s** at sixteen: **5.51×** faster for
  that particular fit. This is not an end-to-end speedup or a replicated benchmark.
* The fifteen full fits ran up to eight at once, sixteen native threads per fit.
  Their individual wall times sum to 21.80 seconds. The original extraction,
  benchmark and fitting process reached its reporting error in **39.07 seconds**.
  Dependency installation, staging, queue time and debugging are outside that time.
* One complete five-second fitting-phase CPU interval measured **19.04%** node
  utilization. That is sparse evidence, not sustained full-node utilization.
* Winner fit: **2.20 seconds**. Warm inference in the fitting benchmark was
  **8.25 ms per 1,000 candidate rows**. End-to-end source retrieval/extraction
  overhead is not included.

Data preparation and model fitting are now short operations for this feature
model. Saturating all 144 cores remains unachieved. Low extraction utilization
suggests that serial work or interprocess transfer may limit parallelism; those
components were not separately profiled. Adding redundant fits would not
establish a better evaluator.

## Execution history and artifacts

* Job **1073050** passed contracts but failed before extraction because the
  compute node could not resolve the dataset host. Ordinary file transfers
  staged the shards; compute code verified their hashes before use.
* Job **1073060** extracted all data and fitted all fifteen models, then failed
  in report selection due to an incorrectly nested latency-field lookup.
* Job **1073063** used the corrected selector, verified source/data/dependency
  compatibility, hard-linked the previous arrays and fits, and completed test
  reporting plus Muse transfer. The original failed report is preserved.
  No extraction or fitting was repeated to repair reporting.
* **15 contract checks pass**, both locally and on Vista. Checks include feature
  leakage, censoring, workspace boundaries, issue weighting, winner selection and
  native Muse message boundaries.

The selected model is 183,133 bytes; SHA-256:
`eb024ed45ab363b0b429d04e4206e959c21c3ab21d82be4124007cde7b020208`.
Its local and remote hashes match. The redundant local dataset staging copy was
removed after remote verification; the single remote dataset cache remains.

Local artifacts are under [evidence/vista/training-1073063](evidence/vista/training-1073063).
Key files: [training.json](evidence/vista/training-1073063/training.json),
[muse-transfer.json](evidence/vista/training-1073063/muse-transfer.json),
[thread-benchmark.json](evidence/vista/training-1073063/thread-benchmark.json), and
[origin-summary.json](evidence/vista/training-1073063/origin-summary.json).
Remote full results remain under `results/training-1073060` and
`results/training-1073063` within the project directory. No compute job remains
running after this pass.

The next efficacy experiment must test whether a frozen learned gate changes
real Muse continuations and total cost. Offline accuracy alone cannot answer that.
