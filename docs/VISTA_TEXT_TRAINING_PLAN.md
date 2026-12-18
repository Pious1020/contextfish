# CPU text representation experiment — prepared 2026-10-15

Status: **completed on Vista as job 1073730**, after authentication was restored.
The source archive was uploaded, all ten source-file hashes verified, and all
11 focused tests passed on ARM before training. The source-only launch archive
retains its original pre-submission documentation snapshot.

The separate utility campaign 1073180 finished after 49 minutes. Ten attempts
yielded one complete non-randomized run and nine incomplete runs; there were no
usable randomized utility outcomes. Its continuation submission failed. Local
five-minute cancellations also caused socket resets that were misclassified as
provider errors. Both issues have been repaired in immutable source v5, with
33 focused checks passing locally. New campaign **1073734** is submitted and
was last observed pending scheduler priority after the neural job completed.
It uses a 15-minute per-attempt budget; prior shorter-budget attempts remain
separate. No utility fit or coding-efficiency improvement is established.

## Completed result

All six fits completed. Best epoch/configuration was selected on validation
only, then that configuration was evaluated on the reused development test:

| Metric | Existing HGB | Selected neural model |
| --- | ---: | ---: |
| Issue-macro next-choice top-1 | 69.11% | 71.28% |
| Conditional source-choice top-1 | 75.94% | 78.29% |
| Conditional OTHER top-1 | 43.27% | 45.48% |
| Issue-macro reciprocal rank | 0.8193 | 0.8299 |

Test population: 527 issues and 10,437 decisions in repository-disjoint groups.
Training uses the exact aligned 80,348-choice / 560,554-candidate population
from the preceding experiment, extracted from 80,036 public trajectories.

The winning model was **dense-d32-s31**, a **11,265-parameter numeric-only MLP**.
Its name carries a dimension setting unused when text is disabled. Text
embeddings did not improve validation selection; they are not the winner.
The 2.16-percentage-point test difference is a development-set estimate, with
no paired uncertainty interval calculated here. It does not establish
independent generalization or downstream coding savings. No model was deployed.

Preparation, benchmark, fitting, and evaluation took **71.76 seconds**, excluding
dependency setup. The Slurm allocation lasted about 1 minute 47 seconds.
Six fits ran concurrently with 16 threads each after a measured step benchmark.
Actual node CPU during fitting averaged **25.18%**, peaked at **32.14%** across
five-second samples, and was not 96/144 simply because 96 threads were requested.
The standalone 1-thread versus 16-thread optimizer-step benchmark improved from
14.43 ms to 9.44 ms (1.53×); it does not measure campaign-level scaling.

Reports, provenance, resource samples, and the selected checkpoint are saved in
`docs/evidence/vista/text-training-1073730/`. Full arrays and all six checkpoints
remain on Vista under `results/text-training-1073730/`.

## Purpose

Use the already cached, pinned 80,036 public SWE-agent trajectories to test a
richer **behavioral** representation while hosted-model collection proceeds.
Inputs are checkpoint task prose, the agent's search query, exposed candidate
paths, and the existing 22 numeric features. Candidate source bodies are absent
from this dataset. This experiment cannot learn arbitrary bug semantics or
identify causal context utility from next-read labels.

Six prespecified fits compare dense-only neural controls with 32- and
64-dimensional shared hashed-token embeddings, each at seeds 17 and 31.
Text encoders have approximately 1–2 million parameters. The model scores a
whole exposed choice set, including OTHER, with issue-weighted listwise loss.
Train/validation/test repositories match the preceding behavioral experiment;
the four real-agent calibration repositories remain excluded. This reuses a
development test set, not an untouched confirmation benchmark. Select the fit
and epoch using validation only, then compare that fit once with the existing
HGB scorer on the reused test. Report source-choice and OTHER accuracy
separately. No deployment is automatic.

## CPU and storage

Re-extract checkpoint text with 64 workers, joining by exact existing choice ID
and checking complete alignment with the baseline. Dense feature arrays and
metadata are hard-linked, not duplicated. Read only the three locked dataset
columns, verify all 12 hashes, and never execute trajectory commands.

Benchmark actual optimizer steps at 1, 4, 8, 16, and 24 threads. Choose the
fastest count, then run up to six fits concurrently under a 128-thread cap.
Do not mistake requested threads for achieved CPU utilization. Record Linux
CPU counters, memory availability, training duration, validation learning curves,
and per-epoch best checkpoints. Each fit has a 12-epoch cap and three-epoch
early stopping. Dependencies and intermediate package caches live in node-local
temporary storage and are removed on exit.

When a long-lived existing allocation has sufficient remaining time, prefer an
overlapping compute step on that node. Otherwise the provided standalone batch
file can request a bounded two-hour node. An overlapping step ends when its
parent allocation ends, so preserve checkpoints and inspect the parent before
launching. Do not modify immutable `multimodel-source-v4` or interrupt its
working collection just to upload this experiment.

## Verification and next launch

Eleven focused tests pass locally: original observational extraction contracts,
future-choice/patch exclusion from text inputs, stable token hashing, grouped
loss isolation, and finite gradient propagation through variable choice sets.
A separate one-epoch end-to-end synthetic smoke exercised data batching,
training, validation, and checkpoint writing. Its artificial accuracy is only a
plumbing check, not research evidence.

The source-only archive is `runs/vista/contextfish-text-training-source-v1.tgz`.
It includes a per-file SHA-256 manifest and was submitted from
`/home1/11613/archishman770/run_ext_mega/contextfish`. More CPU or parameter
count does not imply better decisions. Next evidence must come from complete
real-agent randomized outcomes and an untouched policy comparison, rather than
further tuning against this reused test population.
