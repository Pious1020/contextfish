# Upstream teacher comparisons and Vista GPU data generation

Updated 2026-10-15. This campaign generates ranking supervision and preserves
the separate real-agent intervention collector. It does not establish coding
efficiency or train a causally validated context-value model.

## Executed work

- Exported **47 audited search checkpoints from eight existing development
  tasks**, excluding incomplete audits and potentially mutated source states.
  These contain 19 distinct task/query combinations and 705 candidate exposures.
- Ran five upstream ranking/selection components twice per checkpoint:
  **470 successful executions**, no source-integrity exclusions or method errors.
  Eight CPU workers completed the comparison in **7.71 seconds**, with
  **12.71 worker CPU seconds**. This small workload does not sustain 72 cores.
- The methods disagree on their highest-ranked file at **18/47 checkpoints**.
  Their scores have different meanings and are not averaged into utility labels.
- Downloaded the pinned public `mteb/SWEbenchVerifiedRR` benchmark on the compute
  node, verifying file sizes and LFS hashes. Four applicable components completed
  **1,828 comparisons over 457 queries and 6,855 candidate exposures**. The
  corrected run took **21.06 seconds**, with **32.28 child CPU seconds**, using
  up to 24 workers. Downloading/parquet processing are included in wall time.
- Completed actual GPU inference using **Qwen3.5-9B + the released CICL LoRA** in
  BF16 on the GH200. The local-checkpoint run has 311 distinct prompts, batch 8.
  The public-corpus run has **6,840 distinct admissible prompts**, batch 24;
  prompts beyond the 8,192-token limit are explicitly excluded rather than
  silently truncated. Source snippets use the upstream 6,000-character clipping
  template and that transformation is recorded.
- Two concurrent inference processes produced GPU utilization samples of
  **81%, 94%, and 100%**, using approximately **52–54 GB GPU memory**. These are
  momentary samples, not a whole-allocation efficiency or speedup estimate.
- The hosted-agent collector ended with five complete attempts and four incomplete
  attempts. A provider prompt-rendering rejection surfaced through CLI events
  rather than proxy events and was incorrectly treated as an integrity halt.
  Structured CLI provider-error capture is now fixed locally; relevant checks
  pass. Its outcomes remain a different dataset from teacher preferences.

The initial allocation was **job 1073806**, GH-dev node `c642-002`, with **72 ARM
CPU cores** and a GH200 reporting **97,871 MiB** GPU memory. That allocation has
ended; the previously discussed 144-core GG hardware is a different
node type. All computation runs inside Slurm steps, not on the login node.

When the collector exited, Slurm closed its allocation and cancelled the attached
GPU steps. **168 local-checkpoint judgments and 120 public judgments were saved,
with zero parse failures.** Independent GPU batch **job 1073926** was submitted
to GH-dev for two hours with source version 4 and explicit resume support. It
completed successfully with 311 checkpoint judgments and 6,840 public judgments
(two public parse failures). Fifteen oversized public prompts were excluded.
It owned its allocation and did not depend on an SSH session or the collector's
lifetime. The subsequent audit and small-model fit are documented in
[TEACHER_STUDENT_RESULTS.md](TEACHER_STUDENT_RESULTS.md).

## Method dispositions

| Method | What actually runs | Boundary or limitation |
|---|---|---|
| Aider repository map | Unmodified RepoMap symbol ordering and token-budgeted map | Local source snapshots; common candidate files, not the complete repository graph. Exposes ordinal order, not raw PageRank values. Signature maps differ from source-body packs. |
| CICL deterministic | Actual graph, hybrid retrieval, heuristic scorer and selector, with no gold labels or outcome history | Not an LLM, despite the counterfactual terminology. Syntactic reference edges are approximate. |
| CICL learned judge | Actual released LoRA on its pinned Qwen3.5-9B base, batched on GPU | Model-predicted action/outcome judgments are weak supervision. They are not measured intervention effects. Visible context is not encoded by this upstream prompt. |
| Self-Correcting RAG MMR | Actual upstream selector | BM25 relevance and lexical TF-IDF substitute for the paper's embedding pipeline. This is component reuse, not full reproduction. |
| Self-Correcting RAG MMKP | Actual released selector | Released reconstruction discards the computed DP optimum and greedily selects by cluster. A regression fixture demonstrates a suboptimal result. Do not describe this output as optimal knapsack selection. |
| Repoformer | Audited source and located personal-reproduction checkpoint | Required StarCoder tokenizer returned HTTP 401. Its completion gate also needs FIM completion state, not a bug-search query. Not run. |
| Context as a Tool / SWE-Compressor | Paper inspected | No verified runnable code/checkpoint release located. A history-management policy requires its own evaluation. Not run. |

Source revisions are locked in `runs/teacher-lab/upstream-lock.json` and in every
deployed source archive. Individual deployed upstream files have SHA-256
manifests. The base model revision is
`c202236235762e1c871ad0ccb60c8ee5ba337b9a`; the CICL adapter revision is
`f9c9ecf6c114a368fc89c6a56ba2b631177a282d`.

## Training data contract

Keep these targets distinct:

1. **Native teacher preference:** file/symbol ordering, candidate scores,
   selected sets, budgets, transformations, and method-specific score components.
2. **Public relevance labels:** benchmark qrels, stored separately from model
   inputs. Original corpus identifiers can contain positive/negative labels;
   teachers receive hashed candidate identifiers instead.
3. **Behavioral labels:** which exposed source the hosted agent actually reads.
   These come from trajectories and do not imply an insertion was beneficial.
4. **Intervention outcomes:** actual randomized delivery, independently graded
   correctness, complete resource accounting, and assignment metadata. These
   remain the only direct training evidence for insertion utility.

The first 15 published benchmark candidates are used without injecting extra
positives. However, the benchmark itself contains constructed positive/negative
candidate sets, and its published order includes positive-first identifiers.
Do not use original position or corpus identifier as a learned feature. Native
order-sensitive selectors need a label-blind permutation control before any
benchmark accuracy claim. No such accuracy claim is made here. This is also not
an untouched test set: upstream teachers may have trained on the benchmark.

Source hashes, exact prompts/responses, parse failures, input-length exclusions,
selection budgets, and model revisions are logged. Failed or missing judgments
are not converted into negative labels. Exact source-range overlap is checked
only where ranges are actually known; benchmark excerpts without line provenance
are explicitly marked as having unknown ranges.

## Remote artifacts

All paths are relative to `~/run_ext_mega/contextfish`:

- `results/teacher-lab-gpu-v1/cpu/`: local checkpoint comparison and candidates.
- `results/teacher-lab-gpu-v1/gpu-judge/`: local checkpoint GPU judgments.
- `results/public-rr-teachers-v2/comparison/`: corrected public comparison,
  candidate bodies, qrels and dataset provenance.
- `results/public-rr-gpu-v1/judge/`: batched public GPU judgments and join keys.
- `results/public-rr-gpu-v1/gpu.csv`: sampled GPU utilization/memory/power.
- `results/utility-1073806/`: existing randomized real-agent continuation data.
- `results/gpu-teachers-1073926/`: independent resuming GPU campaign.

`public-rr-teachers-v1` is superseded: missing corpus titles were initially
mapped to a common unknown path, causing the common overlap guard to reject
unrelated excerpts. Version 2 extracts actual paths where available and marks
unknown line ranges explicitly. Preserve version 1 for audit, exclude its
selections from training.

Model weights, CUDA dependencies and benchmark downloads live on node-local
`/tmp`, with successful-run cleanup. The public GPU runtime hardlinks the pinned
weights and installed environment from the first runtime, avoiding another
large download. Small result logs and provenance remain in the project folder.

## Next decisions

1. Audit completed GPU judgments for parse quality, score collapse, factual
   errors and disagreement with cheap rankers. JSON validity alone is insufficient.
2. Run permutation controls for order-sensitive selectors, preserving the same
   candidate pools. Keep public benchmark labels outside all teacher prompts.
3. Train a small source-aware student on these explicitly typed labels; compare
   it to the strongest inexpensive baseline on grouped held-out queries/repos.
   Choose model capacity to match independent tasks rather than repeated prompts.
4. Continue randomized real-agent insertions to determine whether any selection
   eliminates downstream work without reducing correctness. Do not report a
   teacher-agreement gain as an agent-efficiency gain.

GPU work is bounded by its Slurm step and allocation time limits. Results flush
after every batch; an interrupted campaign retains completed judgments. Version
4 supports `--resume-from`: it checks model revisions and prompt protocol, verifies
exact prompt hashes/text, copies valid prior judgments into a fresh output, and
generates only the remaining prompts. Filling all CPU cores with repeated fits on these small datasets would
not increase the amount of independent training evidence.

Local integrity verification:

```sh
runs/teacher-lab/venv/bin/python -m unittest tests/test_teacher_lab.py -v
```
