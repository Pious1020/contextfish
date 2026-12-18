# Search-intent repair: development screen

2026-10-15. **The evaluator is not validated or finished.** The trained relevance
model is unchanged. This repair adds a deterministic admission/selection baseline
and fixes evidence bookkeeping; it does not train causal utility or interactions.

## Concrete defects repaired

The old runtime let every function in a search-hit file compete. An explicit
`def ichunked` search therefore supplied `chunked` instead. Path-only globs could
supply unrelated functions such as `resolve_redirects`. The old visibility
filter also pooled source-line strings across files, so common code in another
file could suppress unseen evidence. Finally, execution-environment boilerplate
was included in runtime relevance features although training used issue prose.

The separate `matched-search-definition-v2` baseline:

- Admits spans containing an actual line hit; path-only globs defer.
- Prioritizes exact queried definitions over incidental mentions.
- Supplies up to two explicitly queried definitions; otherwise one matched span.
  It does not fill unused budget with unrelated functions.
- Requires the same path, line numbers, and unchanged line text to discount
  already visible evidence. The trained selector also receives this bookkeeping
  fix, without changing its weights or feature protocol.
- Uses issue prose for selection while preserving the full agent prompt.
- Keeps exact original-source hashes and the 1,500-token rendering guard.

The baseline still lacks semantic utility, learned complementarity, a calibrated
abstention gate, and a complete repository dependency model. Non-function search
hits can produce bounded module ranges. The pool is restricted to Python and
the first 15 admissible hit files. A correct search hit is not automatically a
useful insertion.

## Verification and provenance

47 focused checks pass across search admission, visibility, artifact integrity,
source/rendering budgets, provider payloads, timeout auditing and training splits.
The 73-query held-out ranking test was not retuned or rerun.

`runs/teacher-training/intent-repair-replay-v3/report.json` replays 13 recorded
development searches. Explicit `def ichunked` searches now supply `ichunked`;
the unrelated broad-glob selections defer. This uses source-snapshot replay,
not restored full checkpoints or new agent outcomes. Source hashes of previously
selected files match the archived snapshots. No future reads, patches or grades
are selection inputs. Replay v1 is invalidated by a temporary-path normalization
bug; v2 predates allowing two explicitly queried definitions. Retain both as
superseded artifacts, not evidence.

The repaired source bundle is `student-agent-source-v4.tgz`, containing 96
manifested files, independently hash-verified after upload to Vista. Archive SHA:
`ccfedd35a1de7c02d8a474c15ba33ee10bfda73d007e4184ce81347dee3dba66`.
The frozen learned artifact remains
`d58d3f12723327c1ebffaf412441b7b82ea88db083e708aba2bc32ac9c69a65b`;
the intent baseline does not use its predictions.

## Real-agent checks

The first LongCat control attempt encountered explicit HTTP 429 / free usage
quota exhaustion on its fifth provider request and halted the queue. Its
partial usage is unknown in total. Treat it as provider-unavailable, not an
evaluator failure or a completed cost comparison.

Muse Spark was explicitly selected for a separate protocol, with no automatic
fallback: `opencode/muse-spark-1.3-contributor-free`, OpenCode 2.0.29. Each host
runs control versus repaired intent selection on the same two reused issues,
with one 240-second attempt per arm/task. These are full-task policies, **not
identical checkpoint forks**. Hosts have different prompts/environments and
must be reported separately. Independent graders restore protected tests.

Local evidence: `runs/teacher-training/intent-repair-muse-v1/`.
Vista job: **1074963**, completed. Evidence was copied to
`runs/teacher-training/student-agents-1074963/`; all four attempts passed a
second local audit of the raw provider/session evidence. The result archive SHA
is `fb5dedf503df5e4422d75a455e311c6595bb8066980e509a256aedd172a4cb2e`.
These are evaluation attempts, not additional neural training.

All four local attempts completed, passed independent grading, and have complete
usage. Local model calls were:

| Task | Control | Repaired intent | Was source inserted in treatment? |
|---|---:|---:|---|
| more-itertools-1304 | 11 | 12 | Yes, two queried definitions |
| Requests-2148 | 19 | 19 | No; the agent never used native search |

Both supplied iterator function ranges were then read again before editing.
Thus fixing selection alone did not demonstrate the intended avoided-work
mechanism. The Requests treatment's lower raw token total cannot be attributed
to insertion: it received none. Additional outcomes must retain all costs
and failed/censored attempts. The system prompt and read tool encourage direct
inspection; no hard requirement to call `read` before editing was found in the
captured edit schema. Rereads do not establish why the model chose to verify.

The separate Vista repeat also completed with all four patches passing and
complete usage. Its model-call counts were:

| Task | Control | Repaired intent | Was source inserted in treatment? |
|---|---:|---:|---|
| more-itertools-1304 | 14 | 18 | Yes, one queried definition; read again |
| Requests-2148 | 17 | 19 | Yes, one source span |

Across the eight new Muse attempts there is no model-call saving. These small,
reused-task, full-policy comparisons cannot establish a general causal effect
or correctness parity. They also do not justify training a larger model or
shipping this attachment policy. Reports retain the complete cached/uncached
input and output vectors rather than treating token totals as provider prices.

## Reproduction

From the repository root, using the existing teacher-lab virtual environment:

```sh
PYTHONPATH=src:. runs/teacher-lab/venv/bin/python -m pytest -q \
  tests/test_search_intent_selector.py tests/test_student_selector.py \
  tests/test_opencode_probe.py tests/test_teacher_student.py

PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  runs/teacher-lab/venv/bin/python -m bench.teacher_lab.agent_pilot \
  --project runs/teacher-training \
  --artifact runs/teacher-training/local-fit-v1/models/logistic-relevance-0.1.joblib \
  --artifact-sha256 d58d3f12723327c1ebffaf412441b7b82ea88db083e708aba2bc32ac9c69a65b \
  --output runs/teacher-training/NEW-UNUSED-OUTPUT \
  --query-gated --policies control intent \
  --model opencode/muse-spark-1.3-contributor-free
```

No default CLI selector is changed. Do not train a larger relevance model on
these two issues or count test passes as evidence of efficiency. Before scaling,
the next experimental requirement remains reproducible checkpoint comparisons
showing that a context intervention removes real downstream work. If repeated
search-output attachment is ignored, test the tool/read boundary explicitly
rather than relabeling relevance scores as utility.
