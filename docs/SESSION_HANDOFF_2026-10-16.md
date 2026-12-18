# Clean shutdown / next-session handoff

Saved 2026-10-16 before the 01:00 CDT SSH cutoff, at the user's request to stop
new work and close cleanly. The full M0–M7 goal is unfinished; do not mark it
complete. The submitted Slurm jobs should continue independently of this agent
and SSH. No further local hosted continuations or new campaigns were launched
during shutdown.

User requirements remain: an actual 4–6M source-aware bundle network, attributed
Stockfish-derived context engine, repeated post-search decisions from the start,
at least 25% lower full-attempt cached-plus-uncached input on **each** task with
correctness preserved, and at most 10 seconds per complete invocation. The older
100 ms warm target is a stretch target. Neither efficiency nor the whole-call
deadline guarantee has been demonstrated.

The model has **4,640,070 parameters**. Source representations and weak relevance
are trained; pair/state/outcome heads remain unrefined. Latest weak checkpoint:
`runs/neural/weak-body-relevance-fit-v1/best.pt`, model SHA256
`75c58ac77bea82e8ece4556357389aceddf0dd279cac86a13015417b5d1adaef`.
Source training and weak labels do not substitute for randomized utility data.

The final change adds `src/contextfish/neural/render_costs.py` and uses it from
`runtime.py`. It counts exactly at proven cl100k pretokenizer boundaries before
header line numbers, retains whole-render fallback for unrecognized patterns,
and caches with source/range/path/pins/budget/tokenizer/render identities. Frozen
pilot policy/source files were not altered by this latency optimization.
The unchanged contract remains the exhaustive reference. All 23,773 feasible
bundles on the real 32-candidate SQLglot checkpoint match exactly. Measured
export/feasibility/engine/search: 600 ms cold; warm samples 378/377/371 ms.
Model loading: 166 ms. Retrieval/indexing/imports excluded; tests ran concurrently.
Full suite: `.venv/bin/python -m pytest -q` → **309 passed in 29.38s**.
The 10-second whole-call deadline/fallback still needs implementation.

Pilot campaign `runs/neural/mechanism-pilot-outcomes-v3/progress.json` is stopped:
22 recorded slots, 21 training-admissible fully audited outcomes, nine independent
passes, one censored attempt, and 42 untouched slots. It is **not a completed
64-continuation pilot**. Utility tranche remains **0/1,024** and confirmation
**0/480**. Do not report source fitting or these development attempts as an
efficiency result.

The censored record is
`runs/neural/mechanism-pilot-outcomes-v3/PyCQA__pyflakes-668/branch-00/summary.json`:
the 180-second continuation deadline interrupted the 20th dispatched request;
terminal usage/native parity is incomplete. Preserve the record, grade, usage
and original randomized slot. Review provider health/accounting before running
remaining untouched slots; do not automatically repeat the censored attempt or
reinterpret it as complete. Complete 20-call policy stops, including coding
failures, were separately audited by `bench/neural/pilot_endpoints.py` and kept.
Frozen collection:
`runs/neural/mechanism-pilot-frozen-pairs-v4/collection.json`, SHA256
`06b2fa334f594f7944ab3a123bdcbc396b8f892846c79e66e61b0adcd296c635`.
Runtime protocol strata and previous outcomes remain distinct and immutable.

All remote work remains under
`/home1/11613/archishman770/run_ext_mega/contextfish` on
`archishman770@vista.tacc.utexas.edu`. Latest shutdown check: all jobs pending;
pending means **no new GPU/overnight updates have happened yet**.

| Job | Purpose / durable output |
| --- | --- |
| **1075254** | Eight-hour `gg` source expansion, CPU thread throughput check, two fixed seeds × three epochs plus weak relevance. Immutable source `neural-overnight-85c1a214ff84`. Results: `results/neural-overnight-1075254/`; log `neural-overnight-1075254.log`. Recovery every 1,000 updates; 10 GB retention guard. |
| **1075187** | Thirty-minute `gb` GPU comparison on frozen existing corpus. Immutable source `neural-gpu-a3ab43b66cbb`. Pinned ARM PyTorch 2.8/CUDA 12.9, no CPU fallback; inspect actual GPU utilization/updates before claims. |
| **1075175** | Failure-dependent `gh,gh-dev` fallback for 1075187. If the primary succeeds, cancel this dependency-only fallback when access resumes. |

The CPU/source and GPU bundles, corpus, licenses, completed CPU and weak
checkpoints already have remote checksum verification receipts in
`docs/evidence/neural/` and `runs/neural/`. Queued source trees must not be changed.
No new environment-qualification campaign was launched at shutdown.

On resuming: inspect Slurm status/results once, verify checkpoint/corpus/model
hashes and resource logs, then review the censored pilot record and finish the
untouched mechanism slots. Only audited forks justify the 1,024-outcome tranche.
Refine/calibrate utility heads, enforce continuation-policy support, finish the
whole-call deadline, lock untouched confirmation identities, and then run the
four-policy confirmation. Keep negative results and per-task target misses.

All repository files were untracked at shutdown; no Git commit was created.
Use saved file/content hashes for current provenance. The existing long-running
user OpenCode service was left alone; campaign worker processes had exited.
