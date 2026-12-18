# Implementation and evaluation status

Current neural work (2026-10-15) is tracked separately in
[NEURAL_IMPLEMENTATION_STATUS.md](NEURAL_IMPLEMENTATION_STATUS.md): a 4,640,070
parameter model, initial source-only training, and an attributed C++ context
engine are implemented. Outcome refinement and the new agent evaluation are
still pending. The historical results below retain their original scope/date.

Updated 2026-10-13. The literal chess experiment passes 78 Python tests, including tests against the installed Stockfish engine, plus four benchmark-summary checks. Its 16 real-agent attempts all passed grading, but Stockfish used 19.8% and 23.8% more total tokens than greedy on the two development issues. The Rust core previously passed 14 tests and is unchanged in this experiment. [CHESS_MAPPING_EXPERIMENT.md](CHESS_MAPPING_EXPERIMENT.md) documents the new optional selectors, measured results and remaining semantic gap. The earlier [repeated evaluation](REPEATED_EVAL_REPORT.md) completed 32 real-agent attempts: all passed grading, but token results were mixed. Those historical results are preserved separately.

## Delivered

- Installable Python CLI: `index`, `pack`, `bench`, and `doctor`.
- Git-aware, hashed source index with Python AST and C/C++ Tree-sitter spans plus bounded text fallback. It never imports target repository code. Verified warm caches reuse unchanged extraction; source bytes are checked before delivery.
- Task/diagnostic retrieval, explicit whole-file pins, overlap conflicts, conservative resolved-import relationships, and inspectable reasons. Dynamic or ambiguous links remain unknown.
- Independent Rust scorer with static rank, marginal greedy, and bounded beam selection. Beam uses add/swap/linked-pair moves, successor/node and deadline limits, and a valid greedy incumbent.
- Optional literal chess encoder with Stockfish UCI search, a material-only control and a feature-blind control. Legal captures map to snippets, with constraints and exact rendered budgets enforced externally. The existing Stockfish weights are used unchanged; they have not been trained on code. This capture tournament does not yet transpose a complete context-management game.
- Exact complete rendered-block token counting for the configured local encoding, mandatory-budget errors, source hashes, JSON provenance, and a replayable compact selector request.
- External JSON and authenticated Codex CLI adapters, isolated base snapshots without upstream history, patch capture, fresh-checkout grading, protected test restoration, raw usage preservation, failed-attempt records, and A/B/C summaries.
- Source/wheel builds, Linux/macOS CI configuration, install instructions, synthetic fixture, and a reproducible real historical issue smoke.
- A frozen **candidate** roster of 40 SWE-bench Lite issue/base-commit tasks: 10 development tasks and 30 repository-disjoint held-out tasks. Environment eligibility and official grading remain unverified; this is not an executed pilot.

## Initial verification

Python: 44 tests passed. Rust: 11 tests passed, including 40 seeded tiny exhaustive comparisons. Rust formatting passed. A wheel installed in a fresh virtual environment outside the source checkout and packed source from both the toy fixture and the real repository. Rust sources are included in the wheel; Cargo is required for first build unless `CONTEXTFISH_CORE` is supplied.

On the more-itertools base snapshot (36 indexed files, 1,851 snippets), measured cold indexing was 0.330s. Five warm runs per selector had median packing times of 0.283s greedy and 0.293s beam; nearest-rank p95 was 0.435s and 0.295s. The first Rust bootstrap build took about five seconds and is preserved separately. These are small-machine measurements, not general performance guarantees. See [warm-performance.json](evidence/warm-performance.json).

## Initial coding evaluation results

Both checks used GPT-6 Luna at maximum reasoning, with one attempt per arm. All generated patches passed independent grading. These are development smoke runs, not a randomized or held-out estimate of gains.

| Check | Ordinary input / output | Greedy input / output | Beam input / output |
| --- | ---: | ---: | ---: |
| Synthetic divide-zero fixture | 76,467 / 493 | 78,161 / 454 | 77,403 / 452 |
| Historical more-itertools #1304 | 156,664 / 3,175 | 309,070 / 3,606 | 252,730 / 4,816 |

The real check uses [more-itertools issue #1304](https://github.com/more-itertools/more-itertools/issues/1304) at base commit `790bb0bb2c03e7a07282e5f16f4b1fde35b8fcf5`. At that base, all 932 original repository tests passed (five skipped), while the external boundary grader reproduced one failure and two errors. Generated patches passed the four additional boundary checks and the original suite. Original tests/configuration were restored before independent grading. The grader is kept outside agent checkouts.

Greedy injected 7,783 locally counted context tokens; beam injected 7,942, within the common 8K budget. Beam's total provider input was 18.2% lower than greedy, but still 61.3% higher than ordinary search; greedy was 97.3% higher than ordinary. **Neither context strategy demonstrated input-token savings versus the ordinary agent on this task.** One observation cannot establish a reliable difference or explain its cause.

Cached input is included in provider input totals, with separate cache counts preserved. No dollar-cost comparison is claimed because no price schedule was configured. Provider system/tool context is included in total usage and is much larger than the initial pack. A smaller initial pack does not imply a cheaper complete attempt.

Raw logs and all attempt artifacts remain under `runs/codex-smoke/` and `runs/more-itertools-1304/` (Git-ignored). Portable summaries, exact context blocks, patches, and independent test logs are preserved in [codex-smoke.json](evidence/codex-smoke.json) and [more-itertools-1304.json](evidence/more-itertools-1304.json). These runs occurred during integration, so the record distinguishes their starting pipeline hash from exact saved inputs/outputs. Historical per-attempt timing excludes pack preparation; separate pack timings and whole-sweep timing preserve that overhead. The final runner includes preparation in attempt elapsed time.

## Remaining evaluation gates

The roster at `bench/manifests/pilot.issue-only.json` binds SWE-bench Lite revision `6ec7bb89b9342f664a54a6e0a6ea6501d3437cc2`. Development repositories are Requests and pytest; held-out repositories are Django, SymPy, and Sphinx. Only task IDs, issue text, repository locators, and base commits enter the task records. Reference patches, test patches, and evaluation labels are absent. Source provenance is in [pilot-source.json](evidence/pilot-source.json).

Before executing the 270 held-out attempts, reproduce task failures in pinned environments, wire the official SWE-bench grading harness, pin runner/model/image identities, and establish enforceable resource ceilings. Docker is unavailable locally, and official-harness integration and task environment preflight have not been completed. The issue-only roster is explicitly prevented from launching ungraded coding agents through the native runner.

The current Codex adapter enforces wall time but cannot hard-enforce total provider-token or internal-turn limits. It records requested limits, actual observed exceedances, and missing usage. This is sufficient for smoke checks, but does not fulfill the proposed pilot's common hard ceilings. Native test execution also provides no container isolation.

The next experiment should diagnose candidate noise and bundle usefulness on development tasks, including smaller pack budgets and source-coverage checks, before a frozen held-out run. The current scorer is a heuristic. No learned evaluator, NNUE network, automatic conversation eviction, or agent-specific integration is included. Greedy stays the default.
