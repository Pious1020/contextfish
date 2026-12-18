# Repeated real-agent development evaluation

2026-10-13. **32 actual Codex attempts completed; all 32 passed independent grading.** Two real historical issues, four context arms, four repeats per arm. The results are mixed and do not establish a reliable efficiency advantage.

## Design and grading

GPT-6 Luna with maximum reasoning, Codex CLI 0.162.1, an 8,000-token initial-pack ceiling, 120-second agent wall-time limit and 90-second grading limit. Each arm occupied each run position once per task. The two task runners overlapped, so runtime comparisons may share machine/service load. Every attempt started from a fresh base archive without upstream history; patches were graded in another fresh snapshot after restoring protected tests/configuration. Ordinary agents had no Contextfish pack; all agents could search, read and edit normally.

- **more-itertools #1304:** frozen base `790bb0bb2c03e7a07282e5f16f4b1fde35b8fcf5`; four external boundary tests and 931 discovered original tests passed for every submitted patch.
- **Requests #2317:** frozen base `091991be0da19de9108dbe5e3752917fea3d7fdc`; native Python 3.9.6/pytest 7.4.4 adaptation. Five external test methods, including byte/text methods and payload preservation, plus 36 network-free upstream tests passed for every patch. The pristine-base preflight failed 11 boundary subtests while the original offline subset passed. No live-network Requests suite was run.

These are development measurements, not official SWE-bench scoring or held-out evidence. The Requests task came from the frozen development roster, with a common runtime note appended. The formal issue-only pilot roster and its grading guard were preserved. The design note was recorded after the more-itertools run began; it is not a formal preregistration. Runner inputs were frozen and hashed at each launch. Earlier single-attempt runs are excluded from this batch.

## Complete-attempt usage

Provider total tokens are input plus output; cached input is included in input and is not added again. Both sums and medians retain every attempt. No missing usage, timeouts or infrastructure failures occurred. The change column compares the sum of four complete attempts with the ordinary arm on the same issue.

| Issue | Arm | Solved | Pack tokens | Median total tokens | Total-token range | Sum change vs ordinary |
|---|---|---:|---:|---:|---:|---:|
| more-itertools | ordinary | 4/4 | — | 186,847.5 | 158,696–274,545 | +0.0% |
| more-itertools | rank | 4/4 | 7844 | 182,003.0 | 144,975–320,710 | +2.8% |
| more-itertools | greedy | 4/4 | 7732 | 261,577.0 | 216,581–319,805 | +31.3% |
| more-itertools | beam | 4/4 | 7853 | 241,970.0 | 150,608–303,153 | +16.2% |
| requests | ordinary | 4/4 | — | 256,046.5 | 192,682–340,940 | +0.0% |
| requests | rank | 4/4 | 7833 | 248,478.5 | 210,012–278,529 | -5.8% |
| requests | greedy | 4/4 | 7818 | 249,892.0 | 177,029–284,586 | -8.1% |
| requests | beam | 4/4 | 7847 | 237,962.0 | 176,660–320,518 | -6.9% |

**Interpretation:** On more-itertools, rank, greedy and beam used 2.8%, 31.3% and 16.2% more total tokens across their four repeats. On Requests they used 5.8%, 8.1% and 6.9% fewer. The directions differ across issues and individual repeats. All tasks were easy enough for ordinary search to solve; repeated trajectories do not increase the number of independent issues beyond two.

## Uncached input and runtime

Token counts alone do not determine dollar cost. Uncached input and output have separate price implications; no price schedule was supplied. Runtime is also a separate outcome: the Contextfish arms were generally quicker in this batch despite mixed token results. Attempt time includes pack preparation and independent grading; agent time excludes those. Neither includes the batch-level source clone.

| Issue | Arm | Median uncached input tokens | Median output tokens | Median agent seconds | Median attempt seconds |
|---|---|---:|---:|---:|---:|
| more-itertools | ordinary | 21,265.5 | 3,388.0 | 42.37 | 51.44 |
| more-itertools | rank | 23,854.0 | 2,841.0 | 34.00 | 43.62 |
| more-itertools | greedy | 26,893.5 | 3,387.5 | 39.18 | 48.79 |
| more-itertools | beam | 26,414.0 | 2,214.0 | 27.21 | 36.90 |
| requests | ordinary | 27,248.5 | 3,017.5 | 40.61 | 41.61 |
| requests | rank | 35,352.5 | 2,524.5 | 31.66 | 33.79 |
| requests | greedy | 27,403.0 | 2,841.0 | 34.96 | 37.27 |
| requests | beam | 26,084.5 | 2,512.0 | 38.07 | 40.32 |

The JSON additionally retains input/cached/output distributions and paired task/repeat token changes. Pairing matches task and repeat number; model random seeds are not controlled. Four repeats are insufficient for a stable gain estimate. Token/turn ceilings remain unenforced by this CLI adapter; wall time is enforced. These runs test initial context injection, not live conversation eviction.

## A scoring failure despite passing patches

A post-hoc check of Requests uses the exact expression already quoted in its public issue: `builtin_str(method)`. The index contains three spans with this expression; each 128-candidate pool contains two. **None of the rank, greedy or beam packs includes the expression.** They keep the `Session.request` signature instead of the body. Some packs also select license text because generic query words match it. The agents still solve the task using ordinary tools. This demonstrates why task success alone cannot validate the selector and why optimizing our current utility score can miss useful code.

The [literal diagnostic](evidence/repeated-eval/requests-literal-diagnostic.json) is explicitly post-hoc, narrow, and development-only; it is not a complete gold-context annotation or a causal token-impact estimate. No upstream reference fix was inspected to write the grader. The previously failed Stockfish source-evidence check remains separate and unresolved.

## Provenance and artifacts

The pipeline source hash stayed `5680058025e011bc7301094c016ea873a74b207fdf4ba68bbb910660011489b3` throughout both runs. Frozen manifest/config/grader hashes were rechecked after completion. Candidate-problem fingerprints were identical across all selectors and repeats within each issue. Every selector emitted the same pack text and token count in all four repeats. All 32 patch/context/grading artifacts were copied and hashed; upstream source license notices accompany the snippets. Raw provider logs remain under Git-ignored `runs/repeated-eval/`.

- [Batch design and input hashes](evidence/repeated-eval/design.json)
- [All records, distributions, and paired comparisons](evidence/repeated-eval/results.json)
- [Requests pristine-base preflight](evidence/repeated-eval/requests-preflight.json)
- [Frozen inputs, source notices, contexts, patches and grading logs](evidence/repeated-eval/)

The analysis tests passed four checks covering retained failures, missing usage, task/repeat pairing and duplicate rejection. No Contextfish implementation changes were made during this evaluation.

## Useful transfers for the next iteration

[Transferable methods](TRANSFERABLE_METHODS.md) examines Fishtest controlled comparisons, Optuna parameter tuning, search relevance/diversity evaluation, pretrained rerankers, representative-subset objectives, exact solver oracles, contextual bandits and cache admission. These are proposals, not integrated components or measured improvements. The most immediate scoring experiment is a bounded relevance reranker plus independent evidence evaluation; the most direct Stockfish-related evaluation transfer is the Fishtest experimental loop.
