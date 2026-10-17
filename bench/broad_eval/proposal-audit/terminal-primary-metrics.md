# Terminal primary metrics audit

This report includes all 145 primary Phase A/B attempts across 29 eligible tasks. Phase C is excluded because all 30 agent processes failed quota with no usage; three passing graders were on partial patches. This is a native agent campaign, not an official SWE-bench result.

## Reconciliation

- Phase A: 87/87 records; Phase B: 58/58 records.
- Model usage observed on 143/145 attempts; missing on two timed-out SymPy 13043 attempts: ordinary in A and spans in B. Missing usage remains null.
- Raw token projections: 143/143 match; Codex log audits: 143/143 match; token arithmetic errors: 0.
- Independently recomputed per-arm total-token aggregates match the summaries for all five arms; cross-phase pair ratios, usage-pair counts, and solve discordance match the cross-phase report for all six A/B arm pairs.

## All-attempt results

| Phase | Arm | Solves / attempts | Agent failures / timeouts | Total model tokens observed / planned | Cached input observed sum / count | Agent wall sum (s) | Pack tokens | Pack time sum (s) | Benchmark elapsed sum (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| phase-a | greedy-focus-global | 18/29 | 0 / 0 | 14,148,754 (29/29) | 12,558,848 (29/29) | 2,349.72 | 56,746 | 1,287.34 | 3,988.33 |
| phase-a | greedy-structure | 16/29 | 0 / 0 | 13,353,154 (29/29) | 11,928,832 (29/29) | 2,182.56 | 55,275 | 631.15 | 3,141.59 |
| phase-a | ordinary | 18/29 | 0 / 1 | 12,359,745 (28/29) | 11,007,488 (28/29) | 2,131.53 | n/a | n/a | 2,452.04 |
| phase-b | greedy-semantic_v3 | 16/29 | 0 / 0 | 12,430,409 (29/29) | 11,089,408 (29/29) | 2,034.55 | 55,254 | 879.77 | 3,263.88 |
| phase-b | greedy-spans_v3 | 16/29 | 0 / 1 | 14,036,404 (28/29) | 12,628,736 (28/29) | 2,353.76 | 55,210 | 653.81 | 3,362.89 |

Cached input is included in input tokens, not added as a separate token cost. Pack counters are separate from model tokens. Benchmark elapsed starts before checkout/snapshot and ends after independent grading; it is not pure user completion time. Agent wall excludes checkout, pack preparation, and grading. Pack timing excludes tokenizer initialization and import startup.

## Common-usage comparison against ordinary

This is an independent check of the lead table on the same 28 usage-complete tasks for every candidate; SymPy 13043 is omitted because ordinary and spans usage are unavailable after timeout. The primary all-task solve and timing denominators remain 29. Token and uncached-input percentages use ratios of sums across the same 28 task pairs.

| Candidate | Solves / 29 | Total-token change on 28 common tasks | Uncached-input change on 28 common tasks | Agent-wall change on all 29 | Benchmark-elapsed change on all 29 |
|---|---:|---:|---:|---:|---:|
| greedy-structure | 16/29 | +5.1556% | +0.3005% | +2.3940% | +28.1217% |
| greedy-focus-global | 18/29 | +6.4350% | +9.2746% | +10.2366% | +62.6536% |
| greedy-spans_v3 | 16/29 | +13.5655% | +3.5267% | +10.4260% | +37.1466% |
| greedy-semantic_v3 | 16/29 | -2.8127% | -5.0008% | -4.5497% | +33.1090% |

## Paired comparisons

Solve discordance includes all recorded task pairs. Token ratios use only pairs with total-token usage observed on both sides; missing usage is never imputed. Ratios are ratios of sums, with the median task-level token change shown separately. Single attempts are descriptive; there are no significance claims.

| Left → right | Solves left-only / right-only / both / neither | Total-token usage pairs / 29 | Total tokens right/left | Median per-task token change | Agent wall right/left | Benchmark elapsed right/left | Pack seconds right/left |
|---|---:|---:|---:|---:|---:|---:|---:|
| phase-a ordinary → phase-a greedy-structure | 2 / 0 / 16 / 11 | 28/29 | 1.052 | 7.0% | 1.024 (29/29) | 1.281 (29/29) | n/a |
| phase-a ordinary → phase-a greedy-focus-global | 1 / 1 / 17 / 10 | 28/29 | 1.064 | 5.1% | 1.102 (29/29) | 1.627 (29/29) | n/a |
| phase-a greedy-structure → phase-a greedy-focus-global | 0 / 2 / 16 / 11 | 29/29 | 1.060 | -1.3% | 1.077 (29/29) | 1.270 (29/29) | 2.040 (29/29) |
| phase-b greedy-spans_v3 → phase-b greedy-semantic_v3 | 1 / 1 / 15 / 12 | 28/29 | 0.856 | -11.3% | 0.864 (29/29) | 0.971 (29/29) | 1.346 (29/29) |
| phase-a ordinary → phase-b greedy-spans_v3 | 2 / 0 / 16 / 11 | 28/29 | 1.136 | 11.9% | 1.104 (29/29) | 1.371 (29/29) | n/a |
| phase-a ordinary → phase-b greedy-semantic_v3 | 2 / 0 / 16 / 11 | 28/29 | 0.972 | -5.1% | 0.955 (29/29) | 1.331 (29/29) | n/a |
| phase-a greedy-structure → phase-b greedy-spans_v3 | 0 / 0 / 16 / 13 | 28/29 | 1.080 | 6.8% | 1.078 (29/29) | 1.070 (29/29) | 1.036 (29/29) |
| phase-a greedy-structure → phase-b greedy-semantic_v3 | 1 / 1 / 15 / 12 | 29/29 | 0.931 | 3.4% | 0.932 (29/29) | 1.039 (29/29) | 1.394 (29/29) |
| phase-a greedy-focus-global → phase-b greedy-spans_v3 | 2 / 0 / 16 / 11 | 28/29 | 1.067 | 1.3% | 1.002 (29/29) | 0.843 (29/29) | 0.508 (29/29) |
| phase-a greedy-focus-global → phase-b greedy-semantic_v3 | 2 / 0 / 16 / 11 | 29/29 | 0.879 | -14.3% | 0.866 (29/29) | 0.818 (29/29) | 0.683 (29/29) |

## Cross-phase sensitivity excluding Sphinx 10325

The Phase A and B frozen task diagnostics and task wording differ for Sphinx 10325. The sensitivity view excludes that one task; the full 29-task primary results above retain it. This removes the manifest/task-input mismatch but does not eliminate symbol-order differences present in other candidate pools.

| Left → right | Planned tasks | Usage pairs / tasks | Total tokens right/left | Median per-task token change |
|---|---:|---:|---:|---:|
| ordinary → greedy-spans_v3 | 28 | 27/28 | 1.028 | 8.7% |
| ordinary → greedy-semantic_v3 | 28 | 27/28 | 0.901 | -9.6% |
| greedy-structure → greedy-spans_v3 | 28 | 27/28 | 0.986 | 5.1% |
| greedy-structure → greedy-semantic_v3 | 28 | 28/28 | 0.873 | 2.2% |
| greedy-focus-global → greedy-spans_v3 | 28 | 27/28 | 0.965 | 1.2% |
| greedy-focus-global → greedy-semantic_v3 | 28 | 28/28 | 0.815 | -16.8% |

## Per-repository results by arm

| Phase | Repository | Arm | Solves / attempts | Total tokens observed / attempts | Cached input observed sum | Agent wall median (s) | Pack time median (s) |
|---|---|---|---:|---:|---:|---:|---:|
| phase-a | django | greedy-focus-global | 9/10 | 2,825,216 (10/10) | 2,471,168 | 31.54 | 59.69 |
| phase-a | django | greedy-structure | 9/10 | 2,856,463 (10/10) | 2,512,640 | 40.82 | 28.99 |
| phase-a | django | ordinary | 9/10 | 2,392,934 (10/10) | 2,068,736 | 38.23 | n/a |
| phase-a | sphinx-doc | greedy-focus-global | 4/9 | 5,661,114 (9/9) | 5,074,176 | 76.17 | 15.31 |
| phase-a | sphinx-doc | greedy-structure | 4/9 | 5,408,346 (9/9) | 4,851,968 | 73.84 | 7.82 |
| phase-a | sphinx-doc | ordinary | 5/9 | 5,792,983 (9/9) | 5,200,128 | 71.54 | n/a |
| phase-a | sympy | greedy-focus-global | 5/10 | 5,662,424 (10/10) | 5,013,504 | 107.62 | 53.66 |
| phase-a | sympy | greedy-structure | 3/10 | 5,088,345 (10/10) | 4,564,224 | 58.03 | 26.65 |
| phase-a | sympy | ordinary | 4/10 | 4,173,828 (9/10) | 3,738,624 | 81.85 | n/a |
| phase-b | django | greedy-semantic_v3 | 9/10 | 2,040,581 (10/10) | 1,747,200 | 31.49 | 36.66 |
| phase-b | django | greedy-spans_v3 | 9/10 | 2,911,837 (10/10) | 2,522,624 | 34.71 | 28.31 |
| phase-b | sphinx-doc | greedy-semantic_v3 | 4/9 | 6,107,873 (9/9) | 5,533,696 | 74.92 | 14.97 |
| phase-b | sphinx-doc | greedy-spans_v3 | 4/9 | 6,292,861 (9/9) | 5,774,592 | 59.40 | 8.43 |
| phase-b | sympy | greedy-semantic_v3 | 3/10 | 4,281,955 (10/10) | 3,808,512 | 83.20 | 34.94 |
| phase-b | sympy | greedy-spans_v3 | 3/10 | 4,831,706 (9/10) | 4,331,520 | 97.06 | 28.05 |

## Candidate-pool audit

Immutable snapshot `bench/broad_eval/proposal-audit/pool-consistency.final-ab-20261014T0606Z.json` SHA-256 `857de92528482c2751744e14f847d91a0c6521d6a511f781b5898f22f56346d0` covers all 58 Phase A structure-versus-Phase B spans/semantic task-arm pairs. Reconstruction matched 116/116 indexed pools; exact recorded pool hashes matched on 4/58 pairs, candidate IDs matched on 56/58, and canonicalized-symbol fingerprints matched on 56/58. The report retains original hashes and ordering. Semantic serializes stored `symbols[:24]`, so symbol-order differences are real input differences. Sphinx 10325 additionally differs in task fields and 14 candidate IDs per arm. The semantic document audit compared 3,698 common candidate documents, found 101 differing across 22/29 task pairs; truncation was not checked.

## Limits

- Solve rates retain all 29 eligible tasks per arm, including failed and timed-out agent attempts. Token ratios use observed complete pairs only; the timeout usage records remain missing rather than zero.
- Cached input is a subset of input; input plus output equals total. Pack token/time measurements are separate.
- Benchmark attempt elapsed includes checkout/snapshot and independent grading. Agent wall excludes setup and grading; pack timing excludes tokenizer initialization and import startup.
- Arm order rotated across tasks; pair orientation is normalized in this audit. One attempt per task is descriptive and does not support confidence or significance claims.
- The experiment used native task adaptations from Django, SymPy, and Sphinx, not the official SWE-bench evaluation.
- Phase C has 30/30 recorded attempts, 30 agent process failures, zero observed usage, and three grader passes on partial patches; it is excluded from primary estimates and is not a clean replication.
