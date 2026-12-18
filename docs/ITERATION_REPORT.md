# Evaluator and bundle-search iteration

2026-10-13. Implemented with four GPT-6 Luna/max subagents and parent integration. The scope remains a source evaluator plus bounded search over context bundles, inspired by chess engines. No chessboard mapping or Stockfish weights were added.

Later that day, the implementation stayed frozen for a [32-attempt repeated development evaluation](REPEATED_EVAL_REPORT.md). All attempts passed grading, with mixed token results across two issues. The single-attempt measurements below remain preserved separately.

## Changes and verification

- Static `rank`, marginal `greedy`, and `beam` now have controlled comparisons with a selector-independent candidate fingerprint. Beam expands the mandatory-only seed first so a large greedy swap neighborhood cannot consume the node allowance before complementary pairs are explored. Greedy remains its incumbent; this is a proxy-score safeguard, not a global optimum or coding-success guarantee.
- C/C++ Tree-sitter extraction preserves original source spans, qualified names, includes, declarations, definitions, and bounded interior/tail windows for long functions. Exact local include paths and syntax-inferred unique-name references carry distinct confidence. Overloads and ambiguity stay unknown. There is no preprocessing or compiler-level resolution.
- Retrieval separates code/comment signals, weights terms by file frequency, verifies symbol credit against visible source, and spreads the pool across files. Repeated graph incidence contributes only the best standalone bonus per candidate. Include and path-only signals are discounted. Pins and diagnostic anchors retain priority; scorer policies are inspectable.
- **65 Python tests and 14 Rust tests passed**, including provenance, graph fan-out, prose-period identifier recognition, exact budgets, common inputs, tiny exhaustive comparisons, and independent grading. Rust formatting, source/wheel builds, and an installed-wheel C++ pack outside the checkout passed.

Tree-sitter 0.26.0 reproducibly crashed during long-function traversal on this CPython/macOS machine. Version 0.25.2 passed the regression and is pinned below 0.26. A [related upstream report](https://github.com/tree-sitter/py-tree-sitter/issues/487) describes native heap corruption on this platform. Parser versions and implementation hashes are recorded in the evidence. Cache keys include parser versions and extraction-source hashes.

## Source-evidence results

The fixed evaluation contains six positive tasks (five self-authored fixtures and the known Stockfish example), plus an expected mandatory-budget error. All selectors received identical candidate problems; emitted tokens were independently recounted. Requirements were written from source paths before new rankings. These are development checks, not an independent held-out sample.

| Selected source evidence | Rank | Greedy | Beam |
| --- | ---: | ---: | ---: |
| Five generated fixtures | 9/13 | 10/13 | 13/13 |
| Stockfish search/evaluation/NNUE | 0/5 | 0/5 | 0/5 |

**Stockfish remains a failure.** A separately labeled post-hoc diagnostic found only two of its five complete requirements in the entire 128-candidate pool. Search cannot recover missing candidates; the evaluator also fails to retain the two available requirements. The initial new-parser run with inflated include scores is preserved alongside the corrected run. Evidence recall does not establish coding success or token savings.

See the [selection report](evidence/selection-quality/report.json), [candidate diagnostic](evidence/selection-quality/candidate-diagnostic.json), and [pre-fix failure](evidence/selection-quality/pre-graph-fix.json). Full Stockfish packs remain under `runs/selection-quality-v3/`.

## Complete coding-attempt results

The real Codex smoke reused the historical more-itertools development issue, GPT-6 Luna/max, one attempt per arm, and an 8K pack budget. Every patch passed four external boundary tests and 931 repository tests discovered by the native unittest grader, with protected tests/configuration restored in fresh snapshots. The pipeline hash stayed unchanged throughout the run; all pack candidate fingerprints matched.

| Arm | Pack tokens | Provider input, including cache | Cached input subset | Output | Total provider tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary | — | 187,335 | 168,960 | 1,744 | 189,079 |
| Rank | 7,844 | 211,999 | 186,624 | 2,972 | 214,971 |
| Greedy | 7,732 | 144,917 | 122,624 | 2,318 | 147,235 |
| Beam | 7,853 | 143,559 | 122,624 | 1,345 | 144,904 |

Total provider tokens were 22.1% lower for greedy and 23.4% lower for beam than ordinary; rank was 13.7% higher. Beam was only 1.6% below greedy. **This is one stochastic observation on a previously used development task.** The initial run showed both packs using more input than ordinary. The new result does not isolate the cause, estimate a reliable advantage, or establish that Contextfish beats current context-management systems. No dollar savings are claimed: cache counts differ and no price schedule was configured.

Raw logs remain under `runs/more-itertools-selection-v3/`; [portable evidence](evidence/more-itertools-selection-v3.json) preserves usage, contexts, patches, and independent grading logs. The Codex adapter still lacks hard provider-token/turn ceilings; native grading is not the official SWE-bench container harness.

## Runtime and next comparisons

On frozen Stockfish (112 indexed files, 3,864 snippets), five warm API packs per selector had medians of 1.027s rank, 1.033s greedy, and 1.027s beam. Median selector subprocess times were 11ms, 13ms, and 18ms: indexing/retrieval dominates. These local measurements exclude Python startup, tokenizer initialization, and initial Cargo compilation, and ran alongside the coding smoke. See [timings](evidence/selection-quality/warm-performance.json). Repository scanning still scales with total source size despite the output cap.

The [GitHub component survey](REUSABLE_COMPONENTS.md) identifies Aider as the first mature permissive repo-map comparison, Redcon as the closest behavioral reference with licensing restrictions and limited author-reported evidence, and MIT `context-knapsack` as an algorithm/test reference. Independent ARB/ContextBench tasks and complete-attempt comparisons are the next evidence gates. External native-pipeline comparisons may have different candidate pools; algorithm-only comparisons must hold the pool and evaluator fixed. No external project code was copied during the survey.
