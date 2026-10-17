# Performance audit: pack preparation and attempt elapsed

Generated from completed attempt records in Phase A and evaluator variants in Phase B. The current set contains 45 Phase A records across 15 full three-arm task triads and 9 Phase B variant records across 5 tasks. The full non-patch measurement projection is in [performance-audit.json](performance-audit.json).

## Nine-attempt elapsed comparison

The earlier user-facing nine-complete snapshot is eight Sphinx tasks (excluding Sphinx 8474) plus SymPy 11400. It is separate from the later nine-Sphinx-only set. Elapsed here means benchmark attempt wall time: the timer starts before a fresh isolated source snapshot and ends after independent apply/test.

| Arm | Ordinary elapsed sum | Treated elapsed sum | Aggregate delta | Median per-task elapsed delta | Pack time sum | Zero-pack aggregate delta | Agent-duration aggregate delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| structure | 685.45s | 819.84s | +19.61% (134.40s) | +28.73% (median +23.33s) | 86.10s | +7.05% | +7.48% (median +20.67%) |
| focus-global | 685.45s | 905.50s | +32.10% (220.06s) | +26.14% (median +19.41s) | 170.20s | +7.27% | +7.31% (median +6.46%) |

On those nine attempts, measured pack construction totals 86.10s for structure and 170.20s for focus-global. Making every measured pack operation free would cut the treated elapsed sums by 10.50% and 18.80% respectively. Even that unrealistic counterfactual leaves aggregate attempt deltas of +7.05% and +7.27% vs ordinary. The pack timer excludes tokenizer construction/import startup, so this is a ceiling on only the measured pack portion, not a complete elimination of context overhead.

The nine-Sphinx-only snapshot including later Sphinx 8474 has aggregate deltas +18.77% structure and +30.19% focus-global; its per-task medians are +28.73% and +26.14%. The current Phase A has 15 complete triads: nine Sphinx, three Django (10914, 10924, 11001), and three SymPy (11400, 11870, 11897). These are single attempts with substantial wall-time variation, so the aggregate/median distinction is essential and no causal claim follows.

Agent-duration sums changed by +7.48% for structure and +7.31% for focus-global on the earlier nine, while per-task median changes were +20.67% and +6.46%. Agent wall is closer to model interaction time, but it remains noisy and can change with turn count and patch behavior. Attempt elapsed also includes checkout and the independent grader; it cannot be called product latency.

## Measured preparation by repository

Stage values below are medians with min–max ranges. `pack`, `index`, `retrieve`, `evaluation`, and `selection` are wall seconds; file/snippet counts are source-index metadata. The token count is the exact rendered pack size. Index volume is the same across the two arms for a given task.

| Repo | Arm | N | Pack s | Index s | Retrieval s | Evaluator s | Rust selection s | Tracked files | Indexed files | Snippets | Pack tokens |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Sphinx | structure | 9 | 7.82 (range 6.84–8.44; n=9) | 2.91 (range 2.68–3.16; n=9) | 3.70 (range 3.47–3.89; n=9) | 1.06 (range 0.58–1.58; n=9) | 0.02 (range 0.02–0.02; n=9) | 1445.00 (range 1416.00–1635.00; n=9) | 1022.00 (range 1006.00–1154.00; n=9) | 15506.00 (range 15072.00–16150.00; n=9) | 1895.00 (range 1805.00–1969.00; n=9) |
| Sphinx | focus-global | 9 | 15.31 (range 14.17–15.73; n=9) | 2.92 (range 2.76–3.15; n=9) | 11.51 (range 11.06–12.26; n=9) | 0.67 (range 0.32–0.87; n=9) | 0.01 (range 0.01–0.02; n=9) | 1445.00 (range 1416.00–1635.00; n=9) | 1022.00 (range 1006.00–1154.00; n=9) | 15506.00 (range 15072.00–16150.00; n=9) | 1930.00 (range 1848.00–1983.00; n=9) |
| Django | structure | 3 | 29.07 (range 26.54–32.59; n=3) | 11.26 (range 11.07–11.82; n=3) | 16.69 (range 14.26–17.31; n=3) | 1.15 (range 1.06–3.39; n=3) | 0.03 (range 0.02–0.04; n=3) | 6073.00 (range 6054.00–6074.00; n=3) | 3489.00 (range 3472.00–3490.00; n=3) | 73229.00 (range 72619.00–73239.00; n=3) | 1901.00 (range 1882.00–1970.00; n=3) |
| Django | focus-global | 3 | 60.69 (range 56.88–64.79; n=3) | 11.21 (range 10.91–12.20; n=3) | 48.93 (range 45.26–50.75; n=3) | 0.66 (range 0.50–1.79; n=3) | 0.03 (range 0.03–0.03; n=3) | 6073.00 (range 6054.00–6074.00; n=3) | 3489.00 (range 3472.00–3490.00; n=3) | 73229.00 (range 72619.00–73239.00; n=3) | 1962.00 (range 1961.00–1980.00; n=3) |
| Sympy | structure | 3 | 25.62 (range 24.62–32.80; n=3) | 12.90 (range 12.54–16.32; n=3) | 11.74 (range 10.94–15.80; n=3) | 0.73 (range 0.62–1.27; n=3) | 0.03 (range 0.02–0.03; n=3) | 1419.00 (range 1401.00–1498.00; n=3) | 1345.00 (range 1327.00–1423.00; n=3) | 49028.00 (range 48413.00–53087.00; n=3) | 1918.00 (range 1901.00–1946.00; n=3) |
| Sympy | focus-global | 3 | 53.62 (range 47.66–65.54; n=3) | 13.92 (range 11.47–16.66; n=3) | 38.85 (range 35.59–48.31; n=3) | 0.57 (range 0.53–0.80; n=3) | 0.02 (range 0.02–0.02; n=3) | 1419.00 (range 1401.00–1498.00; n=3) | 1345.00 (range 1327.00–1423.00; n=3) | 49028.00 (range 48413.00–53087.00; n=3) | 1973.00 (range 1958.00–1980.00; n=3) |

For the nine Sphinx task triads specifically, structure had median pack time 7.82s (6.85–8.43s): index 2.91s, baseline retrieval 3.70s, evaluator 1.06s, selector 0.019s. Focus-global had median 15.31s (14.17–15.73s): index 2.92s, retrieval 11.51s, evaluator 0.67s, selector 0.015s. Sphinx indexes contained a median 15,506 snippets and 9,688 relations. Across all measured Phase A pack records, selection took 12–37 ms; native selector work is not the material bottleneck.

The comparison uses rendered packs around 1.8–2.0k tokens. The broader agent input-token counter is not a substitute for pack size: it covers the full interaction and varied across attempts. Across all current 15 Phase A triads, aggregate attempt deltas are +40.33% structure and +53.86% focus-global (per-task medians +49.48%/+66.56%). The zero-measured-pack-cost counterfactual leaves +20.58%/+13.90%; it subtracts 240.19s/485.89s of measured pack time. This expanded sample includes the larger Django and SymPy indexing workloads and should not be mixed with the earlier nine-task result.

## Where the time goes

Structure pack time across the earlier nine totals 86.10s: 36.01s indexing, 40.47s retrieval, 9.21s evaluation, and 0.17s selection. Small residuals include exact per-candidate token costing, rendering, verification, and metadata work.

Focus-global pack time across the earlier nine totals 170.20s: 35.04s indexing, 128.89s retrieval, 5.95s evaluation, and 0.14s selection. Small residuals include exact per-candidate token costing, rendering, verification, and metadata work.

The slow focus-global stage is Python-heavy: baseline retrieval builds lexical channels over indexed snippets, then the global path enumerates whole-index candidates and runs BM25F scoring twice before rebuilding the bounded pool. That work is visible in `retrieval.py` and `retrieval_global.py`; the pack timer does not split query tokenization, corpus feature construction, scoring passes, relationship building, and token-cost calls. On the Sphinx median, global retrieval spends 11.51s versus 3.70s for baseline retrieval. In the current Phase A, SymPy global retrieval is 38.85s median versus 11.74s structure; Django is 48.93s versus 16.69s.

Indexing combines Git path enumeration, file reads, SHA-256 checks, parser/extractor work, and relationship construction. Phase A recorded zero reused files and `files_reparsed == files_indexed` on every packed attempt: Sphinx reparsed roughly 1,006–1,154 files, Django 3,472–3,489, and SymPy 1,327–1,423. The current index stage does not tell us how much is I/O versus parser CPU. The measured Python projects use Python AST parsing and Python-side AST/relationship loops; Tree-sitter C/C++ parsing is native but is not the dominant path here. Exact tokenization uses tiktoken, but token-cost work is not isolated and its initialization is outside the pack timer.

Rust/C is not the first broad intervention indicated by these measurements. Selection already runs through the Rust executable and is only milliseconds. A Rust implementation of the global scoring/enumeration path could be worth a focused parity prototype if profiling confirms CPU-bound Python work, but these data do not prove CPU is dominant: filesystem reads, hashing, parser behavior, and Python loops are mixed within timers. A full rewrite has no measured basis yet.

## Reuse opportunity and safe cache key

Each arm receives a new archive-backed workspace, so its local `.git/contextfish/index-v1.json` is cold. The existing indexer cache validates absolute workspace root and indexer version; it also reads and hashes source bytes before reusing extracted metadata. The measurements contain no warm-cache timing.

A conservative cross-arm counterfactual for the earlier nine allows the second packed arm for each task to reuse the immutable base index made by the first. Based on recorded `arm_order`, that would skip 34.58s of the later arm's measured index stage: 23.10s from structure attempts and 11.47s from focus-global (not an observed speedup). This is about 2.82% and 1.27% of the respective treatment elapsed sums, reducing aggregate deltas to +16.24% and +30.43% under simple subtraction. Across all 15 current Phase A triads, the analogous hypothetical saves 102.46s total (26.09s structure, 76.37s focus-global), moving aggregate attempt deltas to +38.19%/+47.58%. Most global retrieval work remains.

A safe shared index should be keyed by exact base Git tree identity plus index schema/source tag, parser dependency versions, include paths/pins, and path-filter configuration. Task/query belongs in a retrieval/evaluator cache key. Keep source hashes and verification bound to each fresh workspace before rendering, and rebind the workspace root when loading an immutable serialized index. Since the current cache checks absolute roots and source bytes, a cross-worktree cache needs an explicit immutable artifact design; copying the existing local cache file alone is not sufficient.

## Phase B evaluator timing

Phase B has four `semantic_v3` and five `spans_v3` records. These are separate evaluator variants, not a repeat of the Phase A baseline/structure/global comparison. Median pack time was 33.98s for semantic_v3 and 27.90s for spans_v3. The semantic evaluator stage took 7.74–9.83s (median 8.39s); its recorded local scorer subprocess wall was 5.10–6.44s (median 5.54s, including median model load 2.71s and inference 2.44s). The evaluator timer exceeds scorer subprocess wall by about 2.85s at the median; the extra time is not split into separate measured sub-stages. `spans_v3` evaluation was 1.09–1.89s (median 1.33s). Selection remained 14–37ms across these records.

## Instrumentation and source references

For the next measurement, split indexing into path enumeration, read/hash, parser extraction, relationship build and cache load; split retrieval into baseline lexical pass, global candidate construction, each BM25F pass, relationship rebuild and exact token costs. Also time TokenCounter initialization separately. Run a profiler on a scratch checkout, then compare cold and validated warm index runs on identical tree hashes. Do not infer that pack overhead disappears from an end-to-end workflow from these bench timers.

Relevant source:

- [benchmark.py](../../src/contextfish/benchmark.py#L759) times each attempt around snapshot, pack, agent, and independent test; [snapshot initialization](../../src/contextfish/benchmark.py#L402) creates the fresh checkout.
- [packing.py](../../src/contextfish/packing.py#L24) initializes the tokenizer before starting pack timing and records stage timers; [indexer.py](../../src/contextfish/indexer.py#L95) and [cache validation](../../src/contextfish/indexer.py#L1531) show cold/warm index behavior.
- [retrieval.py](../../src/contextfish/retrieval.py#L112), [retrieval_global.py](../../src/contextfish/retrieval_global.py#L93), and [evaluator_bm25.py](../../src/contextfish/evaluator_bm25.py#L119) show full-corpus Python work and BM25F passes.
- [core.py](../../src/contextfish/core.py#L39) delegates selection to the Rust selector; [tokenizer.py](../../src/contextfish/tokenizer.py#L9) performs local exact token counts.

**Limits:** Phase A has one run per task/arm, run headers remained `running`, and no CPU/I/O profiler was used. This report projects only safe performance fields from completed record metadata; it does not inspect agent workspaces or implementation patch contents. Phase B contains nine evaluator-variant measurements across five tasks; they are not part of the Phase A ordinary/structure/focus-global aggregate.

