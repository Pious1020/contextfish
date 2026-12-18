# Literal chess transposition experiment

The goal is to transpose context management into chess so the actual Stockfish engine can help choose context. The first implementation is a measurable capture-based mapping, `contextfish.chess.captures.v1`. It is deliberately distinguished from a complete context game: only a root capture currently corresponds to a source-selection action.

## What is implemented

The existing index and task evaluator produce the same candidates as rank, greedy and beam. Candidates are original source snippets, not always whole files. Each decision recomputes the usefulness of adding each affordable snippet to the current context, including shared task coverage and source relationships.

| Context quantity | Chess encoding in v1 |
| --- | --- |
| Candidate snippet | A black piece that a white queen can legally capture |
| Relative marginal usefulness per token | Four pool-wide tiers: pawn, bishop, rook, queen |
| Relative token cost | One or two squares from the queen |
| Include a snippet | Select its corresponding capture |
| More than eight alternatives | Groups of eight; winners compete until one remains |
| Context already selected | External ledger; it changes the next marginal ratings |
| Required files, overlap conflicts, exact budget | External constraints; not chess rules |
| Opponent reply, check, mate, future queen moves | Ordinary chess semantics; no coding action assigned yet |

Every affordable nonconflicting candidate enters the tournament. There is no top-eight relevance filter. The adapter asks an unchanged Stockfish executable to search each valid board, restricting the first move to the candidate captures. Stockfish chooses the move. That winner advances, and the final winner enters the context ledger. The next decision rebuilds positions with updated marginal values.

The final bundle is checked against the authoritative Rust objective and source constraints. The entire rendered pack is counted again and repaired if formatting exceeds the budget. All recorded boards and captures describe the original selection process; the source pack records the final delivered spans.

Positions are syntactically valid and all offered captures are legal. Historical reachability from the standard opening is not proven. Scores in centipawns describe these synthetic chess positions, not coding utility. The objective score returned with a pack comes from the existing source objective, not centipawns.

The first local engine is Stockfish 18, single thread, 16 MB hash, with default network option names `nn-c288c895ea92.nnue` and `nn-37f18f62d772.nnue`. These are names reported by UCI, not independently computed weight checksums. Binary SHA-256 is `ae4c93fa9676ca7750d0714342fd8a5b1d018000fc6e0f6cedf112067b5ef374`. Every pack records its own executable identity and hash. The engine gets a new-game reset for each board, and the default search allowance is 1,000 nodes per board. Observed node counts may slightly exceed that allowance.

## Why controls are necessary

The mapper already supplies usefulness ratings. A good result could come entirely from those ratings. `chess-material` receives the same encoding and chooses the most valuable captured piece, then the shorter distance, then candidate ID. It never runs Stockfish search.

`stockfish-blind` makes all candidates adjacent pawns. It removes usefulness and cost from the board while preserving external affordability and conflicts. It tests how much apparent performance survives from arbitrary geometry. Three positional seeds measure sensitivity to geometry; they do not create independent coding tasks. A utility variant assigns tiers by marginal usefulness without dividing by cost.

The ordinary agent, greedy context, material context and Stockfish context are also compared with real coding attempts. Agents may still search and read source after receiving their initial pack. Smaller pack size alone does not establish savings; total provider input and output, cached input, task success and elapsed time must be measured.

## Frozen comparison

The source-evidence comparison uses five previously written small fixtures, the existing Stockfish tracing task, and an explicitly post-hoc Requests endpoint based on the public issue's `builtin_str(method)` expression. These are development checks, not an independent held-out estimate. All variants must have identical candidate-problem fingerprints for each task and satisfy exact rendered budgets.

```sh
uv run --extra dev --extra chess python -m bench.chess_experiment \
  --stockfish-repo /tmp/contextfish-stockfish-research \
  --requests-repo /tmp/contextfish-requests-native-eval \
  --nodes 1000 --output runs/chess-mapping-new/selection
```

The coding configuration is `bench/runner.codex-chess.json`: GPT-6 Luna/max, two repeats, ordinary/greedy/chess-material/stockfish, 8,000 context tokens and 120 seconds of agent wall time. It gives 16 attempts across two issues. Order rotates, but two repeats cannot balance all four positions. Both issue runners overlap in wall time. Independent graders and base commits are the same as the earlier repeated evaluation; this is native development grading, not the official SWE-bench harness. Provider token and internal turn ceilings cannot be hard-enforced by this adapter.

```sh
uv run --extra dev --extra chess contextfish bench \
  --manifest bench/manifests/more-itertools-1304.json \
  --runner-config bench/runner.codex-chess.json \
  --output runs/chess-mapping-new/more-itertools

uv run --extra dev --extra chess contextfish bench \
  --manifest bench/manifests/requests-2317.native.json \
  --runner-config bench/runner.codex-chess.json \
  --output runs/chess-mapping-new/requests
```

The frozen pipeline hash is `f74f3c061dd6113b188b6309bc1e494f02552cf89c93266fd026dbff5d11891f`. The [source-evidence report](evidence/chess-mapping/selection/report.json) and [plan](evidence/chess-mapping/selection/plan.json) retain all outcomes. Candidate catalogs and compressed `pack.json.gz` files alongside them preserve original source, exact selected spans and full board traces. Coding results remain separate from the earlier 32 attempts, which used a different pipeline and did not include the chess mapper.

## Source-evidence results

All 63 positive packs respected their complete rendered budgets. All nine mandatory-budget negative checks failed as expected. Candidate-problem fingerprints were identical across variants for each task. There were no unexpected errors.

| Variant | Five fixtures: required evidence recovered | Stockfish trace task | Requests public expression |
| --- | ---: | ---: | ---: |
| Rank | 9/13 | 0/5 | 0/1 |
| Greedy | 10/13 | 0/5 | 0/1 |
| Beam | 13/13 | 0/5 | 0/1 |
| Material control | 10/13 | 0/5 | 0/1 |
| Stockfish, seed 0 | 12/13 | 0/5 | 0/1 |
| Stockfish, seed 1 | 10/13 | 0/5 | 0/1 |
| Stockfish, seed 2 | 9/13 | 0/5 | 1/1 |
| Stockfish, blind | 9/13 | 0/5 | 0/1 |
| Stockfish, utility tiers | 9/13 | 0/5 | 0/1 |

Seed 0 was the fixed native coding configuration before these comparisons. It was not replaced by whichever seed found the Requests expression. The fixture advantage over material control disappears with other geometry seeds, and beam remains strongest on these fixtures. These outcomes do not demonstrate a reliable chess-search advantage.

On the Stockfish source task, seed 0 selection took 1.385 seconds across 287 boards, versus 0.012 seconds for greedy and 0.017 seconds for beam. On Requests it took 2.516 seconds across 642 boards, versus 0.013 seconds for greedy and 0.018 seconds for beam. These are warm single measurements, not a timing distribution; initialization, adapter work and process overhead are included in selection time. The chess mapper has substantial overhead to recover through better downstream coding behavior.

A [real encoded board](evidence/chess-mapping/selection/example-board.svg) and [source-span legend](evidence/chess-mapping/selection/example-board.json) show the first Requests decision. The arrow is Stockfish's chosen capture, not a hand-picked example. In that board it selects a queen representing a one-line source signature. This exposes the existing evaluator's preference for cheap snippets as well as the information lost in the chess encoding.

The full Python suite passed 78 tests. A fresh wheel installation outside the checkout also ran the actual engine, returned the same candidate fingerprint and selected IDs as the editable smoke, and passed exact rendered-budget and source-hash checks. [Wheel verification](evidence/chess-mapping/wheel-check.json) records its package and engine provenance.

## Actual coding-agent results

All **16/16 attempts passed independent grading**, with no timeouts, infrastructure errors or missing usage. Every arm solved both issues on both repeats. All context arms had the same candidate fingerprint within an issue, and all attempts used the frozen pipeline above. The [coding report](evidence/chess-mapping/coding/results.json) preserves individual outcomes, distributions, paired changes and timing. [Design/provenance](evidence/chess-mapping/design.json), frozen configs and graders, exact packs, generated patches, grading logs and a compressed pipeline source snapshot are retained in the evidence directory.

These are sums of total provider tokens over two attempts, including cached input plus output. Percentages compare the arm sums with ordinary search; they are not the median of per-attempt percentage changes.

| Arm | more-itertools tokens | Change vs ordinary | Requests tokens | Change vs ordinary |
| --- | ---: | ---: | ---: | ---: |
| Ordinary | 597,492 | — | 512,464 | — |
| Greedy | 387,938 | −35.1% | 454,585 | −11.3% |
| Material control | 296,618 | −50.4% | 635,562 | +24.0% |
| Stockfish | 464,597 | −22.2% | 562,841 | +9.8% |

Stockfish used **19.8% more total tokens than greedy on more-itertools and 23.8% more on Requests**. Material-only selection used fewer tokens than Stockfish on the first issue and more on the second. This batch does not show that deeper chess search beats either a simple material choice consistently or the existing greedy selector.

Median elapsed time per attempt, including preparation and grading, was 54.69s ordinary, 43.91s greedy, 41.92s material and 52.67s Stockfish for more-itertools. For Requests it was 45.22s, 39.52s, 56.33s and 41.81s respectively. The sweeps overlapped, so these are local measurements with possible contention.

Uncached input sums for ordinary/greedy/material/Stockfish were 44,580/46,789/44,823/51,880 on more-itertools and 47,121/63,889/64,009/61,287 on Requests. Cached input is already contained in total input and must not be added again. No dollar savings are inferred. Two development issues with two repeats and a success ceiling cannot establish a general effect or isolate a cause for the differences.

The result is a working literal Stockfish adapter and a preserved negative baseline for this particular encoding. It does not rule out richer transpositions. It identifies the next concrete problem: encode source relationships and meaningful subsequent state transitions, then repeat the same controls rather than choosing a lucky board layout.

## Progress toward a complete transposition

The desired next mapping makes chess relationships represent code relationships, rather than letting random proximity create arbitrary tactical incentives. That means defining what a persistent position, each move and the opponent's response mean in context management. Existing v1 boards are reset after each decision, so their search is not a search over future source bundles.

An experiment for the next version should encode already selected evidence as supporting pieces and missing requirements as threats. Dependencies should create protection or access to another useful source choice; redundant evidence should compete for the same resource. A capture, retreat or exchange must decode into an explicit include, retain or evict action, with its real token cost. The opponent should represent a specified adverse event, such as a requirement that the current evidence cannot answer, rather than a fictional code-aware adversary.

This is a proposed model, not delivered behavior. Standard chess has fixed movement, alternating sides, kings and a mate objective. Arbitrary dependencies and token capacities cannot simply be declared as extra legal rules while leaving Stockfish unchanged. The mapper needs to show that useful decisions and subsequent transitions survive translation; otherwise a deeper search only optimizes a different game.

Before another coding run, require small falsifiable checks: adding supporting evidence changes the relevant tactical protection; losing coverage changes a threat; exchanges decode to feasible context changes; and geometry permutations do not dominate known usefulness. Compare against material selection and the existing source selectors under matched inputs. Preserve this v1 experiment even if a richer mapping later replaces it.

The current implementation uses the optional `chess==1.11.2` library and an external Stockfish executable. Its board and engine interfaces are documented in [python-chess core](https://python-chess.readthedocs.io/en/latest/core.html) and [engine](https://python-chess.readthedocs.io/en/latest/engine.html). Stockfish source and weights have not been copied into this repository.
