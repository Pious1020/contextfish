# Dependency-risk chess encoding

## Recommendation

The smallest defensible next experiment is a **missing direct-import risk** hypothesis. Keep the existing `stockfish` mapping intact and add the pure helper in `contextfish.chess_semantics` as a separate encoding. It makes one source-level relation visible as an ordinary chess tactic while preserving the external Stockfish executable and its evaluation.

This is a controlled test of tactical evaluator response to explicit source evidence. It is not a complete context game, and it does not establish that Stockfish understands code.

## Encoding and legend

For a decision with up to eight offered candidates, candidate IDs are sorted and mapped onto fixed queen rays. Each candidate is a black pawn, bishop, rook, or queen using the existing relative-usefulness feature. A White queen capture of that piece is the include option. A supplied integer seed rotates the fixed ray order; it does not change the relationship-to-guard rule.

An edge creates a guard only when all of these conditions hold:

1. Its kind is `imports`.
2. Its direction is candidate `a` to imported target `b`.
3. Its confidence is the explicit `static` or `local_include` signal emitted by the current indexer.
4. The target is absent from the already selected context.

The guard is a black rook on an orthogonal ray or bishop on a diagonal ray, one square beyond the candidate. Capturing the candidate leaves a legal immediate guard recapture of the White queen. When `b` enters selected context, that edge disappears from the candidate's guard provenance. The physical guard is removed once no trusted missing import edge remains for that candidate. Other candidates and their guards remain in the position. Several missing imports from one candidate share one guard, so the board represents a binary risk signal rather than import count.

This uses a *risk hypothesis*: a source option whose explicit import target is not present may be less safe to include yet. It does not turn the edge into a mandatory selection constraint. `references` and `test_reference` remain the existing pairwise objective bonuses; they do not create guards. Token budget, pins, conflicts, and coverage remain external.

The encoder returns the board, root assignments, and a legend containing guard squares, source edge IDs, selected context, and the encoding limits. It fails closed if the requested position cannot meet the legal-position and recapture invariants.

## Feasibility limits

The legal-position requirement imposes a real width limit. A side can contain at most 16 pieces in a standard position. Eight candidate targets, eight independent guards, and the black king would be 17 black pieces. The encoder therefore supports up to eight root choices, but at most seven guarded choices on one board. For the dependency-risk experiment, use a group width of seven so a fully guarded group still fits; compare Stockfish against the material control at the same width. Keep the existing v1 width at eight.

The board is synthetic and is not proven reachable from the standard opening. One root capture means “include this candidate.” The first black recapture can mean “the missing-import risk materialized.” Subsequent engine plies remain ordinary chess and have no source-selection meaning. They do not add files, evict files, or update the exact token budget.

The current [`indexer.py`](../src/contextfish/indexer.py) emits Python import edges from the importing snippet to its target with `static` confidence, and local C/C++ include edges with `local_include` confidence. The current `relationships` list is intentionally conservative and does not encode hard prerequisites. Treating either signal as a mandatory dependency would overstate what the input proves. The guard is an experimental risk marker that can be falsified, not a replacement for the existing objective.

## Engine boundary

The installed python-chess 1.11.2 API documents `root_moves` as a restriction on legal root choices; analysis after that move follows ordinary chess. It also documents `game` as the object used to signal a new game, which the probe changes between independent searches to avoid cross-search state reuse. The board API permits setup positions, so the encoder checks `Board.is_valid()` and verifies every offered root capture and guard recapture. See the [versioned engine API](https://python-chess.readthedocs.io/en/v1.11.2/engine.html) and [board validity API](https://python-chess.readthedocs.io/en/v1.11.2/core.html).

The external process receives a chess position and legal UCI moves; source IDs, edge provenance, objective values, and context budget remain in the adapter. Stockfish 18's [`evaluate.cpp`](https://github.com/official-stockfish/Stockfish/blob/sf_18/src/evaluate.cpp) accepts a chess `Position` and evaluates its NNUE/material state. Its [`uci.cpp`](https://github.com/official-stockfish/Stockfish/blob/sf_18/src/uci.cpp#L1793-L1833) parses `searchmoves` as the root restriction, and [`search.h`](https://github.com/official-stockfish/Stockfish/blob/sf_18/src/search.h#L1077-L1125) stores root chess moves, scores, and principal variations. Nothing in the probe tests whether the NNUE has learned source concepts; it measures how the unchanged engine scores the chess tactics supplied to it.

## Stockfish 18 probe and generated development packs

The paired experiment is in [`bench/chess_semantics_probe.py`](../bench/chess_semantics_probe.py). Its output is under [`evidence/evaluator-loop/chess-semantics-probe/round1-2026-10-13/`](evidence/evaluator-loop/chess-semantics-probe/round1-2026-10-13/). The experiment used the installed Stockfish 18 binary (`/opt/homebrew/Cellar/stockfish/18/bin/stockfish`, SHA-256 `ae4c93fa9676ca7750d0714342fd8a5b1d018000fc6e0f6cedf112067b5ef374`), python-chess 1.11.2, one thread, and a 16 MB hash. The reported UCI network option defaults were `nn-c288c895ea92.nnue` and `nn-37f18f62d772.nnue`; the executable is hashed, and no separate NNUE-file hash is claimed. The output binds the development specification, each generated source tree and file, each source/selection fingerprint, per-arm budget, engine binary, and exact tactical trace. The generated confirmation spec was not opened.

The tactical fixture uses the actual retrieved `static` edge from the generated `dependency_test_complement-dev-01` source: the import snippet in `tests/test_decoder.py` points to `decode_lantern_record` in `src/decoder.py`. This is a local test-to-implementation import; it is not the external `lantern_parcel_codec` dependency. The six root candidate IDs are held fixed and assigned equal pawn/distance/value/cost features. For each seed, the experiment searches (a) the source-linked risk board, (b) the matched relation-blind board, and (c) the source-linked board with the imported target already in selected context. It runs an all-root `play()` search plus an independent single-root analysis for each candidate at node limits 500 and 2,000. The probe record stores every root's score, PV, node count, source assignment, FEN, and edge provenance.

| Seed | Requested nodes | Guarded importer score (actual nodes) | Blind and target-supplied score (actual nodes) | Guard reply in guarded PV | All-root best changed vs blind? |
| --- | ---: | ---: | ---: | --- | --- |
| 0 | 500 | -681 cp (503) | +364 cp (503) | `d4e5 f6e5` | yes |
| 0 | 2,000 | -734 cp (2,000) | +334 cp (2,000) | `d4e5 f6e5` | no |
| 1 | 500 | -697 cp (510) | +182 cp (500) | `d4c5 b6c5` | yes |
| 1 | 2,000 | -753 cp (2,000) | +165 cp (2,000) | `d4c5 b6c5` | no |
| 2 | 500 | -671 cp (501) | +159 cp (502) | `d4e3 f2e3` | yes |
| 2 | 2,000 | -740 cp (2,000) | +159 cp (2,000) | `d4e3 f2e3` | no |

Scores are centipawns from White's perspective and are Stockfish chess scores, not code-utility measurements. In all six matched seed/node pairs, the source-linked root PV contains the named bishop recapture. Supplying the target removes exactly that guard; its FEN and every Stockfish result then match the relation-blind board exactly. The source-linked all-root best move changes in all three 500-node runs but in none of the 2,000-node runs, while the fixed import-root score remains much lower at both limits. This demonstrates a controlled chess-tactic response and also exposes finite-search/geometry sensitivity; it does not demonstrate source understanding.

The source-pack matrix runs all 12 generated development cases across baseline/structure evaluators, dependency-risk/dependency-blind encodings, and Stockfish/chess-material selectors: 96/96 arms completed. All risk/blind arms use width seven, seed zero, density features, and 500 nodes per Stockfish board. Candidate-pool source/cost fingerprints matched across every arm for a case; candidate-objective fingerprints matched across encoding and selector for each fixed evaluator. Full source commits, tree hashes, per-file hashes, task budgets, all fingerprints, exact packs, board traces, and per-arm results are retained in the run directory.

Four of the 12 generated development pools contain an actual retrieved, trusted `imports` edge: the two alias-test cases and two decoder-test cases. Those edges are test import snippets to local implementation snippets. The C++ caller/header fixtures have no trusted import edge in the retrieved pool because their quoted include does not resolve from `src/` to `include/`; their syntax-inferred `references` edges correctly do not create guards. The risk encoding emitted 38 guard events across its development arms; the matched blind encoding emitted none.

Risk and blind produced different final candidate sets in 3 of 48 matched source-pack pairs. This was mixed rather than uniformly beneficial. In `misleading_documentation-dev-02`, the baseline chess-material risk arm matched 1/2 positive evidence requirements and missed the canonicalizer, while its blind control matched 2/2 (181 versus 187 rendered tokens). In `dependency_test_complement-dev-02`, Stockfish risk and blind arms selected different IDs but both remained at 2/3 evidence recall. In `misleading_documentation-dev-01`, moving from baseline to structure improved Stockfish from 1/2 to 2/2 under both encodings, showing an evaluator effect that is not attributable to the guard. These are small generated-development examples, not held-out data or coding-agent outcomes; they show that the guard can alter the evaluator interaction and can also harm required-evidence recall.

See the [probe README](evidence/evaluator-loop/chess-semantics-probe/README.md), the [frozen probe plan](evidence/evaluator-loop/chess-semantics-probe/round1-2026-10-13/plan.json), the [per-root tactical records](evidence/evaluator-loop/chess-semantics-probe/round1-2026-10-13/tactical-results.jsonl), the [source-pack summary](evidence/evaluator-loop/chess-semantics-probe/round1-2026-10-13/source-pack-summary.json), and the [all-arm records](evidence/evaluator-loop/chess-semantics-probe/round1-2026-10-13/source-pack-results.jsonl).

## Falsifiable checks

The unit tests in `tests/test_chess_semantics.py` check that:

- an explicitly confident missing import creates one assigned guard and that guard can legally recapture the queen after its candidate is captured;
- adding the imported target to `selected_context` removes only the corresponding guard while an unrelated candidate's guard remains;
- candidate and edge input order do not alter the board for the same seed;
- eight unguarded source options still produce eight distinct legal root captures;
- seven guarded options remain valid, while eight independent guards fail explicitly due to the chess piece limit;
- untrusted confidence and non-import relation kinds do not create guards.

The completed paired probe is falsifiable at the source and engine levels. Re-run the script from the repository root with `uv run --extra dev --extra chess python -m bench.chess_semantics_probe --output <new-empty-directory>`. The tactical stage asserts the actual indexed edge, equal root features, identical source IDs and lanes, exactly one guard on the importer, no guard on the blind or target-supplied board, and legal guard recapture. The saved records show that the target-supplied board collapses to the blind FEN and produces identical engine outputs. A rerun that violates any encoder assertion fails before it can be reported as a successful probe. The pack stage asserts width seven, exact rendered tokens, verified source spans, stable candidate pools, stable within-evaluator objective fingerprints, and the complete 96-arm roster.

## Primary sources checked

- [python-chess 1.11.2 engine API](https://python-chess.readthedocs.io/en/v1.11.2/engine.html): `analyse()` and `play()` support root restrictions; a changed `game` object signals a new game.
- [python-chess 1.11.2 core API](https://python-chess.readthedocs.io/en/v1.11.2/core.html): setup positions may be invalid; `is_valid()` checks position consistency.
- [Official Stockfish 18 `uci.cpp`](https://github.com/official-stockfish/Stockfish/blob/sf_18/src/uci.cpp#L1793-L1833): the UCI parser places `searchmoves` in the root search limits.
- [Official Stockfish 18 `search.h`](https://github.com/official-stockfish/Stockfish/blob/sf_18/src/search.h#L1077-L1125): root records contain a chess move, score, and PV.
- [Official Stockfish 18 `evaluate.cpp`](https://github.com/official-stockfish/Stockfish/blob/sf_18/src/evaluate.cpp#L498-L570): evaluation accepts a chess `Position` and combines NNUE output with chess material/state.
