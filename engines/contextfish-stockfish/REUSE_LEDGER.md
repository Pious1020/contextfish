# Stockfish-derived context engine reuse ledger

Upstream: official-stockfish/Stockfish, commit
`31275420c720e98fa5061c4e2a0bb4e716a85561`, development tag
`stockfish-dev-20261011-31275420`, 2026-10-11. The clean local audit clone was
shallow. `PROVENANCE.json` hashes the verbatim reference files under `upstream/`.
The `sf_18` links in the build plan are explanatory references, not this port's
revision. Original GPL-3.0-or-later notices, COPYING and AUTHORS are preserved.

| Original code | Executed adaptation | Changes |
|---|---|---|
| `src/search.h`, `PVMoves::update`, lines 68–112 | `src/engine.cpp`, `PVMoves::update` | Retains child-PV shift/copy and root prepend. Uses context edits, bounded arrays and checked capacity. |
| `src/search.h`, `RootMove::operator<`, lines 139–166 | `RootMove::operator<` | Retains current/previous score ordering. Floating resource utility replaces chess scores; chess-specific fields removed. |
| `src/search.cpp`, `Search::Worker::iterative_deepening`, lines 282 onward | `Engine::iterative_deepening` | Retains iterative root search, saved previous scores, stable root ordering and PV propagation. Replaces alpha-beta/aspiration/MultiPV/negamax with single-player maximization and hard limits. |
| `src/tt.cpp`, `TranspositionTable::probe`, lines 270–292 | `TranspositionTable::probe` | Retains clustered probe and replacement-entry selection. Exact 32-bit bundle identity, occupancy, age/depth replacement and single-threaded writes replace short keys/races/chess bound flags. |
| `src/tt.cpp`, `first_entry` | `TranspositionTable::probe` bucket lookup | Adapts multiplicative high-bit cluster addressing to 32-bit bundle keys. |
| `src/nnue/nnue_accumulator.h` | New `ContextPosition` summaries and bit-exact undo | Design reference only: no claim that the source-vector/pair-vector update equations were copied from chess feature transforms. |

`NeuralHead`, `ContextPosition`, legal add/remove/swap transitions, exhaustive
rendered feasibility tables, and depth-limited maximization are new context
implementations. Their statistical evaluations are not admissible bounds.
Every uncached position evaluation executes the exported FP32 neural head.
The engine never invokes a provider, invents an opponent, flips score signs, or
uses chess evaluation, mate scores, tablebases, null moves or chess pruning.

The bounded greedy seed is computed before successor-search limits. It uses at
most four rounds of at most 32 candidate evaluations. That work is included in
elapsed time and total neural evaluations; `search_nodes` caps subsequent
attempted edits. A deadline can be exceeded by seed computation; reports must
retain the observed total and cannot claim a strict deadline on all preparation.

The header `vendor/json.hpp` is nlohmann/json v3.11.3 under MIT; its separate
URL/hash record and embedded license notice are preserved.
