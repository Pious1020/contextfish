# Structure-aware evaluator

The versioned evaluator reranks the fixed candidate pool returned by
contextfish.retrieval.retrieve. Call
evaluate(index, task, diagnostics, retrieved) after retrieval and before
assigning selector costs. It deep-copies the result, so the baseline pool can
still be compared directly.

The evaluator may change only value, covers, and reasons on non-mandatory
candidates. It preserves candidate order, IDs, source text, source hashes,
paths and spans, rendered costs, pins, conflicts, relationships, pool size,
omission count, and warnings. Mandatory pins keep their candidate fields
unchanged. Evaluator metadata is returned under both
result["structure_evaluator"] and result["scorer"]["structure_evaluator"].
The evaluator records its version and exact parameters in both locations.

## Signals

The baseline retrieval value remains the starting point. The evaluator adds
small, bounded evidence bonuses and reports each one in reasons:

| Evidence | Adjustment |
| --- | ---: |
| Exact task identifier in executable source | +72 each, capped at 216 |
| Exact task expression in executable source | +260 each, capped at 520 |
| Exact task string literal in executable source | +190 each, capped at 380 |
| Query-specific evidence in a function body | +95 |
| Same evidence in a complete, non-partial function body | +45 additional |
| Partial candidate without a direct exact match | Multiply value by 0.78 |
| Partial candidate with a direct exact match | Multiply value by 0.90 |

Identifier matching reads source text with comments and strings removed and
the syntax-derived defined_symbols field. It does not use the indexer's
broader symbols list for exact matching because that list can include tokens
from string literals or comments. Quoted source values are checked in a
separate literal channel. Python docstrings are identified from parse-only AST
spans after dedenting the serialized candidate text. This includes one-line
and raw-prefixed triple-quoted docstrings. If a partial Python chunk cannot be
parsed, standalone string statements are conservatively suppressed as
ambiguous instead of earning literal or body credit. No target source is
imported or executed.

Evidence channels appear in reasons, while covers use lower-case task concepts
shared across identifier, expression, body, and literal matches. A concept is
listed once even when several channels or an existing retrieval cover support
it; literals such as `MOSAIC-41` normalize to the same concept `mosaic` used by
the task text.

Body credit depends on evidence that appears after the candidate's indexed
signature: an exact task identifier, expression, literal, or a query term
present in the body but absent from the signature. The bonus is fixed and does
not grow with line count or token count. If a complete body sibling contains
that evidence, a signature is reduced to 8% of its otherwise computed value
and loses covers shared with the body. Explicit requests for a declaration,
prototype, interface, header, or signature disable that reduction. This keeps
compact signatures available for contract questions while giving an evidenced
implementation room to win when it explains runtime behavior.

The input index is not scanned for additional candidates. Its presence is
reserved by the API for index metadata, while all scoreable source evidence is
read from candidates already present in retrieved. An absent implementation
cannot be restored by reranking.

## Evidence behind the design

The signals follow a few distinct findings from primary sources:

- CrossCodeEval reports a positive correlation between identifier overlap in
  retrieved context and code-completion performance, and calls for retrieval
  to emphasize identifiers. That motivates exact identifiers as a separate,
  visible signal alongside the baseline lexical score. [CrossCodeEval analysis](https://crosscodeeval.github.io/)
- GrepRAG finds that generic high-frequency terms create noisy matches and
  uses identifier-weighted reranking with BM25-style inverse document
  frequency. Its ablation also finds that structure-aware deduplication
  contributes more than BM25 alone, so a score should preserve useful source
  structure instead of rewarding text volume. [GrepRAG paper, §§4.3 and 5.2–5.4](https://arxiv.org/html/2601.23254v3)
- CodeMatcher models method names and method bodies as separate evidence
  fields: names connect natural-language queries to code, while bodies show
  how the method implements its goal. This supports retaining signature
  relevance while scoring matching implementation evidence separately.
  [CodeMatcher paper](https://doi.org/10.1145/3465403)
- cAST constructs self-contained AST-based chunks and reports higher
  RepoEval retrieval Recall@5 and SWE-bench Pass@1 in its evaluated setup.
  This supports using indexed completeness metadata as a bounded signal.
  [cAST, Findings of EMNLP 2025](https://aclanthology.org/2025.findings-emnlp.430/)

These papers motivate features; their reported results do not establish that
this evaluator improves downstream coding outcomes.

## Development check

The initial deterministic screen used the 12 generated fixtures labeled
development in /tmp/contextfish-evaluator-dev/fixtures.json. It held each
retrieved pool and rendered candidate costs fixed and compared greedy
selection before and after scoring. Weighted source-evidence recall averaged
0.569 before and 0.686 after. Exact-payload/body cases moved from 0.0 to 1.0
and held at 1.0; partial-window cases moved from 0.0 to 0.4 and held at 0.4;
the other generated caller, header, test, and documentation cases did not
change.

Two indirect-behavior fixtures stayed at 0.0. Inspection showed that one pool
contained only test snippets and the other was empty, so the implementation
was unavailable to rerank. This screen is synthetic development evidence, not
a held-out benchmark or a measure of task success.

Adversarial unit tests cover a cheap signature against its implementation,
unrelated long code, expressions and literals in comments and one-line/raw
docstrings versus executable code, partial source, explicit signature
requests, deduplicated concept covers, and pin/pool/provenance preservation.
Run them with:

    uv run --extra dev --extra chess pytest -q tests/test_evaluator_structure.py
