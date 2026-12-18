# BM25F evaluator

`contextfish.evaluator_bm25.evaluate(index, task, diagnostics, retrieved)` rescales the fixed candidate pool returned by retrieval. It does not add or remove candidates. Candidate IDs, rendered costs, paths, source text, spans, hashes, mandatory flags, and conflict lists remain unchanged. The evaluator deep-copies its input, then changes optional candidates' integer values, coverage terms, and short explanations. Relationship edges are retained only when both endpoints remain in the pool and are capped at 4,096.

The scorer uses a pure-Python BM25F calculation over five evidence fields: visible code, other body text, documentation, comments or docstrings, and path. Each field has its own term-frequency length normalization; weighted field frequencies are combined before BM25 saturation. Documentation uses a lower field weight (0.10) than code (1.0), so a prose guide can contribute evidence without outranking executable source on raw word overlap alone. Positive Robertson-Sparck Jones IDF uses distinct indexed paths, so a file with many overlapping syntax snippets counts once. If whole-file snippets are unavailable, the evaluator unions the snippets for each path. The evaluator reads source strings and parses Python syntax only to identify docstring lines; it never imports or executes repository code.

Query terms are case-folded and split across snake-case and camel-case names. An identifier's complete spelling is retained as a lower-weight feature. Task terms receive weight 1.0, diagnostic-only terms 1.45, and terms present in both 1.55. Terms in explicit negation or comparison phrases, stale-document clauses, or “is only a/an/the” labels receive a 0.20 multiplier unless diagnostics also mention them; this reduces matches to query-described alternatives while retaining a small lexical trace. A query term contributes according to:

```text
idf(term) * query_weight(term) * (k1 + 1) * tf_fielded / (k1 + tf_fielded)
```

where `tf_fielded` is the sum of the field-weighted, length-normalized term frequencies and `k1 = 1.2`. The per-term inverse document frequency is `ln(1 + (N - df + 0.5) / (df + 0.5))`, where `N` is the number of indexed paths and `df` is the number of distinct paths containing the term. The score is converted to the selector's integer scale with `round(1000 * score / (score + 5))`. Exact task paths and diagnostic line anchors add small, explicit boosts. A candidate connected to a lexical match through a recognized static relationship can receive one bounded graph boost. Declaration-only signatures receive a 0.45 kind multiplier; import, include, whole-file, and fallback candidates have their own visible multipliers. Partial spans receive a 0.85 multiplier. These values are also returned as scorer metadata.

Coverage terms come only from visible code or ordinary body text, are limited to four per candidate, and must pass both common-term suppression and a minimum IDF threshold. Comments and paths can explain a match but cannot claim task coverage. Existing mandatory candidates keep their baseline value, covers, and reason because they are already required context.

## Research basis and reuse

The calculation follows the BM25 and BM25F model family described by Robertson and Zaragoza's [probabilistic relevance framework](https://doi.org/10.1561/1500000019) and the fielded extension by Robertson, Zaragoza, and Taylor, [“Simple BM25 extension to multiple weighted fields”](https://doi.org/10.1145/1031171.1031181). For code search, Zhang et al. report BM25 as a strong bag-of-words baseline and find that code-specific preprocessing, including specialized tokenization, improves results in their CodeSearchNet experiments ([ACL Anthology paper and license](https://aclanthology.org/2021.nlp4prog-1.10/)).

This implementation is independently written in the Python standard library. It does not copy or adapt a software package or paper code. The ACL Anthology identifies its 2021 paper materials as CC BY 4.0; that paper is cited for research findings only. No new runtime dependency is required.

## Limits

BM25F remains lexical: it cannot connect concepts that share no terms, infer intent, or establish whether code behavior is correct. Identifier splitting helps bridge names and natural-language requests, while score-field explanations expose which evidence matched. Repository source-evidence examples are useful for development checks, but they are not independent relevance labels and are not consulted at inference time. The evaluator does not tune weights against those examples.
