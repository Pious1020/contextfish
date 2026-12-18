# Global BM25F retrieval probe

This note records a source-safe global candidate-pool experiment and the
production retrieval entry point it informed. The default `retrieve()` policy
is unchanged. Callers can opt in to `contextfish.retrieval_global.retrieve_global()`.

The policy scores all indexed non-file spans with the existing BM25F evaluator,
keeps source-derived pins, baseline path/diagnostic anchors, and rare exact
definition owners, then fills the remaining pool in deterministic per-file
ranked passes. Definition rarity counts distinct `(path, qualified name, start
line)` owners, so a signature and body view of one definition count once.
Named-owner extraction follows BM25F's negation and stale-source exclusions;
a matching diagnostic mention restores an excluded name. When an owner has a
complete body, the policy preserves that body instead of a signature-only
span. A candidate's highest-base-score trusted static neighbor is retained for
BM25F graph scoring under the 4,096-edge bound; trusted edges and overlap
conflicts are rebuilt after the final cap. New candidates receive
`max(1, TokenCounter.count(render_snippet(candidate)) + 2)` cost. Existing
baseline costs and source provenance are retained.

The output uses the normal retrieval fields and adds compact `retrieval_policy`
metadata: version, pool counts, relationship counts, conflict count, and a
source-field fingerprint. The implementation does not return its intermediate
all-span score table or any debug source copies. It reads indexed source text
and metadata only; it does not import or execute repository code and does not
use benchmark evidence during candidate construction or scoring.

## Frozen-base findings

The development-only probe compared baseline retrieval, BM25F rescoring over
the same fixed pool, and global BM25F retrieval on exact public base trees for
three task descriptions. The target bodies below were identified from public
task manifests strictly after scoring, for diagnosis only. Frozen trees were
verified against the corresponding bare Git commit before indexing.

| Public task | Indexed spans | Target body exact cost | Baseline pool | Fixed-pool BM25F | Global BM25F pool | In greedy 2,000-token pack? |
|---|---:|---:|---|---|---|---|
| more-itertools #1304 | 1,851 | 307 | absent | absent | rank 11, value 677 | no |
| Requests #1963 | 1,940 | 793 | rank 1, value 326 | rank 2, value 786 | rank 5, value 626 | no |
| Requests #2317 | 2,109 | 673 | rank 4, value 374 | rank 13, value 685 | rank 23, value 570 | no |

The more-itertools body is `more_itertools/more.py:3700-3726`, source ID
`s-c8f609d9d35d3fbcd132f765`, source SHA-256
`a05c57c1a0e206e0fb13aa9b205eba86e1af2e1282a3b23bad8ce85afac71098`. The
baseline and fixed-pool BM25F candidate fingerprints are identical
(`d634cd71…e3cf49`), so this case is a pool-availability ceiling: rescoring the
same 128 candidates cannot recover the absent body. Global retrieval retains
the complete body by the query's exact `ichunked` definition name, but its
2000-token greedy pack selects the cheap `.pyi` view at cost 48 and value 490
instead. The body has value/cost density 2.2; the stub's is 10.2. No selected
overlap conflict blocks the body.

For Requests #1963, the target is
`requests/sessions.py:84-184` (`SessionRedirectMixin.resolve_redirects`), ID
`s-c6949d71ef8c68b44bccf5a9`, exact cost 793, SHA-256
`9ca65f6e9cc89cd13154143db72d7c2c668a0e975a7f10852e3d39a3252e4023`. The body
is present in every pool. Global ranking moves it below the baseline and fixed
pool BM25F ranks, and the 793-token body does not enter the 2,000-token pack.
Its overlapping class candidate was not selected, so conflict exclusion did
not cause the miss.

For Requests #2317, the target is `requests/sessions.py:378-459`
(`Session.request`), ID `s-7f7c7889d1ddc7d6d3d816c8`, exact cost 673, SHA-256
`968b595aa5367cec2dc5e519511da8ce2c7d1f6d7c28a9712effa64ae372e104`. It is
present in all three pools but not in the greedy pack. The global pack contains
24 signatures among 41 selected snippets, with 27 from `requests/sessions.py`.
The task names that file, so inexpensive source signatures compete strongly
for space. The body conflicts with a signature and its enclosing class, but
neither conflict was selected. This is an affordability/ranking interaction,
not an overlap-blocking case. The global BM25F rank is lower than fixed-pool
BM25F because document-field length averages are recalculated over the larger
scoring set.

This global-pool-only probe used the original greedy pack treatment. It repairs
one genuine candidate-availability miss, while the other two bodies are
available but lose at selection time. After this source export, the root's
separate global-plus-focus packing smoke selected all three target bodies
within the same 2,000-token budget. That result belongs to the combined
retrieval-and-packing treatment, not to the global-pool ablation above, and
should not be attributed to BM25F retrieval alone. Neither experiment
establishes improved coding outcomes.

## Development availability and runtime

Across the 12 synthetic development-training fixtures, baseline pool
availability averaged 0.778 unweighted positive-evidence recall and 0.769
weighted recall. Global pool availability was 1.000 on both measures. These
are generated development cases, not independent natural-language gold or
held-out examples. Several global pools in this small set contain fewer than
ten spans, so perfect pool availability does not estimate behavior on a
large repository.

On the three frozen repositories, measured global score-and-cap time was
688 ms, 843 ms, and 964 ms for 1,851–2,109 index spans; the median was 843 ms.
Baseline retrieval plus exact candidate costing took 331 ms, 449 ms, and 511
ms (449 ms median). Fixed-pool BM25F scoring took 112–134 ms. Index build time
(73–107 ms) is excluded from those retrieval timings. This probe measured a
single local run per repository, so the figures are indicative rather than a
stable performance benchmark. Global retrieval cost roughly 1.9–2.1 times the
baseline retrieval-plus-cost stage here.

Pool and source fingerprints from the probe provide a reproducible comparison
without exposing extra fields from the production API:

| Task | Baseline candidate fingerprint | Global candidate fingerprint |
|---|---|---|
| more-itertools #1304 | `d634cd71a537…c62e3cf49` | `96e473c00373…eac8a6ebae` |
| Requests #1963 | `1e4597398650…d1b0eb426` | `e6296f5a54de…d8a71301` |
| Requests #2317 | `1ebbe1056dc2…b5a2c8cd` | `1473b61cbace…c5365c0a1e` |

The Requests #2317 baseline direct anchors include the complete `Session.request`
body and related same-file spans. Requests #1963 retains the exact named
`SessionRedirectMixin.resolve_redirects` body. The more-itertools global pool
retains exact owners for `ichunked` and `chunked` from both `.py` and `.pyi`
source views. These anchors arise from query text and indexed definition
metadata; task target IDs are not inputs to retrieval.

## API and integration

The production module is `src/contextfish/retrieval_global.py` and exports:

```python
retrieve_global(
    index,
    task,
    diagnostics="",
    pins=None,
    counter=None,
    *,
    baseline=None,
    limit=128,
)
```

It also exports `RETRIEVERS = ("baseline", "bm25-global")`,
`RETRIEVAL_VERSION = "contextfish.retrieval.global-bm25f.v1"`, and
`RETRIEVAL_POLICY`. The caller should pass its existing `TokenCounter` and,
when it already has one, its costed baseline retrieval result. Root-owned CLI
and benchmark integration can dispatch `"bm25-global"` to this API while
leaving `retrieve()` and the default policy unchanged.

The theory reference for weighted-field BM25 is Robertson, Zaragoza, and
Taylor, [“Simple BM25 Extension to Multiple Weighted Fields” (CIKM 2004)]
(https://doi.org/10.1145/1031171.1031181). The broader BM25 framework is
described in Robertson and Zaragoza, [“The Probabilistic Relevance Framework:
BM25 and Beyond” (2009)](https://doi.org/10.1561/1500000019). No external code
or library was copied or added; global retrieval calls the in-repository
`evaluator_bm25` implementation.

## Verification

The focused tests cover anchor and exact-cost preservation, complete-body
selection for a rare name, negation/stale-source exclusions with diagnostic
override, file-balanced caps, trusted relationship filtering, valid endpoints
and the 4,096-edge bound, compact metadata, and input errors. The focused file
passes 6/6 tests; the full repository suite previously passed 161/161 before
this exclusion regression was added.
The promoted API also reproduces the development probe's exact candidate pool
fingerprints and relationship counts on all three frozen public bases.

```sh
uv run --extra dev --extra chess python -m pytest tests/test_retrieval_global.py -q
uv run --extra dev --extra chess python -m pytest tests/test_retrieval.py tests/test_evaluator_bm25.py -q
uv run --extra dev --extra chess python bench/bm25_global_probe.py --output /tmp/contextfish-bm25-global-probe-recheck.json
```

The development probe requires the explicitly unsealed fixture at
`/tmp/contextfish-evaluator-dev/fixtures.json` and exact frozen base trees under
`/tmp/contextfish-bm25-frozen-base`; it refuses non-development fixtures and
verifies each public base tree against its pinned bare Git commit. It does not
read or generate sealed confirmation data and makes no model calls.
