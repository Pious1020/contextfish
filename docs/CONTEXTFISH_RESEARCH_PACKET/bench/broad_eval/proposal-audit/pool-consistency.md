# Cross-phase candidate-pool audit

The first reconstruction snapshot covers 14 actual structure-to-experimental
pack pairs. Every reconstructed candidate-pool hash matches the hash recorded
at packing time. Reconstruction uses the persisted initial syntax index plus
the actual compact selection problem's costs, pins, and conflicts; it reads no
agent implementation patch and does not regenerate a coding-model attempt.

For 12 pairs, candidate IDs, source text/spans/digests, costs, pins, conflicts,
and all other protected fields match except for the order of the `symbols`
list on some candidates. Sorting that list diagnostically makes the pool
fingerprints identical. Original hashes remain preserved. This is index
metadata ordering, not evidence that the experimental scorer mutated its
input pool. In `indexer.py`, reference/binding name sets are sorted with
`key=str.casefold`, leaving equal-casefold spellings (for example `D` and `d`)
dependent on set iteration order between Python processes. No frozen source
or evaluator was changed to correct this during the campaign.

This does not prove scorer-input equivalence: the neural `score_cli.py`
serializes the first 24 symbols in their existing order into its candidate
document. A symbol-order difference may therefore change neural inputs and
scores. The canonicalized fingerprint diagnoses an index-ordering issue;
it does not make the original inputs byte-identical or prove the difference
harmless to either scorer. Preserve this limitation in comparative claims.

The two Sphinx 10325 experimental pairs have a separate input discrepancy:

* Initial Phase A used ready03 manifest `52813be54f1ef5225331d52de3fb37a22f52f044d6edf6308e2bc65e80d1eb5f`.
* The final master plan, Phase B, and historical unlaunched Phase C v1/v2 use manifest `e5582375970da6f373033b09e5bbe8f5bca1b88d2d1aeb6cd06c33eb1d734ba0`. Executed Phase C v3 uses the actual Phase A manifest.
* The source commit/tree, issue text, interpreter, grader, limits, and three
  original arm configurations match. The task fields that differ are
  `diagnostics`, `eligibility`, and `split`.
* The original hint says “Use absolute Python executable … for all task arms;
  login shells are disabled by harness configuration.” The later hint says
  “Use the Python 3.9.6 executable at … for local Python tests.”
* This changes the agent prompt and the retriever query. Actual packs share
  114 of 128 candidate IDs, with 14 unique IDs on each side. Common candidate
  costs and source fields match, apart from symbol-list order.

The original Phase A Sphinx 10325 triad remains comparable internally because
all three arms used the same original hint. Its A-to-B comparisons do not
isolate scorer changes. Preserve all attempts and report this exception in
aggregate and task-level reporting; any matched-input sensitivity analysis
must disclose its exclusion rather than remove the runs from primary totals.
The original, unlaunched Phase C v1 plan matched Phase B's hint. Before any
Phase C model launch, Amendments 02 and 03 replace it with the v3 plan, which
copies the actual Phase A hint for this task. Task selection and arm rotation
are unchanged. This repairs replication provenance without an outcome-driven
rerun; the already executed A-to-B discrepancy remains disclosed.

The initial immutable numeric snapshot is
`pool-consistency.snapshot-20261014T0524Z.json`; `pool-consistency.json` may be
refreshed as more trials finish. The reproducible audit utility is
`bench/broad_eval/audit_pool_consistency.py`. Diagnostic canonicalization is
not a replacement for recorded provenance or a claim of byte-identical
metadata. Cross-phase coding comparisons remain exploratory time-block
comparisons even for tasks whose semantic pool inputs agree.

## Terminal A/B audit

The immutable `pool-consistency.final-ab-20261014T0606Z.json` covers all 58
structure-to-experimental pairs. All 116 reconstructed pack hashes match
their originals. Four pair fingerprints are exactly equal; 56 pairs have
identical candidate IDs and become equal only after diagnostic symbol sorting.
The remaining two pairs are the known Sphinx 10325 membership/input mismatch.

The audit also applies the exact frozen semantic document serializer without
loading a tokenizer or model. Across 29 semantic pairs, 22 have at least one
different common-candidate document: 101 of 3,698 compared documents differ.
The other seven pairs have identical serialized common-candidate documents;
this does not address Sphinx's unmatched candidates or changed query. Token
truncation and score effects were not tested. Original hashes and inputs are
unchanged; this is provenance diagnosis, not a corrected experiment.
