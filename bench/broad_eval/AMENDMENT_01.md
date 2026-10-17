# Exploratory neural negative control

Registered 2026-10-14 05:02 UTC, before any experimental-arm agent launch.
Phase A is running; its first 17 attempts have completed. Its implementation,
roster, grading policy, and planned 87 attempts remain unchanged.

Only the span proposal meets the development admission screen. Its modest gain
is one recovered evidence requirement in one generated case, with larger
selected context. The history-based proposal requires prior same-task evidence
and safely abstains on fresh tasks. The semantic proposals do not demonstrate
an admission-qualified improvement; preserve their rejection and all grids.

Given the user's explicit request for extensive real-agent testing, additionally
run the original fixed StaQC `.45 semantic / .30 structure / .25 BM25F` proposal
as an **exploratory negative control**, rather than treating retrieval metrics
as proof of coding performance. It is not an admission-qualified improvement.
The research team remained blind to the natural issue roster and all campaign
outcomes. Its final default API is frozen at evaluator SHA-256
`63918c9c95617446158787585115096934416f6f90b0e46a4e6980186f8143d0`.
No alternative model, fusion grid, or task-specific variant will be selected
using natural coding results.

Phase B therefore evaluates `greedy-spans_v3` and `greedy-semantic_v3` once on
**all 29 eligible issues**, using the same baseline retrieval pool, task,
diagnostics, source, 2,000-token pack budget, environment, and agent limits as
Phase A's structure arm. Rotate the two-arm order by original roster position.
Record the experimental adapter, registry, code, model, and dependency hashes
in addition to the unchanged package pipeline fingerprint. Test and fix the
adapter's scorer provenance before launch; never alter the frozen evaluator.

This adds no attempts beyond the protocol's original two-proposal allowance:
87 Phase A + 58 exploratory Phase B + at most 30 registered replications = 175,
within the 180-attempt ceiling. Keep at most four active task workers overall;
the existing launch deadline still applies. If time or usage is insufficient,
preserve incomplete cells and do not replace them with favorable cases.

Report the neural treatment explicitly as a negative control, whether it wins
or loses. Comparisons with Phase A are exploratory across separate time blocks.
Retain all unsuccessful agents and missing usage in the primary accounting.
