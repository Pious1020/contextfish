# Phase-C replication registration snapshots

Prepared 2026-10-14 before any Phase-C coding-agent attempt. V3 preserves the
v2 task list, actual Phase-A manifests, rotated runner arms, per-task limits,
and output paths. V1 and v2 remain intact for audit history; v3 is the only
plan eligible for a future launch because all plans target the same output
paths.

After v2 was prepared, the root proposal audit received an additional
semantic-symbol-order caution. The v2 dispatcher correctly rejected its
registration because that mutable audit file no longer matched the recorded
hash. V3 therefore embeds content-addressed snapshots of the explanatory
registration materials, including the current audit, the protocol and
amendments, the Phase-A roster and Phase-C v1 registration records, and the
selected Phase-A `run.json` provenance records. The v3 plan points its
registration checks only at those immutable copies.

V3 changes no task selection, input manifest, runner setting other than the
already registered one-step arm rotation, attempt count, or output location.
The Sphinx 10325 manifest remains the byte-identical manifest referenced by
its actual Phase-A `run.json`. This correction uses provenance and document
hashes only; no attempt outcomes, grader results, or agent patches were read.
The dispatcher and frozen Phase-A source are unchanged.
