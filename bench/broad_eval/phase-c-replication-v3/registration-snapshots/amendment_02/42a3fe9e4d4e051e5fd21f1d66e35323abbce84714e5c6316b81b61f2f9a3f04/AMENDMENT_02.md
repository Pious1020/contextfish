# Phase-C replication provenance correction

Prepared 2026-10-14, before any Phase-C coding-agent attempt. This amendment
corrects the optional replication inputs using provenance only. No model
outcomes, agent patches, or grader outcomes were consulted.

The first Phase-C plan (`phase-c-replication/replication-plan.json`) copied
the final master-plan manifest for `sphinx-doc__sphinx-10325`. The actual
Phase-A `run.json` records that Phase A used the earlier ready03 manifest:

* Actual Phase-A manifest SHA-256:
  `52813be54f1ef5225331d52de3fb37a22f52f044d6edf6308e2bc65e80d1eb5f`
* Later master-plan manifest SHA-256:
  `e5582375970da6f373033b09e5bbe8f5bca1b88d2d1aeb6cd06c33eb1d734ba0`

The cross-phase provenance audit found the source commit/tree, issue text,
interpreter, grader, limits, and three arm configurations otherwise match.
The manifest differs in diagnostics, eligibility, and split fields, including
the Python-runtime hint; those differences affect the initial prompt and
retrieval. The v2 replication therefore copies the manifest referenced by the
actual Phase-A `run.json` byte-for-byte for this task. The other nine selected
tasks' actual Phase-A manifest hashes match the registered plan. All ten
actual Phase-A runner-config hashes match the registered plan; v2 changes only
the arm order in each copied config.

The first plan is retained unchanged for audit purposes and is superseded for
any launch by `phase-c-replication-v2/replication-plan.json`. V2 retains the
same first ten eligible tasks, one-step arm rotation, limits, and Phase-C
output paths. The two plans target the same output paths, so only v2 may be
launched. This is a provenance correction, not outcome-driven task selection
or evaluator tuning.
