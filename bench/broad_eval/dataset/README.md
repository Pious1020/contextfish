# Official held-out grader metadata

This folder contains selective SWE-bench Lite metadata for the frozen Django,
SymPy, and Sphinx roster. It is for official grader preparation only. It
contains upstream `test_patch`, `FAIL_TO_PASS`, and `PASS_TO_PASS` fields; it
does not contain or read the gold implementation `patch` column.

Keep these files on the grader side. Do not copy them into model-attempt
workspaces or prompts, and do not share them with the utility, semantic, or
span research teams. The per-repository JSON files use schema
`contextfish.swebench.grader-metadata.v1`; `index.json` records the pinned
source, exact columns read, task roster, and export digests.
