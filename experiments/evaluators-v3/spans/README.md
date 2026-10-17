# Span sizing and conditional coverage prototype

This directory contains an isolated fixed-pool evaluator prototype for the
selection weakness described in `docs/EVALUATOR_LOOP_REPORT.md`: compact
signatures can outrank implementation bodies when they expose the same task
coverage at a much lower token cost. The prototype adjusts span value and
coverage based on source evidence, sibling spans, current context budget, and
trusted relationships. It does not generate, remove, reorder, or rewrite
candidates. If a useful partial window is absent from retrieval, this evaluator
cannot create one; candidate-generation work would need a separately reviewed
wrapper.

## API and contract

Import `evaluate` from `evaluator_spans.py` and call
`evaluate(index, task, diagnostics, retrieved)`. The returned retrieval object
is a deep copy. It preserves candidate IDs, candidate order, source text and
metadata, costs, pins, and conflicts. Candidate `value` is bounded to 0–1000,
`covers` to 64 strings, and `reasons` remain explanatory strings. Existing
trusted retrieval relationships are retained; new edges are added only for
indexed or uniquely resolved same-file source relationships touching direct
task or diagnostic evidence, with a degree cap of four and an overall limit of
4096.

The separate `run_dev.py` wrapper compares baseline, structure, focus, and
spans using the greedy selector. It reads only the two named generated DEV
specifications and materializes temporary source trees below `artifacts/`.
It does not read confirmation rosters or run coding models. The output is a
retrieval and context-selection screen, not evidence of downstream coding
quality or coding-token savings.

## Frozen DEV screen

`artifacts/dev-screen.json` is the reproducible run over 18 generated DEV
cases (12 fresh-spec cases and 6 round2-spec cases), at 0.70, 1.00, and 1.35
times each case's declared budget. Costs use the repository's exact local
`tiktoken` encoding; times are local evaluator and selector wall-clock
measurements and should be read as rough comparisons.

At the 1.00 budget, spans raised fresh-spec positive recall from 0.692 to
0.731 and weighted recall from 0.688 to 0.734 versus structure. Mean selected
context grew from 153 to 312 tokens, while negative-hit rate stayed at 0.75.
The recall increase came from one `partial_source_window` case where a 1,942
token partial implementation span fit within the declared 2,400-token budget;
spans selected it and recovered one additional evidence requirement. This is a
clear recall-versus-context tradeoff, not a token saving.

On round2-specs, spans matched structure's 0.800 positive recall and 0.763
weighted recall, while adding the explicitly listed caller/helper relationship
in the one case that had a relationship requirement (relationship recall 1.0
versus 0.0). Mean context remained 281 tokens, negative-hit rate remained
0.875, and mean evaluator time rose from 3.73 ms for structure to 7.46 ms for
spans. At the 0.70 budget, spans had the same positive recall as structure on
both suites; it reduced mean context by about 3 tokens on fresh-specs and was
unchanged on round2-specs. The 1.35-budget result repeats the 1.00-budget
selection pattern. These generated DEV results do not establish a general
retrieval-quality or downstream coding benefit.

The screen reports positive and negative evidence recall, selected context
tokens, evaluator and selector latency, and selected-edge coverage. It is
intentionally honest about cases where extra recall requires a much larger
span. Read `artifacts/dev-screen.json` for case-level selections and pool
fingerprints.

## Adversarial checks

`test_spans.py` checks that a long cheap signature and same-literal stub cannot
out-rank a directly evidenced runtime body; a compact partial window is used
when a complete body does not fit; fallback spans retain bounded utility;
comment-only body matches do not promote a function; a diagnostic-anchored
caller/helper pair can receive a trusted edge; and the evaluator preserves
candidate identity, ordering, source, cost, pin, and conflict fields. These
checks validate the prototype's local contract, not generalization.

## Research context

- Repoformer studies selective repository retrieval and finds that a model can
  learn when retrieving additional repository context is useful, motivating a
  utility-per-cost decision instead of treating every relevant-looking item as
  independently valuable: [Repoformer (arXiv, 2024)](https://arxiv.org/abs/2403.10059).
- DyRetriever models partial dependency graphs for repository-level retrieval,
  supporting the idea that usefulness can be conditional on related callers,
  helpers, and tests. Its learned and validated graph pipeline is much richer
  than this conservative syntax-only prototype: [DyRetriever (arXiv, 2026)](https://arxiv.org/abs/2608.01927).
- Recent evaluation research separates retrieved relevance from whether a
  model can use the retrieved context and warns that simplified synthetic
  setups may not transfer to real programming tasks: [Redefining Retrieval
  Evaluation in the Era of LLMs (EACL 2026)](https://aclanthology.org/2026.eacl-long.391/)
  and [CUB: Context Utilization Benchmark for LLMs (ACL 2026)](https://aclanthology.org/2026.acl-long.1151/).

These sources support evaluating conditional context utility and realistic
context use; they do not validate this evaluator's heuristics. The prototype
uses only source facts already present in the serialized index and the fixed
candidate pool.

## Reproduction

From the repository root, run:

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:.:experiments/evaluators-v3/spans ./.venv/bin/python -m unittest discover -s experiments/evaluators-v3/spans -p 'test_spans.py'
PYTHONDONTWRITEBYTECODE=1 ./.venv/bin/python experiments/evaluators-v3/spans/run_dev.py --output experiments/evaluators-v3/spans/artifacts/dev-screen.json
```

`artifacts/frozen-manifest.json` records source-input hashes, artifact hashes,
and the frozen commands. Do not use this DEV screen as a substitute for a
separately run ordinary-versus-structure coding-agent comparison.
