# Evaluator comparison design

This benchmark isolates the evaluator treatment from source retrieval and the
selector. Every arm receives the same generated Git commit, task text,
diagnostics, budget, tokenizer, candidate IDs and source text, candidate costs,
mandatory flags, and overlap conflicts. Evaluators may change candidate value,
coverage concepts, relationship edges, and scorer provenance. The selector is a
separate treatment: greedy and beam run for every task; stockfish runs on a
predeclared subset chosen from the case IDs ending in `-01` or `-03`.

The evaluator API is `evaluate(index, task, diagnostics, retrieved)`. It returns
the retrieval object with the same candidate pool and protected candidate
fields. `contextfish.evaluation` validates this boundary. The comparison driver
also reconstructs a fixed-pool fingerprint from original indexed source plus
the cost and constraints in each returned selection problem. It rejects a run
if source identity, content digest, cost, mandatory status, conflicts, or task
budget changes. `candidate_problem_sha256` is recorded per arm and is allowed
to differ between evaluators because it fingerprints value, coverage, and
relationship treatment as well.

## Generated source-evidence cases

The suite contains 24 deterministic source tasks: 12 development cases and 12
sealed confirmation cases, with two examples of each of six evidence patterns
in each split. They are newly written generated examples, not real heldout
issues or tasks. The expected evidence is authored from the generated source
before any evaluator comparison and does not depend on model behavior.

The six patterns are:

1. An exact response literal occurs in a function body and a separate function
   signature; credit requires the runtime body.
2. Documentation states stale behavior while executable source and a test
   establish the current rule.
3. A C++ caller, declaration in a header, and a regression test form a useful
   connected source set.
4. A decoder implementation, declared external dependency, and a failing-input
   test form complementary evidence.
5. The required branch lies inside a bounded partial function span and must be
   retained with a test.
6. The request describes behavior without naming the implementation symbols;
   the source filter and regression test establish the answer.

Evidence requirements use repository-relative paths and source literals or
symbols. Documentation decoys have separate negative evidence predicates.
Relationship requirements name both endpoint paths/symbols and a relation
kind. Reports include positive evidence recall, negative-evidence capture,
candidate-pool evidence availability, missing-source ceilings, relationship
edge and selected-endpoint recall, rendered token count, source verification,
selected source IDs/ranges/digests, objective fingerprints, and
index/evaluation/selection/total timing. If a required source item never enters
the fixed candidate pool, the report records it as a retrieval availability
ceiling and retains the task in the denominator.

`development.cases.json` is the training handoff. The confirmation cases and
their expected source evidence live separately in
`fresh-specs/confirmation.sealed.json`; evaluator teams receive only the
development materialization. After the teams finish, write a no-overwrite
freeze marker before comparing confirmation:

Before the first formal comparison, a source-only fit check found that the
required partial-function body was about 1,939 tokens, above the original
1,400-token budget. All four partial-window fixtures were amended to 2,400
tokens; their source, task text, and evidence are unchanged. The recorded
before/after hashes are in `fresh-specs/budget-amendment.json`. The current
development handoff is `/tmp/contextfish-evaluator-dev-v3/fixtures.json`;
the prior v1/v2 handoffs remain available for provenance.

```sh
uv run --extra dev --extra chess python bench/evaluator_compare.py \
  --freeze-only --freeze-marker-out /tmp/contextfish-evaluator-freeze.json
```

The freeze marker records both roster/spec digests, evaluator names, selectors,
and a digest of the Contextfish/evaluator and comparison code. Confirmation
loading checks those digests. Then run the sealed split:

```sh
uv run --extra dev --extra chess python bench/evaluator_compare.py \
  --split confirmation \
  --freeze-marker /tmp/contextfish-evaluator-freeze.json \
  --output /tmp/contextfish-evaluator-confirmation
```

Each output directory is new and contains `plan.json`, `results.jsonl`, and
`report.json`. The plan is written before any call to `pack()`. It freezes the
source commits, task IDs, budgets, evaluator list, selector list, search
limits, code digest, and primary metrics. Development comparisons use
`--split development`; they do not require opening the sealed file.

## Historical Requests preflight

The additional native development task is Requests #1963 on base commit
`110048f9837f8441ea536804115e80b69f400277`. This is a single development task
in the issue-only roster, not a heldout benchmark. Its offline grader drives a
two-hop POST → 303 → 307 redirect through a fake local adapter. It checks the
final method and keeps two positive controls for a single 303 and a standalone
307. Ten existing network-free Requests tests provide a small regression
subset. The grader is deliberately separate from the agent checkout and does
not inspect the upstream fix or future history.

The preflight archive is created from the exact base commit without Git
history. Record the baseline behavior and positive-control results under
`docs/evidence/evaluator-loop/requests-1963-preflight.md`. This native
adaptation is not the official SWE-bench harness; it does not claim full-suite
coverage or container isolation. The Python 3.9 environment is fixed at
`/tmp/contextfish-requests-eval-env/bin/python`.
