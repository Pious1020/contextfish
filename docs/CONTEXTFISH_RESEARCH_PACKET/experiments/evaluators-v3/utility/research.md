# Trajectory conditional utility prototype

## Decision

This is a post-attempt, same-task engagement overlay for a retry or follow-up
pack. It is **not admitted to a fresh-task coding trial**. The available runs
contain too few candidate-level test outcomes, no source-inclusion propensities,
and only five task identities across three repositories. A cold-start model
trained on these observations would either treat unread context as negative or
learn task/repository-specific behavior. Neither interpretation is supported.

The prototype accepts actual observed reads, retained edits, and test
diagnostics as positive weak evidence. It leaves candidates with no such event
unchanged. It does not infer that a read caused a patch, that an edit caused a
passing test, or that aggregate agent tokens belong to a particular span.

## API and evidence format

`utility.py` exports:

```python
evaluate(index, task, diagnostics, retrieved, *, trajectory_evidence=None) -> dict
```

The four-argument call is compatible with Contextfish's existing string
diagnostics and safely abstains when no typed evidence is supplied. The optional
`trajectory_evidence` keyword also lets a collector pass a typed object without
changing the existing diagnostics field. A caller may instead embed the object
at `diagnostics["contextfish_trajectory_evidence.v1"]` when diagnostics is
already a mapping.

The evidence object has schema `contextfish.trajectory_evidence.v1`:

```json
{
  "schema": "contextfish.trajectory_evidence.v1",
  "repo_key": "stable repository identity",
  "task_key": "SHA-256 of normalized exact task text",
  "current_context_ids": ["candidate-id-already-in-context"],
  "trials": [
    {
      "trial_id": "unique prior attempt",
      "repo_key": "stable repository identity",
      "task_key": "same normalized task key",
      "context_ids": ["candidate-id-already-in-context"],
      "events": [
        {"kind": "source_read", "candidate_id": "candidate-id", "outcome": "completed"},
        {"kind": "source_edit_kept", "candidate_id": "candidate-id", "outcome": "retained"},
        {
          "kind": "test_failure_reference", "candidate_id": "candidate-id",
          "outcome": "failed", "test_id": "test_case", "failure_class": "assertion"
        },
        {
          "kind": "test_recovered", "candidate_id": "candidate-id",
          "outcome": "failed_to_pass", "test_id": "test_case",
          "failure_class": "assertion"
        }
      ]
    }
  ]
}
```

An event may identify a candidate by its stable ID, exact source hash, or exact
path and overlapping line range. Test failures count only when an assertion or
runtime failure points into the source span. Collection and environment
failures are excluded. `test_recovered` must represent the same test failing
before a retained source edit and passing afterward; callers must establish
that sequence before emitting the event.

Evidence is applied only when repository key, normalized exact task key, and
the set of IDs in the condition context match. If diagnostics supplies its own
repository or context identity, those fields must agree as well. The evaluator
never adds candidates or source relationships. It mutates only `value` and
`reasons`, keeps IDs/source/cost/pins/conflicts fixed, and retains the existing
coverage and relationship caps.

The output values are ordinal engagement priorities: explicit read = 250,
source edit retained in the final agent patch = 650, source-specific failed
test diagnostic = 400, and same-test failure-to-pass after the edit = 900.
These fixed levels are deliberately labeled as a positive engagement proxy,
not a learned probability or measured task utility. Each candidate receives
the strongest matching level; repeated reads do not accumulate into a larger
score. The existing value remains the lower bound. Pinned and mandatory
candidates keep their value. Unread, unedited, untested, or otherwise unjudged
candidates receive no negative label.

## What the allowed old traces show

The audit reads the two authorized combined result indexes and only the exact
completed attempt artifacts named in those records. It does not inspect
grader checkouts or a reference patch. `trajectory_audit.json` contains
candidate-ID event summaries. A file-level edit maps to a candidate only when
the pack contains a single selected candidate from that file; ambiguous files
remain unlabeled.

Across the 64 completed attempts, the audit maps 145 successful read-to-candidate
matches across 30 attempts and maps file edits unambiguously to a single
selected candidate in five attempts (five candidate edit signals). It finds
seven actual pytest invocations
in three attempts: six pass and one fails during collection/environment setup.
No source candidate receives a test-failure reference or a test-recovery event.
All 64 attempts passed independent grading, so success outcomes do not separate
the existing treatments. The recorded aggregate token totals are treatment
outcomes; this dataset does not identify marginal per-candidate token utility.

`historical_replay.json` verifies that 52 packed attempts can be represented in
the API and that explicit read/edit signals flow through to candidate scores.
The replay records 152 candidate/signal-kind matches; scores change for 87
candidates across 23 attempts. With about 25 candidates per call, evaluator
latency was 0.51 ms median, 1.16 ms at the 95th percentile, and 1.27 ms maximum
in this local replay. It
deliberately replays each attempt's own
*post*-attempt events against its own pack. This is a wiring check only, not a
heldout result and not a candidate utility estimate.

The small development screen uses only the 12 generated cases in
`fresh-specs/development.cases.json` and the six generated cases in
`round2-specs/development.cases.json`. With no actual trajectory supplied, the
evaluator changes zero of the candidate values and exactly preserves the
screen's simple lexical ranker: 102 weighted evidence points, 20 negative
evidence points selected, and 2,932 approximate word-count cost units on both
sides. Those are generated source-evidence diagnostics, not coding-agent
outcomes or official heldout results.

## Why no learned cold-start ranker is included

Weak supervision is a plausible future path: Data Programming combines
heuristic labeling functions that may abstain and may conflict, rather than
pretending any one heuristic is ground truth. Here, however, reads and edits
are selected by what the agent was shown and by what it chose to inspect. A
candidate that was not opened is missing feedback, not a trustworthy negative.
Positive-unlabeled methods can work under specific assumptions about how
positives were selected; the original Elkan-Noto treatment assumes labeled
positives are selected randomly from the positive class. Agent actions here are
not randomly sampled from useful source spans.

Counterfactual risk minimization for logged bandit feedback uses action
propensities to address the fact that only the chosen action is observed and
also has to account for estimator variance. These old runs do not log candidate
inclusion propensities, randomized candidate additions, or candidate-level
outcome rewards. The five tasks also cannot support a learned ranker evaluated
on task and repository holdouts with a meaningful sample. For those reasons
this prototype keeps direct positive events as an optional same-task overlay
and leaves a fresh task unchanged.

Primary sources:

- Swaminathan and Joachims, [Counterfactual Risk Minimization: Learning from
  Logged Bandit Feedback](https://proceedings.mlr.press/v37/swaminathan15.html),
  ICML / PMLR 2015.
- Ratner et al., [Data Programming: Creating Large Training Sets, Quickly](https://papers.neurips.cc/paper_files/paper/2016/hash/6709e8d64a5f47269ed5cea9f625f7ab-Abstract.html),
  NeurIPS 2016.
- Elkan and Noto, [Learning Classifiers from Only Positive and Unlabeled
  Data](https://cseweb.ucsd.edu/~elkan/posonly.pdf), KDD 2008.
- Joachims et al., [Accurately Interpreting Clickthrough Data as Implicit
  Feedback](https://research.google/pubs/accurately-interpreting-clickthrough-data-as-implicit-feedback/),
  SIGIR 2005; this is a reminder that observed interaction depends on exposure
  and presentation, not an absolute relevance label.

## Components and licenses reviewed

Vowpal Wabbit documents contextual bandit data with an action probability and
observed reward/cost, and offers IPS and doubly robust estimators. Its upstream
repository uses BSD-3-Clause. LightGBM includes LambdaRank and related ranking
objectives under MIT. Both are credible future options after the collector has
randomized exposure and logs propensities/rewards. Neither was installed or
added as a dependency. No pretrained model, network service, or provider call
is used by this prototype.

- [Vowpal Wabbit contextual bandit documentation](https://vowpalwabbit.org/docs/vowpal_wabbit/python/latest/tutorials/python_Contextual_bandits_and_Vowpal_Wabbit.html)
- [Vowpal Wabbit upstream repository and license](https://github.com/VowpalWabbit/vowpal_wabbit)
- [LightGBM ranking objective source and MIT notice](https://github.com/lightgbm-org/LightGBM/blob/main/src/objective/rank_objective.hpp)

## Admission and next data to collect

Do not use this evaluator as an arm in the fresh 30-task comparison. It abstains
on fresh tasks by design. It can be tested on a second attempt for the same
task/repository after the first attempt has generated typed reads, retained
edits, and classified test diagnostics.

To estimate true conditional utility, future runs need randomized candidate or
bundle additions conditional on a fixed context, logged assignment
probabilities, candidate-level tool actions, exact edited line ranges, and
graded test outcomes. Token/time outcomes must remain at the attempt level
unless an experiment randomizes the specific candidate addition. Train and
evaluate with both task- and repository-grouped splits; never treat unread
context as a negative without a validated observation process.
