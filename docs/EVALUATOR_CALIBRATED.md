# Calibrated source-evidence evaluator

`contextfish.evaluator_calibrated.evaluate(index, task, diagnostics, retrieved)` reranks the existing candidate pool with a frozen, regularized linear pairwise model. The evaluator changes optional candidate values and adds one reason. It retains candidate IDs, source text and spans, exact costs, covers, mandatory flags, conflicts, order, and relationship records. Pins keep their previous value because they are mandatory regardless of score.

Inference uses the retrieval value, task and diagnostic overlap with visible code/comments/text/path, exact query identifiers, explicit path/line anchors, candidate kind, test-path context, trusted graph edge kinds, and partial/fallback flags. Exact cost is preserved for the selector but is not a model feature. The final sigmoid maps the pairwise margin to an integer utility from 0 to 1000; it is not a relevance or agent-success probability.

The model follows the pairwise ranking setup in Burges et al.'s [RankNet paper](https://www.microsoft.com/en-us/research/publication/learning-to-rank-using-gradient-descent/): candidates within a task form ordered pairs, and a scalar score produces the ranking. This implementation uses a small L2-regularized linear function and logistic pair loss in pure Python. It does not include RankNet's neural network or train a score for candidates outside the supplied retrieval pool.

## Training data and validation

The frozen coefficients were fit from the development-only generated corpus at `/tmp/contextfish-evaluator-dev-v2/fixtures.json`. Its SHA-256 is recorded in the fit report. The corpus contains 12 generated cases across six archetypes, two cases per archetype. It is a development corpus, not a real held-out repository set. No confirmation cases were opened or used.

Labels come from the harness's independent positive `evidence` and explicit `negative_evidence` source predicates. A candidate matching more declared positive-evidence weight receives a higher target. Candidates matching explicit negative evidence receive full pair weight. Candidates matching neither remain unjudged; positive-versus-unjudged comparisons have weight `0.2`. Pair weights are normalized within each task. Eleven cases contributed a total of 85 pair comparisons. A candidate that merely appeared in an agent-read file was not labeled relevant.

Validation holds out each archetype in turn and trains on the other five. The metric is positive-only weighted evidence recall at K, where K is the number of declared evidence requirements. Across 12 development cases, the learned scorer reached `0.595` versus `0.369` for retrieval values. This is a small, generated-data stage-one screening result. It does not measure false-positive precision over unjudged candidates, agent usefulness, task success, or causal token savings. Two archetypes were flat, and the partial-source archetype regressed from `0.50` to `0.30`; grouped holdout does not remove all patterns shared by generated fixtures. The positive `partial_source` coefficient is likely annotation-specific: it comes from only two cases in that archetype, and its held-out fold regressed. It is not evidence that partial spans help generally.

The complete per-archetype report, fit settings, task IDs, pair count, and frozen coefficient literal are in [fit-report.json](evidence/evaluator-calibrated/fit-report.json). Reproduce it with:

```sh
uv run --extra dev --extra chess python bench/train_calibrated.py \
      --input /tmp/contextfish-evaluator-dev-v2/fixtures.json
```

The optimizer uses full-batch gradient descent for 1,600 iterations, learning rate `0.35`, and L2 coefficient `0.08`. Pair construction gives unjudged comparisons weight `0.2`; coefficients are embedded in `src/contextfish/evaluator_calibrated.py`, so normal inference has no training-data or model-download dependency.

## Research basis

RankNet frames learning to rank as query-local comparisons between retrieved documents and trains a real-valued scoring function from pairs. That supports this bounded candidate reranker design; it does not validate our code-context labels or utility claims. See the [original Microsoft Research paper](https://www.microsoft.com/en-us/research/wp-content/uploads/2005/08/icml_ranking.pdf). The [preference-based ranking paper by Ailon and Mohri](https://research.google/pubs/preference-based-learning-to-rank/) also presents ranking as pairwise preference learning; this implementation uses the simpler fixed linear scorer rather than their two-stage randomized reduction.
