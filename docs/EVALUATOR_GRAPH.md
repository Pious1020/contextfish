# Graph bundle evaluator

Updated 2026-10-13. The function contextfish.evaluator_graph.evaluate(index, task, diagnostics, retrieved) returns a deep copy of the retrieval result with bounded source-graph rewards and task-grounded bundle coverage. It keeps retrieval's candidate pool and individual relevance values. Candidate IDs, paths, text, line spans, hashes, exact rendered costs, mandatory flags, and conflicts are preserved.

## Objective representation

The native selector scores a selected bundle \(S\) as:

\[
F(S) = \sum_{c \in S} value(c)
  + 100 \cdot \left|\bigcup_{c \in S} covers(c)\right|
  + \frac{1}{2}\sum_{c \in S}
      \min\left(500, \sum_{\substack{e \text{ joins } c\\ endpoints(e)\subseteq S}} bonus(e)\right).
\]

The evaluator leaves the retrieval value intact, keeps its source-grounded query concepts, and adds a test_reference:concept cover when a task-relevant implementation concept is connected to a test snippet by an accepted source-level edge. Repeated evidence for a cover earns no second coverage reward. This is binary query-focused coverage, a simple maximum-coverage form of representative selection. It is not a dense facility-location similarity matrix.

Positive pairwise bonuses express complementarity: a statically linked test and implementation, or caller and callee, receive a reward when both are in the bundle. The selected graph is sparse: at most four links and 192 aggregate endpoint bonus points per candidate, at most 4,096 links overall, and one strongest link per unordered pair. Each edge bonus is also small relative to the selector's 500-point endpoint ceiling. Edges between conflicts, partial spans, off-pool IDs, or structurally incompatible snippets are discarded.

This objective combines diminishing-return coverage with positive pair rewards. The latter create complementarity, so the combined function is not generally submodular and the usual approximation guarantee for pure submodular coverage does not apply. Search still scores complete candidate bundles using the same native objective.

## Link evidence and limits

The evaluator reads relationships generated from the repository index. It accepts only the existing confidence values static, resolved_import_binding, local_include, and syntax_inferred_unique_local_name. Unknown, unresolved, ambiguous, and missing-confidence edges contribute no score. The bonus table is deliberately conservative:

| Link kind | Source confidence | Pair bonus |
| --- | --- | ---: |
| Test reference | Resolved import binding | 86 |
| Test reference | Unique local syntax name | 52 |
| Code reference | Resolved import binding | 60 |
| Code reference | Unique local syntax name | 36 |
| Import/include | Static or local include | 32 / 28 |

The source index resolves some Python imports and bindings exactly. C/C++ call and type links inferred from a unique local name remain syntax-level hints; overloads, macros, build configuration, and other language rules can change the target. The evaluator labels these links as inferred support signals. They do not prove runtime behavior, test effectiveness, correctness, or causal usefulness.

A test-reference cover means that source syntax connects a test-role snippet to an implementation concept that matches the task or diagnostics. It does not claim that the test asserts that concept or catches the reported bug. This distinction follows work that combines information retrieval with static dependency exploration for concept location, while keeping the link's limits explicit ([DepIR](https://doi.org/10.1016/j.infsof.2012.09.013)).

Task coverage uses concepts already selected by retrieval after its source-text and corpus-frequency checks. Unique cover scoring gives repeated snippets diminishing returns without constructing a dense candidate-to-candidate graph. This borrows the representativeness/diversity framing of submodular document summarization ([Lin and Bilmes, ACL 2011](https://aclanthology.org/P11-1052/)). The implementation is narrower than facility location: facility location gives each represented need its best similarity to any selected item, while this evaluator uses binary query-concept membership. Sparse facility-location work motivates limiting pairwise graph edges for scale, but it does not validate this evaluator's heuristic weights ([Lindgren, Wu, and Dimakis, NeurIPS 2016](https://proceedings.neurips.cc/paper_files/paper/2016/file/d43ab110ab2489d6b9b2caa394bf920f-Paper.pdf)).

Complementary bundles are also an established retrieval objective ([Composite Retrieval of Diverse and Complementary Bundles](https://ieeexplore.ieee.org/document/6742606/)). Here, the bundle reward comes only from source-index links and the selector's fixed objective. No model calls, learned weights, correctness labels, or agent outcomes enter evaluation. The weights are initial heuristics and require independent bundle-quality measurement before promotion.

## Chess mapping proposal

**Proposal only; this evaluator does not modify or invoke the chess encoder.** A trusted dependency pair could map to two coordinated pieces: a linked candidate is weakly protected while its counterpart remains in the represented bundle, with the pair bonus translated into a small positional protection term. If one side is selected without a relevant linked counterpart, an experimental threat term could represent unresolved context. Query covers could remain separate objectives that discourage repeatedly choosing pieces for the same task concept.

This mapping must treat graph links as soft coordination hints. A source-level caller edge does not mean that either endpoint is required, and a test-reference edge does not establish that a test is effective. A chess experiment would need an ablation against material-only and feature-blind controls, plus bundle-level coding measurements. The current synthetic chess tournament does not model dependency protection or omitted-link threats.
