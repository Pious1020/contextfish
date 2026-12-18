# Contextfish: solve the mathematics of conditional context utility

## The assignment

I am building Contextfish, a context optimizer for AI coding agents. I want you to solve its central modeling and decision problem as far as rigorous reasoning can take it. I am asking for an implementable mathematical design, supported by explicit assumptions and falsifiable consequences. A survey, a list of promising techniques, or advice to “use a better evaluator” is insufficient.

The core question is:

**How can we estimate the usefulness of individual source snippets AND the usefulness of combinations of snippets, conditional on a coding task, the agent's current information, its capabilities, and its remaining resources—and use those estimates to reduce total coding effort without sacrificing correctness?**

Some files are useful alone. Two useful files can repeat the same fact. Two apparently weak snippets can become essential together. A snippet useful early may add nothing after the agent has learned its contents. A compact signature can look extremely efficient while omitting the implementation that explains the bug.

I want the logic worked out in mathematical terms: representations, linear algebra, set functions, interaction matrices or tensors, probabilistic models, information theory where appropriate, discrete optimization, gradients and learning objectives, sequential decisions, uncertainty, and experimental identification. Use whatever mathematics the problem requires, but connect every important expression to an observable quantity, a defensible assumption, or an operation we can implement.

Try seriously to find a mechanism that could work. Also try seriously to falsify it. Do not declare the problem solved merely because you can write an objective function. Distinguish:

1. What follows mathematically from stated assumptions.
2. What can be estimated from available observations.
3. What requires newly collected experimental data.
4. What must be established by actual coding-agent evaluation.

Your central deliverable is one coherent, sufficiently specified solution candidate—not an unranked collection of research directions.

## 1. What I originally wanted

The project began with Stockfish:

- Stockfish evaluates chess positions and searches combinations of moves.
- Could we give source files or snippets usefulness ratings, then search combinations to find the highest-value context under a token budget?
- Could actual chess positions encode the context problem?
- Could the actual Stockfish engine or its neural evaluator be reused?
- If a literal chess mapping fails, can the deeper engine idea transfer: a well-defined state, meaningful actions, a strong incremental evaluator, bounded search, and rigorous empirical improvement?

I remain interested in a serious chess transposition. Do not dismiss it solely because the domains differ. But do not keep a literal mapping alive through wordplay, arbitrary board geometry, or an encoder that already computes the desired answer.

Separate three claims throughout:

**A. Literal Stockfish reuse:** an unchanged chess engine meaningfully optimizes encoded context decisions.

**B. Architecture transfer:** a newly trained context evaluator and source-native search borrow useful chess-engine techniques.

**C. Context optimization generally:** a context policy beats strong ordinary agent behavior, whether or not a chess engine is involved.

Evidence for one is not evidence for all three.

## 2. The precise problem I want solved

Do not treat “rate every file once, then pack the highest ratings” as the final formulation.

For task tau, observable agent state h, already available context S, and candidate snippet i, the relevant quantity is something like:

    Delta(i | S, tau, h) = F(S union {i} | tau, h) - F(S | tau, h)

F is not yet defined adequately. Defining and learning it is the problem.

The same snippet can have:

- High standalone value.
- Low marginal value because its information is already present.
- Negative marginal value because it distracts the agent, consumes scarce attention, or crowds out better evidence.
- Positive value only when another snippet supplies a contract, caller, schema, test, or implementation.
- Different value at another stage of the same task.
- Different value for a stronger coding model.

Resolve the relationship between semantic relevance, information coverage, agent knowledge, and actual decision utility. A task-to-code similarity score is not automatically any of these.

The specific request is: **derive a principled evaluator for individual snippets and combinations, and derive how the optimizer should use it.**

## 3. Evidence policy and how to use this prompt

This prompt is self-contained enough for an initial mathematical response. If repository access or attachments are available, inspect the implementation and authoritative reports before making claims about current behavior.

The project state summarized here is from October 14, 2026. Dates, model names, and measurements below describe recorded experiments. They are not forecasts.

Classify your claims as mathematical conclusions, empirical observations from the supplied evidence, assumptions, research hypotheses, or facts verified from external sources.

If browsing is available, verify relevant existing methods using primary papers, official repositories, and official documentation. Check that papers, code, weights, and benchmarks actually exist and that the named implementation supports the claimed mechanism. Existing local literature reports are leads, not permanent authority for current releases, feature flags, licenses, or benchmark numbers.

If browsing or files are unavailable, proceed from the supplied material and identify what you could not verify. Do not spend the response asking me a long list of preliminary questions.

This is initially a reasoning and research assignment. You can propose experiments and code, but do not pretend to have run experiments, trained a model, or verified a theorem when you have not.

## 4. Existing Contextfish architecture

Contextfish already exists as a local standalone Python CLI with a Rust selector. It is not merely an idea.

Its public commands include index, pack, bench, and doctor.

The current core pipeline is:

    repository + task + optional diagnostics + optional pinned files
        -> source index
        -> candidate retrieval
        -> candidate scoring
        -> budgeted selection
        -> source verification and exact final rendering
        -> initial context injection into a coding agent
        -> independent patch grading and usage collection

The normal packer makes no LLM call. Optional neural experiments run separately.

### 4.1 Indexing and representations

The index reads tracked source and supports explicitly pinned supported untracked text. It skips unsuitable binaries, symlinks, dependency/generated directories, and similar excluded material. It does not import or execute target repository source.

Python uses AST-based extraction. C/C++ has Tree-sitter-based extraction with bounded fallbacks. The system produces original source spans, not invented summaries.

Candidates can include full-file material, definitions, compact signatures, partial definitions, and bounded interior windows. A “candidate” is therefore not necessarily an entire file.

Each candidate has an ID, path, source line range, source-file hash, source text, kind, symbols, and applicable completeness metadata. The graph includes conservative source relationships with confidence limitations. Syntax-inferred references are not guaranteed compiler-resolved calls.

### 4.2 Retrieval

The ordinary retrieval path uses task/diagnostic anchors, corpus-frequency-aware lexical signals, source channels, and file-balanced capping. The normal candidate cap is approximately 128. The Rust protocol can accept larger bounded requests, but the candidate generator is itself a bottleneck.

A separate optional global BM25F-like retriever scores indexed spans before selecting the capped pool. It can admit an implementation that a fixed-pool reranker never sees, with additional local work.

An evaluator cannot select code absent from its candidate pool. An index that never exposes a useful representation also limits downstream selection.

### 4.3 Existing evaluators

Public evaluators include the original baseline, BM25F, structure, graph, a small calibrated ranker, and focus.

Structure adds bounded source-based evidence signals, including exact task identifiers, executable expressions, literals, and implementation-body evidence. It reduces some cheap-signature preference when a relevant complete body is available.

Focus favors affordable complete bodies when it finds strong source anchors such as a rare exact definition name or an executable assignment from the task. It falls back to structure when suitable anchors are absent.

These are heuristic usefulness proxies. The small calibrated ranker was trained on generated source-evidence preferences, not on true marginal coding-agent utility.

### 4.4 Existing selector objective

For selected candidates S, the current proxy objective contains:

    sum of candidate values
    + 100 * number of distinct declared coverage concepts
    + capped selected relationship bonuses

More precisely, the Rust implementation accumulates bonuses incident to each selected endpoint, caps each endpoint's contribution at 500, sums those capped totals, and divides by two using integer arithmetic.

Candidate costs are conservative rendered token estimates; source overlap conflicts and required pins constrain selection. The final complete context block is tokenized again and repaired if necessary. Mandatory material that cannot fit is an explicit error.

The objective already has some coverage saturation and complementarity. Therefore, simply recommending “marginal gains instead of fixed ranks” does not address the missing part. The current coverage concepts and relationship bonuses may be poor models of what the agent actually needs.

### 4.5 Existing search

- Rank fills the budget in a standalone utility-per-token order.
- Greedy recalculates marginal proxy gain as the bundle grows.
- Beam performs bounded add/swap/linked-pair exploration with a greedy incumbent.

Default beam settings include width 16, up to 10,000 attempted successor actions, and a 1,000 ms deadline. The incumbent guarantee concerns the proxy objective, not coding success.

The selector is already implemented in Rust. A blanket recommendation to rewrite everything in Rust does not address evaluator validity.

### 4.6 Rendering and fingerprints

The budget includes the emitted block's headings, paths, line metadata, code fences, separators, and pinned material. The default counted encoding is tiktoken o200k_base. Exactness for that encoding does not prove exactness for a provider's undocumented tokenizer.

Source hashes are checked before delivery. Partial definitions are labeled.

The system records:

- A candidate-pool fingerprint for source and constraint comparisons.
- A candidate-problem fingerprint that also includes values/objective inputs.
- Source, configuration, model, and experimental provenance.

For a search-only comparison, candidates, costs, representations, scores, relationships, constraints, and budgets must match.

### 4.7 A critical boundary

The latest large experiment tested **initial context seeding**, not an integrated replacement for the agent's entire evolving context.

The coding agent retained normal search/read/edit/test capabilities after receiving the pack. Contextfish did not control its internal message assembly, retention of old observations, KV cache, compaction, or every future tool result.

Do not claim the latest negative result disproves all dynamic context management. Equally, do not claim a proposed dynamic improvement has already been tested by this initial-pack adapter.

## 5. Define the state before choosing a model

Give an explicit notation table. At minimum consider:

- Task specification tau.
- Repository R at a source version.
- Candidate snippets and their possible representations.
- Current ordered visible context, not only a bag of selected files.
- Earlier observations that may have influenced the agent but are no longer visible.
- Current immediate subgoal, diagnostics, hypotheses, and unresolved questions.
- Remaining token, wall-time, and inference budgets.
- The coding model and agent policy.
- Tool affordances and the cost of recovering omitted information.
- Source freshness after edits.
- Uncertainty about the agent's internal knowledge.

Decide what is observable and what is latent. A closed-model API does not expose its hidden state or an exact inventory of facts it has internalized.

If you compress history into a feature vector, state the sufficiency assumption and how to test whether relevant information was lost. Do not silently equate “not in visible context” with “forgotten” or “never learned.”

If you use a set S, explain when ordering can be ignored. Injection location, source order, message role, duplication, and recency can change agent behavior even when the same source text is present.

## 6. Define utility in terms of the actual objective

The user wants lower total effort with comparable correctness. Pack size alone is not the goal.

Let Y be independently graded task success and let C be complete-attempt cost. C may be a vector containing input tokens, cached input, uncached input, output tokens, elapsed time, context-preparation compute, retrieval calls, and separate helper-model work.

A plausible primary problem is:

    minimize expected C under a specified scalar cost model
    subject to success not falling below the reference by more than delta

But that statement is incomplete. Specify the population, policy, task weighting, failure handling, and acceptable delta. If you use a scalar reward such as success reward minus cost, explain the tradeoff and why it does not reward cheap failure.

Distinguish:

1. Intrinsic relevance to the task.
2. Information absent from the agent's current state.
3. Effect on its next decision.
4. Effect on complete-attempt success.
5. Effect on complete-attempt cost.

These quantities can disagree.

One useful interventional definition might compare outcomes under do(include snippet/bundle) and do(omit it), conditional on a well-defined state and continuation policy. Define the intervention carefully. Adding a snippet and removing a snippet under a fixed budget may compare different competing contexts.

An abstract counterfactual expression is not yet an estimator. Explain which terms are observable and what experimental design identifies them.

## 7. The individual-plus-interaction model

Start with the simplest nontrivial mathematical baseline:

    x in {0,1}^n
    F(x | tau,h) = b(tau,h)^T x + (1/2) x^T Q(tau,h) x

Take Q symmetric with zero diagonal unless you justify another convention.

Then the discrete marginal gain of adding an unselected i is:

    Delta_i(x | tau,h) = b_i(tau,h) + sum_j Q_ij(tau,h) x_j

Here:

- b_i is standalone utility relative to the specified baseline context.
- Negative Q_ij can model redundancy or interference.
- Positive Q_ij can model complementarity.
- The task and agent state condition both the standalone and interaction terms.

The marginal formula above holds with those coefficients fixed during the comparison. If a candidate changes the conditioning state and therefore changes b or Q, derive the additional terms or define a consistent update/continuation model. Do not mix a fixed-state set objective with a changing-state evaluator without explaining the difference.

Work out a complete example:

- A has standalone value 10.
- B has standalone value 9.
- C has standalone value 6.
- A and B largely duplicate information, with Q_AB = -8.
- C supplies a distinct necessary fact.

After selecting A, B adds only 1 whereas C adds 6. With unit costs and a two-item budget, independent ranking chooses A+B with modeled value 11; joint selection chooses A+C with modeled value 16.

This example is illustrative, not empirical evidence or a calibrated utility scale.

Now solve the hard questions:

- How should b and Q be obtained without hand-labeling all n squared pairs?
- Is a global Q meaningful, or must interactions depend on tau, h, and already selected evidence?
- Can the same pair be redundant for one question and complementary for another?
- Are negative marginal gains allowed? If not, what real behaviors are excluded?
- What failures cannot be represented by pairwise terms?
- Does the candidate representation create spurious redundancy by duplicating source ranges?
- How does an interaction model handle the same fact expressed with different names?
- How does it avoid marking a caller and implementation redundant merely because they share identifiers?

Do not stop at this quadratic model. Determine whether it is an adequate approximation and provide tests that would reject it.

## 8. Coverage, redundancy, complementarity, and higher-order structure

Compare several mathematical families rather than treating “similarity” as the solution:

1. Saturating coverage over task-relevant facts or requirements.
2. Facility location or representative-set objectives.
3. MMR-like relevance-minus-similarity.
4. Signed quadratic interactions.
5. Hypergraph terms for three-way or higher-order dependencies.
6. Set encoders or attention-based bundle evaluators.
7. Latent-variable evidence models.
8. Decision-theoretic value of information.

For each family, identify exactly what it can represent and what it loses.

For a coverage model, explain how latent facts are defined and inferred. If a noisy-OR expression is used, state the probabilistic assumptions rather than implying the product formula proves independent evidence.

For submodularity, distinguish diminishing returns from useful complementarity. The fact that two files overlap does not imply the entire objective is submodular. A schema, decoder, and caller may form an AND-like requirement.

For a quadratic form, specify normalization, sign conventions, and the role of its spectrum. Do not assume a similarity Gram matrix automatically yields the desired redundancy/complementarity structure. If Q is positive semidefinite, explain what that means for maximizing the chosen objective and whether its interaction signs fit the problem.

If using Q approximately equal to U D U^T, explain how signed D, rank, task conditioning, and diagonal treatment affect expressiveness, evaluation cost, and identifiability. Address cases a low-rank model cannot express.

If higher-order interactions are necessary, propose a sparse or structured mechanism and a way to discover them. “Use a giant tensor” is not a practical solution.

## 9. Linear algebra and vector calculus requirements

I explicitly want the underlying mathematics, not an architectural metaphor decorated with equations.

For your preferred model:

- Define every vector, matrix, tensor, dimension, domain, and normalization.
- State what each dimension represents or why a latent basis is appropriate.
- Give the forward computation for standalone, pair, and bundle values.
- Derive exact discrete marginal updates where possible.
- Derive gradients of the training objective with respect to learnable parameters.
- Explain any continuous relaxation and how it relates to feasible discrete selection.
- Explain the optimization difficulty, approximations, and possible failure modes.
- State computation and memory costs in n, embedding dimension d, selected-set size k, graph size, and search nodes.
- Show what can be cached and incrementally updated.
- Address feature freshness, edited files, changing subgoals, and invalidation.

If embeddings are used, state what they are trained to preserve. Cosine similarity is a geometric relationship, not a proof of decision redundancy.

If gradients require access to a frozen coding model's internals, identify that dependency. Do not claim an ordinary closed API permits backpropagation through the coding agent.

A binary selection vector does not have an ordinary continuous gradient by itself. Specify the extension, relaxation, sampling expectation, or surrogate being differentiated. If using a multilinear extension under independent Bernoulli inclusion, explain how hard budget/conflict conditioning changes the sampling distribution and the relevant derivatives. A smooth surrogate's gradient need not preserve discrete marginal gains.

If policy gradients are proposed, give the sampling distribution, reward, baseline/control variate, feasibility treatment, and variance problem. If differentiating only a surrogate evaluator, state that clearly.

Supply a small numerical worked example showing both evaluator computation and one parameter update. Clearly label invented numbers.

## 10. The hidden issue: information value depends on the agent

The same code can help one agent and distract another. Information already present in model pretraining, conversation history, a repo map, or a previous read can change marginal value.

Decide whether F is:

- A source-evidence coverage function.
- A predictor of what the agent will read.
- A predictor of successful edit locations.
- A predictor of a grading outcome.
- A predictor of remaining token/time cost.
- A conditional causal treatment effect.
- A multi-output model of several of these.

These are not interchangeable targets.

Explain how the model distinguishes:

- Evidence that resolves an actual uncertainty.
- Evidence that is relevant but already understood.
- Evidence that is attractive to the agent but causes an unproductive detour.
- Evidence that increases local testing and token use while improving robustness.
- Evidence unnecessary for one valid solution but useful for another.

If information theory is useful, define the random variables. Information about a correct patch or hidden failure mode may matter more than information about the repository generally.

Do not equate entropy reduction with task utility without the decision-theoretic bridge. Explain the effect of model misspecification, attention limits, misleading comments, and incorrect source relationships.

## 11. What data can actually teach this evaluator?

This is one of the central research challenges.

Existing traces do not identify snippet-level causal utility:

- Read frequency is exposure-biased.
- Changed files are not a complete list of needed context.
- Unread snippets are not reliable negatives.
- A successful pack does not make every included snippet useful.
- Regressing a terminal reward onto all included snippets does not resolve credit assignment.
- Replaying post-attempt observations into the same attempt's pack is a wiring check, not a predictive result.

Design a data-generation and learning strategy that can estimate standalone and conditional combination effects with tolerable cost.

Consider, critically:

- Randomized inclusion/omission conditional on a fixed context.
- Budget-matched swaps.
- Small factorial experiments for suspected interactions.
- Paired continuation forks at an identical observable decision point.
- Whole-policy randomized trials before snippet-level actions.
- Logged action probabilities and support/overlap.
- Weak supervision with abstentions.
- Preference learning.
- Counterfactual or doubly robust estimation.
- Distillation from expensive teachers.
- Relevance labels as auxiliary supervision.
- A curriculum of synthetic tasks followed by natural tasks.
- Active learning targeted at uncertain/high-impact interactions.

Choose a concrete scheme. Specify the logged fields, intervention unit, randomization distribution, outcomes, estimator, losses, regularization, and train/evaluation split.

If the intervention sampler rejects infeasible bundles, account for its actual assignment probability. Do not assume independent Bernoulli inclusion remains independent after conditioning on a hard budget.

If paired continuations are impossible in a closed CLI, describe a feasible alternative and what it fails to identify.

If an estimator needs known propensities, show where they come from. Do not retrofit invented propensities to deterministic historical packs.

Address generalization across tasks, repositories, coding models, and tool policies. Estimate the data burden under clearly labeled assumptions. Give an initial small development experiment and a larger confirmation design rather than assuming unlimited trajectories.

## 12. Separate what is identifiable from what is not

Tell me whether the desired utility can be recovered from ordinary passive traces at all.

If two different utility models explain all existing observations but recommend different packs, exhibit a small counterexample. Identify the minimal additional intervention or structural assumption that distinguishes them.

If full causal utility is too expensive to learn, propose a defensible decomposition:

- Which components can come from static source analysis?
- Which can come from semantic retrieval?
- Which can come from task-conditioned evidence modeling?
- Which require behavioral outcomes?
- Which should remain uncertain or trigger abstention?

Derive a useful approximation under explicit assumptions. Do not hide the entire unsolved problem in an undefined function, a learned world model, or a perfect “agent knowledge vector.”

This section should explain precisely what mathematical reasoning can solve and what irreducibly requires empirical information.

## 13. Representation is part of the decision

A file can be represented as:

- Path or symbol name.
- Signature or contract.
- A relevant implementation window.
- A complete function.
- Supporting types or imports.
- A full file.
- A structured summary with source references.
- A reference that the agent can expand later.

Derive the selection problem when representations are mutually exclusive, nested, or share source/token regions.

A compact signature is genuinely sufficient for some tasks; a full body is necessary for others. Always preferring bodies is not the answer.

Account for:

- Exact source overlap.
- Semantic overlap across nonidentical source.
- Shared headers and formatting overhead.
- Incomplete windows that lose required control flow.
- Nonadditive rendered token costs.
- Source edits invalidating representations.
- The cost of expanding a reference later.
- Summary errors and the cost of generating/verifying summaries.

Decide whether the evaluator should score representations directly or score facts and then optimize their realizations. Show the implications with an example.

## 14. How search should use the evaluator

Given the preferred evaluator, derive an actual decision algorithm.

Compare:

- Independent ranking.
- Marginal-gain-per-cost greedy.
- Greedy plus best singleton/pair safeguards.
- Beam or local add/remove/swap search.
- Exact optimization on small instances.
- Branch and bound with valid upper bounds.
- A mixed-integer or CP-SAT formulation.
- A learned policy that directly selects actions.
- Sequential planning if future tool observations matter.

Explain which baselines are appropriate for the objective's structure. Do not apply a submodular approximation guarantee to a function with unexamined positive synergies.

Show a small case where greedy provably misses a useful complementary pair, then show how your algorithm handles it.

Also show a case where deeper search cannot help because the evaluator is wrong.

Make search conditional on expected benefit. Derive a stopping/admission rule using evaluator uncertainty, optimization gap, or expected net value. Extra search has real cost, and maximizing a misspecified score more precisely can worsen outcomes.

Quantify the distinction between:

1. Candidate/representation failure.
2. Evaluator error.
3. Optimization error.
4. Agent response to the delivered information.

Propose an oracle ladder or ablation sequence that locates each bottleneck without using oracle information in deployment.

## 15. Multi-turn context management and control

Determine whether the best version should remain an initial packer or become a dynamic controller.

Potential actions include retrieve, inspect, include, expand, retain, compress, replace, evict, and do nothing.

A dynamic policy must consider future needs, refetch cost, source freshness, repeated prefixes, and the agent's changing subgoal.

If you formulate an MDP or POMDP:

- Define state, observations, actions, transitions, reward, and horizon.
- State what the controller observes.
- Distinguish known source/context bookkeeping transitions from unknown agent reasoning transitions.
- Derive a Bellman equation or an appropriate alternative.
- Explain what a lookahead node actually simulates.
- Identify where a world model would come from and how its error is validated.
- Explain why a myopic policy might suffice or fail.

Do not assume cheap deterministic rollouts through an LLM's future reasoning.

If you introduce a budget Lagrange multiplier or shadow price, derive its interpretation and update rule. Explain how it changes under time pressure or declining remaining context.

Consider whether the best initial action is no additional context. An optimizer should be able to abstain when ordinary tool use is already efficient.

## 16. Can NNUE-style incremental evaluation transfer?

The original interest includes Stockfish's evaluator. Investigate the transferable computational mechanism rather than assuming chess-trained weights understand code.

For example, an incremental representation might maintain:

    a(S) = b + sum_{i in S} phi_i

with task-conditioned features and a subsequent nonlinear evaluator.

This is only a starting expression. Determine:

- Whether additive accumulators retain enough information for redundancy and complementarity.
- Whether sparse, signed, second-order, attention-based, or graph features are needed.
- How adding/removing a snippet updates the representation.
- Which operations are genuinely incremental.
- What recomputes when the task/subgoal changes.
- What recomputes when source changes.
- Whether a sum encoder confuses different evidence bundles.
- Whether a learned context model can be fast enough for thousands of search nodes.
- Whether incremental evaluation adds value relative to cached pairwise interactions.

Specify an architecture and derive its update equations and computational complexity. State the training target. Reusing an architecture is different from reusing a pretrained chess network.

If actual NNUE code is proposed for reuse, identify the relevant abstraction boundary and verify source/license constraints. Do not assume the entire chess engine is a generic optimizer.

## 17. A serious test of literal chess transposition

If literal Stockfish reuse remains plausible, formulate the mapping rigorously.

At minimum define:

- The class of context problems supported.
- The encoder from context states to legal chess positions.
- The mapping from legal source actions to chess moves.
- The decoder from principal variations to feasible context decisions.
- The meaning of the opponent.
- Token capacity, pins, conflicts, source dependencies, redundancy, and representation choices.
- What evaluation ordering or decision quality is preserved.

An exact transition-preserving mapping might require a commuting relation of the form:

    encode(T_context(s,a)) = T_chess(encode(s), encode_action(s,a))

An exact isomorphism is not automatically necessary; a weaker approximate reduction may suffice. If you propose one, specify the decision loss, distortion, or sufficient ranking property it preserves.

Answer:

- Is this a generic reduction, or only a restricted gadget construction?
- How many candidates and relationships fit?
- What happens to later moves, not just the root capture?
- Are side-to-move, check, mate, sacrifices, and opposition meaningful or artifacts?
- Is minimax appropriate when missing information is uncertainty rather than an adversary?
- Does encoding already require the conditional evaluator we are trying to discover?
- Can arbitrary board geometry dominate task semantics?
- Can the same work be done more directly with a native optimizer?
- What is the engine's advantage after encoder compute is included?

Require invariance tests under relabelings that preserve the source problem and sensitivity tests for arbitrary board layouts. Distinguish legitimate changed dependency structure from meaningless geometric perturbations.

Keep material-only, relation-blind, equal-node/compute, and source-native controls. Specify a falsifiable acceptance test before another coding experiment.

If the literal route is dominated, demonstrate the reason carefully and preserve any useful architectural transfer.

## 18. Actual chess experiments already performed

Do not propose these exact experiments as though they have not been tried.

### 18.1 Capture-based mapping

An implemented version maps candidate snippets to black pieces capturable by a white queen.

- Marginal usefulness per token becomes one of four piece-value tiers.
- Relative token cost becomes one or two squares of distance.
- Alternatives are handled in tournaments of groups of up to eight.
- The chosen root capture selects a snippet.
- An external ledger updates context and recomputes the next marginal ratings.
- Pins, token budgets, and overlap conflicts remain external constraints.
- Subsequent chess moves originally had no coding-action meaning.

This uses an actual external Stockfish 18 executable, not a fake chess heuristic.

Controls include material-only selection and a blind encoding that removes usefulness/cost distinctions.

On five generated source-evidence fixtures, required evidence recovered was:

| Method | Evidence requirements recovered |
|---|---:|
| Rank | 9/13 |
| Greedy | 10/13 |
| Beam | 13/13 |
| Material control | 10/13 |
| Stockfish, layout seed 0 | 12/13 |
| Stockfish, seed 1 | 10/13 |
| Stockfish, seed 2 | 9/13 |
| Stockfish blind | 9/13 |

These are development diagnostics, not heldout coding results.

On a Stockfish-source tracing task, all variants recovered 0/5 required evidence groups. An earlier pool diagnostic found only two complete required groups available in the candidate pool.

In 16 actual coding-agent attempts on two historical development issues, all arms passed independent grading. Stockfish used 19.8% more total tokens than greedy on more-itertools and 23.8% more on Requests.

Warm single selection timings were approximately:

- Stockfish-source task: Stockfish 1.385 seconds over 287 boards; greedy 0.012 seconds; beam 0.017 seconds.
- Requests task: Stockfish 2.516 seconds over 642 boards; greedy 0.013 seconds; beam 0.018 seconds.

These measurements are not stable timing distributions. They show an overhead that better downstream behavior would have to repay.

### 18.2 Dependency-as-guarded-capture mapping

A later probe gave a missing trusted source dependency a tactical guard. Capturing an importer could expose the queen to a recapture. Supplying the dependency removed that guard.

In six controlled seed/node comparisons, the expected recapture appeared in every guarded principal variation. Supplying the target produced the matched blind position/results.

Thus, the engine responded to a deliberately encoded dependency tactic.

But across 96 generated-development source-pack arms, risk versus blind encoding changed the chosen set in only 3/48 matched pairs, including one evidence loss. Further chess moves still lacked general context-action semantics.

This establishes a local tactical analogy, not an effective context optimizer.

## 19. Earlier evaluator research

The project has already tried several plausible heuristics and learned relevance approaches.

### 19.1 First evaluator loop

On generated confirmation evidence tasks, weighted macro evidence recall was:

| Evaluator with greedy | Recall |
|---|---:|
| Original baseline | 0.569 |
| BM25F | 0.652 |
| Structure | 0.686 |
| Graph | 0.486 |
| Small calibrated ranker | 0.488 |

BM25F and structure advanced to 48 real-agent development attempts on three historical issues, four repeats per arm. All attempts passed.

Structure used 7.4% fewer total tokens than original greedy in aggregate, but regressed on one task. Three familiar issues and a success ceiling do not establish a general effect.

### 19.2 Retrieval plus focus

A further 16-attempt development comparison tested structure against global retrieval plus focus. All passed.

Global focus used 0.81% more total tokens, despite 23.3% less uncached input. Both newly added issues regressed in total tokens; familiar issues improved in aggregate.

One regression occurred even though the new pack included relevant implementation bodies the control omitted. More relevant initial source did not guarantee less downstream agent work.

This loop totaled 64 development attempts. Keep it separate from later campaigns.

### 19.3 Pretrained embedding and reranking probes

A pinned Jina code embedding probe performed poorly on its generated positive-versus-decoy screen: 17.4% ranking accuracy versus BM25F's 82.6%. Increasing the context length to remove observed truncation did not repair that screen.

A later pinned StaQC MiniLM reranker fused neural, structure, and lexical scores. It failed generated development admission and was retained as a registered negative control for the broader real-agent campaign.

These results reject particular models/configurations, not all neural relevance models.

### 19.4 Span and history proposals

A span proposal favored affordable implementation bodies and source relations. It recovered one additional generated development requirement in one screen, increased selected context, and did not improve broad coding outcomes.

A trajectory utility prototype accepts typed same-task observations but abstains on fresh tasks. Its values are ordinal engagement signals, not causal utility.

An audit of the old 64 attempts found 145 read-to-candidate matches, five unambiguous candidate edit signals, and no source-linked failure/recovery labels suitable for the desired learning target.

There were no logged snippet-inclusion propensities. These traces do not justify a cold-start causal utility model.

## 20. Latest broad actual-agent campaign

This is the most important empirical constraint on a new proposal.

The fixed roster contained 30 issues across Django, SymPy, and Sphinx. One Sphinx issue was ineligible before trials because malformed official pass-to-pass selectors ran zero tests. It was retained as ineligible and not replaced.

The primary campaign therefore contains 29 eligible issues:

- 10 Django.
- 10 SymPy.
- 9 Sphinx.

Five methods produced 145 primary attempts. Every eligible issue had one attempt per method.

All arms used Codex CLI with the recorded gpt-6-luna model at max reasoning, a 240-second agent wall limit, fresh historical source checkouts, and task-specific native environments. Context arms received an initial pack capped at 2,000 tokens and then retained normal tools.

These are native adaptations using official regression tests, **not official SWE-bench harness results**.

### 20.1 Primary results

| Method | Solved / 29 | Total token change vs ordinary | Uncached-input change | Benchmark elapsed change |
|---|---:|---:|---:|---:|
| Ordinary agent search | 18 | Baseline | Baseline | Baseline |
| Structure | 16 | +5.2% | +0.3% | +28.1% |
| Focus + global BM25 | 18 | +6.4% | +9.3% | +62.7% |
| New spans evaluator | 16 | +13.6% | +3.5% | +37.1% |
| New neural evaluator | 16 | -2.8% | -5.0% | +33.1% |

Token comparisons use the same 28 tasks with complete observed usage for all five methods, including failed attempts. Solve counts and elapsed comparisons retain all 29 tasks.

Two SymPy 13043 attempts timed out without recoverable final token usage: ordinary and spans. Those failures remain in the solve denominator; unavailable usage is not zero.

Structure, spans, and neural each had two ordinary-only solves and zero treatment-only solves. Focus traded one ordinary-only solve for one focus-only solve.

Repository solve counts:

| Repository | Ordinary | Structure | Focus | Spans | Neural |
|---|---:|---:|---:|---:|---:|
| Django | 9/10 | 9/10 | 9/10 | 9/10 | 9/10 |
| SymPy | 4/10 | 3/10 | 5/10 | 3/10 | 3/10 |
| Sphinx | 5/9 | 4/9 | 4/9 | 4/9 | 4/9 |

The outcome is **no demonstrated overall efficiency gain**. The neural arm's token reduction coincides with fewer solved issues.

### 20.2 Timing interpretation

Benchmark elapsed includes checkout/setup, context construction, agent execution, and independent grading. It is not pure deployment latency.

Median measured pack construction:

- Structure: 26.1 seconds.
- Focus/global: 53.7 seconds.
- Spans: 26.6 seconds.
- Neural: 34.9 seconds.

The pack timer excludes tokenizer initialization/import startup.

Summed agent-process time changed by approximately +2.4%, +10.2%, +10.4%, and -4.5%, respectively. Shared load and archival I/O affect timing.

Earlier profiling found selector work on the order of milliseconds, with global retrieval a larger measured packing stage. A complete native rewrite is not supported as the primary answer to the quality problem. Warm caches, indexing reuse, and targeted profiling still deserve consideration.

### 20.3 Known input-comparability limitations

For Sphinx 10325, Phase A used an earlier runtime hint than Phase B. Source/interpreter/grader matched, but prompt/query and retrieval pool differed: 114/128 candidate IDs were shared.

The original Phase-A triad remains internally comparable. Its A-to-B comparison is exploratory.

A preidentified sensitivity analysis excludes that issue from cross-phase comparisons:

- 28 tasks remain.
- 27 complete usage pairs remain.
- Spans uses 2.8% more tokens.
- Neural uses 9.9% fewer tokens.
- Ordinary solves 17/28; neural and spans solve 15/28.

That sensitivity does not restore solve parity.

There is also nondeterministic symbol ordering. Of 58 structure-to-experimental pool pairs, only four exact original fingerprints match; 52 more match after diagnostic symbol sorting; two are the Sphinx 10325 input/membership differences.

The neural serializer uses stored symbol order. Exact serialized documents differ for 101 of 3,698 common candidates across 22/29 pairs. The audit did not establish tokenizer/score equivalence. Diagnostic canonicalization was not applied to actual trials.

Do not call all cross-phase comparisons perfectly isolated scorer experiments.

### 20.4 Replication and audit

An additional fixed 30-attempt replication phase hit an account usage limit. All 30 agent processes failed without completed-turn usage. Three nonempty partial patches passed grading; these are preserved partial outcomes, not clean replications.

The dispatcher continued queued jobs after quota failure, contrary to the registered stop-on-unavailability intention. The final audit was delayed.

The terminal independent audit covers all 175 grading outputs. The final artifact manifest verified 4,201 files, and 28 archived working-copy pairs passed payload/hash verification.

Complete native prelaunch dependency locks were not captured. Recorded inventories cannot prove every dependency stayed pinned. Timestamp observation lag also prevents strict proof of the intended global concurrency cap; neither an actual over-cap event nor strict compliance is established.

The campaign is complete with documented deviations, not a pristine replication study.

All previously exposed tasks and outcomes should now be treated as development evidence for any next iteration. Do not tune on them and then relabel them untouched evaluation.

## 21. What current-agent context management already does

Earlier project research examined a local historical Claude Code source snapshot and OpenCode, plus primary documentation and papers.

The local Claude snapshot identifies itself as a source-map mirror/leak. It is historical evidence with build/runtime-gated code, not proof of current shipped defaults.

Observed mechanisms included:

- Model-directed search and bounded reads.
- Repeated-read suppression.
- Large-output persistence with previews/references.
- Tool-output budgeting.
- Optional microcompaction.
- Conversation summarization.
- File restoration after compaction.
- Durable memory indexes and progressively loaded topic files.
- Deferred tool schemas.
- Subagents with separate contexts.

Some paths were gated or incomplete in the local checkout. Do not infer universal deployment from the presence of a function.

The relevant competitive baseline is an adaptive agent that already searches intelligently, not an agent that blindly loads the whole repository.

Aider-style repository maps, graph ranking, hybrid retrieval, observation masking, summaries, learned code pruning, and progressive disclosure are prior-art categories the proposal must confront.

Dynamic pruning and “use dependencies too” are not automatically novel.

## 22. Research leads to verify

The following are leads from previous research, not blanket endorsements or fresh verification:

- Official Stockfish source and NNUE/search architecture: https://github.com/official-stockfish/Stockfish
- Fishtest experimental infrastructure: https://github.com/official-stockfish/fishtest
- Aider repository-map implementation: https://github.com/Aider-AI/aider
- SWE-Pruner: https://github.com/Ayanami1314/swe-pruner and https://arxiv.org/abs/2601.16746
- Observation masking versus summaries, The Complexity Trap: https://arxiv.org/abs/2508.21433
- LaMR: https://arxiv.org/abs/2605.15315
- ACON: https://github.com/microsoft/acon
- Agent Retrieval Bench: https://github.com/eyuansu62/agent-retrieval-bench
- ContextBench: https://github.com/EuniAI/ContextBench
- OR-Tools: https://github.com/google/or-tools
- Vowpal Wabbit: https://github.com/VowpalWabbit/vowpal_wabbit
- submodlib: https://github.com/decile-team/submodlib
- Caffeine admission/eviction design: https://github.com/ben-manes/caffeine
- Counterfactual risk minimization: https://proceedings.mlr.press/v37/swaminathan15.html

Also investigate relevant work on conditional information gain, active feature acquisition, experimental design, Bayesian decision theory, learning-to-rank, deep set functions, slate/contextual bandits, interaction learning, sparse higher-order models, caching, and task-conditioned representation learning.

For every proposed borrowed component, identify the exact useful mechanism, necessary adaptation, training-data requirement, and reason it might fail here. Check code/weight/data licensing separately if reuse becomes an implementation recommendation.

Do not substitute a bibliography for the requested solution.

## 23. Required worked cases

Demonstrate your chosen evaluator and optimizer on at least these cases. Use invented examples clearly labeled as such.

### Case A: Redundant implementations or repeated evidence

Two candidates are independently relevant but expose substantially the same fact. A third supplies a distinct requirement. Show changing marginal values and the resulting selection.

### Case B: Signature versus implementation

A cheap signature shares task identifiers. The implementation contains the behavior that explains the bug. Show when the body should win and when a signature-only contract question should reverse that preference.

### Case C: A complementary pair

A decoder body and its caller/schema are weak alone but valuable together. Show why a standalone ranker or myopic ratio rule can fail.

### Case D: A three-way dependency

A useful decision needs a caller, a type contract, and an implementation. Explain whether your model can represent it and how it discovers the interaction economically.

### Case E: Already known information

The agent has just read the relevant implementation. Show how the same snippet's value changes without pretending the controller can inspect hidden model knowledge.

### Case F: Environment failure

Tests fail during dependency setup rather than exposing the target bug. Show why this does not create a spurious “useful source” label.

### Case G: Misleading similarity

Comments, obsolete documentation, or a similarly named symbol look semantically close but do not resolve the question. Show the handling of uncertainty and misleading evidence.

### Case H: No pack is best

The agent can locate a one-line change cheaply with ordinary search. Extra initial context would add repeated-prefix cost. Show an abstention decision.

For at least two cases, provide actual vector/matrix values and computed scores, marginal updates, costs, and selected actions.

## 24. Efficiency must be computed over the whole trajectory

Adding 2,000 tokens once can add those tokens to many later model inputs. Reducing one search call may or may not compensate.

Derive an accounting model for:

- Initial task/instruction/context input.
- Repeated input prefixes.
- Cached versus uncached input.
- Tool observations and re-reads.
- Output and reasoning tokens as observed by the provider.
- Summaries and helper-agent calls.
- Source indexing/reranking/search compute.
- Cold and warm operation.
- Wall time and concurrency.

Cached input is a subset of total input. Do not add it twice.

Lower total token count is not automatically lower dollars or latency. Model-specific prices were not supplied for the existing campaign. If you discuss dollar cost, express it parametrically or verify the applicable schedule and state the assumptions.

Account for failures, timeouts, censored/missing usage, and early termination. Do not compare only successful trajectories and call the result an overall win.

Explain how evaluator accuracy and compute must trade off for a net benefit. Derive at least one explicit break-even relation with clearly defined variables.

## 25. Experimental design that can distinguish the causes

Propose a staged plan with decision gates.

### Stage 1: Mathematical and synthetic checks

Test representation, marginal identities, constraints, invariance, pair/higher-order behavior, and oracle optimization gaps. These verify the mechanism, not real coding gains.

### Stage 2: Independent evidence tasks

Measure candidate recall, fact coverage, redundant evidence, representation sufficiency, and calibration. Keep source evidence labels separate from terminal coding outcomes.

### Stage 3: Controlled agent interventions

Collect data that identifies useful treatment effects or validates your chosen approximation. Log actual action probabilities if required.

### Stage 4: Frozen actual-agent comparison

Compare ordinary search and credible efficient baselines with the proposed system under matched model, tools, budgets, environments, and grading.

Vary retrieval, evaluator, selector, representation, and history policy separately where causal attribution requires it. Also compare complete end-to-end pipelines when practical usefulness is the question.

Specify task/repository splits, repeated seeds or randomized order, sample-size reasoning, paired analyses, uncertainty intervals, noninferiority criteria, and stopping rules.

Treat tasks/repositories as the generalization units. Repeated trajectories on one issue are not independent new issues.

Do not tune on a test set after observing outcomes. If a sequential acceptance test is borrowed from Fishtest, derive why its assumptions apply to coding outcomes and heavy-tailed costs; do not apply Elo/SPRT formulas unchanged.

Make “stop this line of work” a legitimate outcome with predeclared criteria.

## 26. Constraints on a practical first implementation

The preferred first version should be testable without redesigning an entire commercial coding agent.

State separately:

- What can run with a closed-model API and an external tool wrapper.
- What needs an instrumented open agent harness.
- What needs model hidden states, attention, or gradients.
- What needs local GPU inference.
- What can work on an ordinary development machine.

Choose the smallest integration that can actually test your central hypothesis.

Use existing project modules where sensible, but do not preserve them out of sunk-cost loyalty. Explain a clean replacement boundary if the current score/representation contract prevents the desired model.

Avoid giant copied checkouts as an incidental requirement of the evaluator. Benchmark environments and retained evidence caused large disk use in the previous campaign; that is an experimental infrastructure issue, not a justification for a mathematically weaker evaluator.

Do not recommend another large trial campaign before demonstrating that the new mechanism addresses a diagnosed failure and can be measured cleanly.

## 27. The response I want from you

Organize your answer around a concrete solution, with supporting derivations and evidence.

### Deliverable 1: Identify the actual bottleneck

Explain the core failure in precise terms. Assess whether conditional utility is the right primary target or whether retrieval, representation, harness control, or the agent's response dominates it. Separate established evidence from your interpretation.

### Deliverable 2: Formal specification

Give the notation table, observable/latent state, action space, cost model, utility definition, and constraints. State assumptions explicitly.

### Deliverable 3: Derive the evaluator

Provide equations for individual and bundle value, redundancy, complementarity, uncertainty, and state conditioning. Give dimensions, losses, gradients, and incremental updates. Explain expressiveness and failure cases.

### Deliverable 4: Derive the learning strategy

Specify the data-generating interventions, logged schema, estimands, estimators, optimization procedure, regularization, and train/evaluation boundaries. Identify what cannot be learned from current passive traces.

### Deliverable 5: Derive the optimizer/controller

Supply implementable pseudocode, complexity, feasibility handling, stopping/admission rules, abstention, and the comparison with simple baselines.

### Deliverable 6: Work the examples

Compute the required toy cases, including numeric matrix examples and at least one training update. Show a case your preferred model cannot handle without an extension.

### Deliverable 7: Resolve the Stockfish question

Judge literal reuse, architecture transfer, and general context optimization separately. Supply a defensible mapping/reduction if one exists, or a precise explanation of the missing mechanism.

### Deliverable 8: Show a feasible minimal implementation

Give module/API boundaries, the first model architecture, pseudocode/data structures, and the smallest experiment that could disprove the idea. Provide actual design choices rather than leaving every option open.

### Deliverable 9: Define evidence of success and failure

Specify quantitative acceptance criteria and power/data assumptions. Explain what result would justify a larger implementation and what would end this direction.

### Deliverable 10: Adversarial review

Attack your own proposal. Find leakage, circular definitions, identifiability problems, misspecified independence assumptions, optimization loopholes, reward hacking, and hidden compute costs. Revise the solution where those objections are decisive.

End with:

1. Your single best design.
2. The central mathematical insight.
3. The most important unproven assumption.
4. The minimum empirical information still needed.
5. The first concrete implementation/experiment.
6. The strongest reason it might fail.

## 28. Questions your solution must answer directly

- How does a file's value change after related information is selected?
- How do we distinguish textual similarity from redundant decision-relevant information?
- How do we model a useful combination whose parts look weak alone?
- How do we avoid paying for context the agent already knows?
- What is the correct target for learning: relevance, coverage, remaining cost, success, or a combination?
- What can we infer without randomized interventions?
- How can we estimate interactions without evaluating every subset?
- What assumptions make a tractable approximation valid?
- When can an incremental evaluator update in sublinear time relative to the repository?
- When does deeper search improve actual outcomes rather than amplify evaluator errors?
- When should the optimizer choose no action?
- What is the exact interface to the real agent?
- What evidence would distinguish a genuine contextual-utility model from another heuristic reranker?
- Does the proposed mechanism improve success-cost tradeoffs across unseen repositories and models?

If these answers depend on unavailable information, say so and specify the smallest experiment that supplies it.

## 29. Failure modes to avoid in your answer

Do not:

- Present a static file score as a solution to conditional bundle utility.
- Rename cosine similarity “information gain” without a defined probabilistic model.
- Assume semantic relevance causes lower coding cost.
- Assume all interactions are redundancy or all are positive dependencies.
- Assume submodularity without checking complementarity.
- Claim embeddings or a neural network solve credit assignment automatically.
- Hide the solution in an unspecified perfect world model.
- Treat reads, edits, or successful packs as clean causal labels.
- Ignore candidate recall or representation failures.
- Ignore source order, recency, model policy, or the current subgoal when they matter.
- Claim old initial-pack experiments evaluated a full dynamic policy.
- Count cached input twice.
- Reward cheap failed attempts as efficient successes.
- Exclude failures or missing usage to create favorable averages.
- Conflate benchmark setup/grading time with pure product latency.
- Infer a general win from two easy tasks or generated recall.
- Describe an exact optimum of the proxy as an optimum of coding usefulness.
- Recommend a whole-language rewrite as the answer to an invalid objective.
- Keep Stockfish only for branding while making the encoder do all the real optimization.
- Reject all Stockfish-inspired work just because the first mapping failed.
- Offer an endless menu of methods instead of choosing and deriving a candidate solution.

## 30. Repository and evidence map

If available, the local checkout is:

    /Users/piousvir/Developer/personal/playground/contextfish

The important files are:

### Authoritative latest experiment

- docs/BROAD_EVALUATION_REPORT.md
- docs/evidence/broad-eval-primary-attempts.csv
- bench/broad_eval/proposal-audit/terminal-primary-metrics.md
- bench/broad_eval/proposal-audit/terminal-primary-metrics.json
- bench/broad_eval/completion-audit.md
- bench/broad_eval/completion-audit.json
- bench/broad_eval/proposal-audit/pool-consistency.md
- bench/broad_eval/archive/terminal-175-20261014T142156Z/terminal-audit.json

### Architecture and code

- README.md
- IMPLEMENTATION_CONTRACT.md
- src/contextfish/indexer.py
- src/contextfish/retrieval.py
- src/contextfish/retrieval_global.py
- src/contextfish/evaluation.py
- src/contextfish/evaluator_structure.py
- src/contextfish/evaluator_focus.py
- src/contextfish/packing.py
- src/contextfish/rendering.py
- src/contextfish/_rust/src/lib.rs
- src/contextfish/runner.py
- src/contextfish/benchmark.py

### Chess and earlier evidence

- docs/CHESS_MAPPING_EXPERIMENT.md
- docs/CHESS_SEMANTICS_RESEARCH.md
- docs/EVALUATOR_LOOP_REPORT.md
- docs/REPEATED_EVAL_REPORT.md
- docs/PRETRAINED_EVALUATOR_RESEARCH.md
- docs/TRANSFERABLE_METHODS.md
- docs/CONTEXT_MANAGEMENT_RESEARCH.md
- docs/REUSABLE_COMPONENTS.md

### Experimental evaluators

- experiments/evaluators-v3/spans/README.md
- experiments/evaluators-v3/spans/evaluator_spans.py
- experiments/evaluators-v3/semantic/README.md
- experiments/evaluators-v3/semantic/evaluator.py
- experiments/evaluators-v3/utility/research.md
- experiments/evaluators-v3/utility/utility.py

The old external agent research directory is:

    /Users/piousvir/Developer/personal/agentic_deep_dive_(cc&opencode)

It contains historical reports and local Claude/OpenCode snapshots. Some combined report sections were placeholders; do not treat a completed checklist as substantive evidence. The project research document records those provenance limitations.

Read current code when it conflicts with an older interface description. In particular, an old document can describe evaluator placement differently from the current packing implementation.

Do not inspect hidden solution patches as part of designing a deployable evaluator. Keep grader-only labels and runtime inputs separate. Any oracle analysis must be labeled diagnostic and isolated from the proposed deployed system.

## Final instruction

The central assignment is not “tell me whether context optimization sounds promising.”

**Work out the logic of a task- and state-conditioned evaluator for individual snippets and combinations, including redundancy and complementarity, then derive a learning and optimization mechanism that could improve an actual coding agent.**

If that cannot be solved from the available information alone, give the strongest implementable partial solution, demonstrate the exact missing identifiability or modeling step, and design the minimum decisive experiment. Do not manufacture certainty. I want a design that survives mathematical scrutiny and can be falsified—not a confident story.
