# Response to DESIGN.md: repair the conditional-utility evaluator

This is a paste-ready follow-up request to the author of the mathematical design. The reviewed source is the 1,022-line DESIGN.md dated 2026-10-14, SHA-256 d5c8d764a5e7192e70b4554f2e32f1536dc878a094c6470dfbd9795995729b0c. An exact snapshot and reproducible review checks are in [the evidence directory](evidence/conditional-utility-review/).

## What your design establishes

Your design gives Contextfish a defensible causal target and a candidate model family. It does not yet supply a working evaluator or demonstrate that its representation contains the information needed to learn one.

I reproduced the 6,424 checks in your script, reconciled the supplied primary CSV, and verified the packet manifest. The discrete marginal formulas and the checked gradients pass. My additional checks are constructive mathematical examples, not measured coding-agent outcomes. No new model training or coding-agent continuations were performed for this review.

Please retain these sound foundations:

- Separate terminal success probability and arithmetic mean remaining cost.
- Condition on observable state without equating exposure with knowledge.
- Compare interventions under a fixed continuation policy.
- Randomize feasible actions, preserve failures, and account for preparation and inference costs.
- Permit signed effects, abstention, redundancy, and conjunctions.
- Distinguish literal Stockfish reuse from incremental evaluation and bounded search.

The next revision should repair the actual evaluator. Do not respond only with another list of experiments or with more expressive equations whose inputs remain unspecified.

## 1. Your actual feature map can erase the distinction the evaluator must learn

Lines 241–290 specify 142 coefficients per head. Cell weights depend on facet, exposure, recency, and four coarse task classes. Candidate weights depend on twelve features; pair and triple weights depend on motif categories. Cell subject identities, actual source semantics, and the detailed task are not directly represented in the readout.

Rich source provenance in a cell record does not help a predictor unless information derived from it reaches the predictor.

Consider two complete candidate functions in one debugging task. Both have identical length, exposure status, anchor flags, completeness, and structural motif counts. Each supplies a signature, a control-flow fact, and a data-flow fact. Their cells have distinct identities but identical facet features. Neither selected singleton activates a residual candidate pair. Both use one path.

One function implements the behavior implicated by the task; the other implements superficially similar behavior elsewhere. The model can give these actions identical feature vectors even though their actual continuation outcomes differ.

For the specified linear predictors, if

    Φ(s, A) = Φ(s, B),

then both heads predict the same outcome for A and B for every parameter vector. If the true utilities differ by Δ, at least one absolute prediction error is at least |Δ|/2. More randomized labels cannot remove this representation error.

The attached review script constructs an equality of all 142 features on a permitted isomorphic evidence configuration. It does not execute a source extractor you have not implemented. Its utilities of 30 and −10 are invented potential outcomes illustrating the capacity limitation, not benchmark measurements.

Please answer:

1. Which exact input distinguishes these actions under your proposed implementation?
2. If none does, replace the feature map now.
3. Specify how task text and source semantics affect cell, candidate, and combination values. Name every extractor or encoder, its dimensions, inputs, provenance, training or freezing procedure, and runtime.
4. Give a source-level example that produces different vectors for the relevant distinction, and an adversarial example it still cannot distinguish.

An illustrative repair is a task–source interaction:

    w_rℓ(s) = a_ℓᵀ W_r q(s)
              + t(s)ᵀ M_r,facet(ℓ) e(source_ℓ)
              + β_rᵀ κ(s, ℓ).

This is a direction to evaluate, not a solved architecture. Undefined “semantic embeddings” merely move the missing evaluator into an unnamed component. Choose a concrete mechanism and establish what information it preserves. Previous negative embedding probes do not disprove every content-conditioned model, but they do make an unexplained encoder substitution insufficient.

Precompute state-conditioned coefficients once per checkpoint, then preserve your incremental factor updates during search. Explain the added preparation cost and which parameters receive gradients.

Also instantiate your worked examples using the actual tied parameterization. Several examples freely assign individual cell values, while the implemented formula ties values through facet features. Show one set of actual feature arrays and parameters that realizes the intended examples, or explicitly revise the examples and architecture. Algebra for unconstrained oracle coefficients does not establish capacity of the tied model.

## 2. Exact-source coverage is weaker than the semantic redundancy we need

Your OR coverage and exact discrete updates are correct. Your warning against multiplying soft coverage probabilities is also correct.

The unresolved issue is what the cells mean.

You merge exact source identity and verified normalized fragments. Separately, overlapping source variants conflict. For a cell ℓ, suppose every two candidates that provide it are mutually incompatible. On the feasible domain:

    z_ℓ(x) − v_ℓ = (1 − v_ℓ) Σ_i A_ℓi x_i.

The sum can only be zero or one. That coverage contribution is exactly linear. Saturation then contributes no diminishing returns between candidates that can actually be selected together.

The review script verifies a small instance exhaustively. This does not show that every cell in your implementation is linear. It shows why the implementation must measure whether co-feasible shared providers actually exist.

Our important case is different files expressing overlapping knowledge: a caller and documentation repeating an argument contract; two tests demonstrating the same edge condition; an implementation and a wrapper partially repeating the same behavior.

Please specify:

- How distinct source ranges become providers of the same behavioral fact.
- What evidence permits that merge, and what prevents false merges.
- How partial overlap works. Facts {a,b}, {b,c}, and {c,d} cannot safely be modeled by merging entire snippets into equivalence classes.
- How uncertain equivalence enters the model without assuming independent noisy-OR events.
- Which redundancy is handled by coverage, which by signed residual terms, and which remains outside the model.

Report the fraction of nominated cells with at least two co-feasible providers. Otherwise the central redundancy mechanism may be mostly inactive.

## 3. Some state variables cannot change the action ranking

Your state vector includes resource budgets and context occupancy, but its αᵀu(s) contribution is an action-independent intercept.

Holding the other action features fixed:

    T_C(s, x) = α_Cᵀu(s) + g_C(x)
    μ_s(A) / μ_s(B) = exp(g_C(A) − g_C(B)).

Those state variables cannot reverse the predicted downstream cost ranking of A versus B. Feasibility can remove an action and preparation differences can affect the final objective, but the downstream head itself has this restriction.

An exhaustive explanation may be preferable early in a task; a concise implementation fragment may be preferable near a deadline even when both fit. Likewise, the same contract may matter differently before and after a hypothesis is established.

Choose which such reversals the model must express. Add explicit state–action interactions where needed and show them numerically. Do not describe all recorded state variables as effective conditional utility inputs if they only shift the baseline.

## 4. The zero-margin admission rule is poorly matched to quality-neutral savings

Lines 557–560 require a success-difference lower confidence bound of at least zero, plus a positive savings lower bound and validated support.

This is a defensible strict-improvement gate, but many desirable context interventions should save cost while leaving success unchanged.

Consider the exact illustrative experiment:

    d_hat ~ Normal(d, SE²)
    admit if d_hat − z_(1−α) SE ≥ 0.

When d = 0, admission probability is α for every positive finite SE. At α = .025, it is 2.5% even as the sample size grows. More observations alone do not make admission of these boundary actions tend to one. This is not a universal impossibility theorem for every confidence procedure; it is a direct failure mode of the proposed interpretation.

Your text acknowledges excessive abstention, but the remedy cannot simply be “collect more data.”

Choose the actual product target:

- Strict evidence of success improvement, accepting that quality-neutral savings are mostly rejected.
- A predeclared noninferiority margin, with appropriate uncertainty control.
- An aggregate policy constraint or conservative deployment budget with an explicit mathematical contract.

Do not silently turn a two-percentage-point population margin into permission for each subgroup to lose two points. Account for selection over menus, repeated deployment decisions, clustering, and the cost of rejected interventions.

Baseline-relative conservative bandit constraints are an established research direction, but their assumptions and feedback differ from this application. Explain the transfer before borrowing a guarantee. See [Conservative Contextual Linear Bandits](https://proceedings.neurips.cc/paper/2017/hash/bdc4626aa1d1df8e14d80d345b2a442d-Abstract.html).

## 5. Extend the guarantee through the actual controller

Your bound 2ε + g is valid for optimization over a fixed feasible domain with uniform utility error ε and optimization gap g.

The deployed controller also truncates candidates, proposes at most 32 menus, restricts support, and applies an uncertainty gate. These restrictions can exclude the best true action even when predictions on admitted actions are perfect.

For nested domains, define:

    V_full = max F over the full target action domain
    V_menu = max F over the proposed menu
    V_admitted = max F over the admitted menu.

Including the empty action consistently, the decomposition is:

    V_full − F(x_hat)
      = (V_full − V_menu)
        + (V_menu − V_admitted)
        + (V_admitted − F(x_hat)).

Your prediction/search bound addresses the last term under its assumptions. The other terms are proposal loss and admission loss. If the domains encode estimated rather than true safety, also separate utility regret from constraint violation.

Please state which terms can be bounded, measured on development data, or only assumed. Do not present search convergence as convergence to the best real context policy.

## 6. Turn “validated support” and the learning plan into executable definitions

Your causal nonidentifiability argument is sound. I am not asking you to infer counterfactual effects from ordinary successful traces.

However, the proposed controller calls “within_validated_support” as though it were already implemented. Define that predicate.

Does support mean an exact logged menu at an exact checkpoint? A feature neighborhood? A repository/task population? A model-based extrapolation region? Each answer permits different claims.

Known randomization probabilities identify effects only on the relevant supported actions and populations. A fitted regression can generalize beyond those observations, but the guarantee then depends on additional modeling assumptions. [Doubly Robust Policy Evaluation and Learning](https://icml.cc/2011/papers/554_icmlpaper.pdf) provides useful estimation machinery; it does not create action support absent from the data.

For the first trainable model, give the actual contrast design:

    Ξ(s, x) = Φ(s, x) − Φ(s, empty).

Show rank, tied features, inactive factors, and the parameter combinations the experiment can identify. Acknowledge that nonlinear success links still require treatment of the baseline; subtracting features is not a universal elimination of nuisance effects.

You already correctly say 64 continuations cannot fit 284 parameters or establish tight correctness parity. Now choose a smaller first estimand and parameterization that the pilot can inform. Specify what is frozen, what is fitted, and how the result changes an actual selection decision.

Keep enriched mechanism experiments separate from estimates of prevalence or population policy benefit.

## 7. Make the interaction test compare the right models

You explicitly acknowledge nonlinear-link interactions. The experimental gate should operationalize that warning.

For example, the cost means

    μ_00 = 100, μ_10 = 90, μ_01 = 90, μ_11 = 81

have an outcome-scale second difference of 1, despite a perfectly additive log-mean model.

Similarly, a logistic model with baseline probability .1 and additive unit effects on its logit produces an outcome-scale second difference of approximately .0869144 without an explicit pair coefficient.

These are real outcome-scale interactions. They do not establish that an explicit pair or triple factor improves prediction beyond the nonlinear additive baseline.

Specify the nested models, null hypothesis, loss, uncertainty calculation, and held-out decision metric. Compare explicit factors against the relevant additive-head and coverage baselines. Demonstrate that any claimed benefit survives the source-conditioned feature repair rather than compensating for an impoverished baseline.

## 8. Include the agent's ability to recover missing evidence

A useful fact need not be a useful intervention: the ordinary agent may discover it almost immediately. A modest fact may be valuable if it avoids expensive exploration.

Your terminal continuation target captures this in principle, but the features must predict it. Explain whether the model needs acquisition-related inputs such as retrieval position, graph distance from the current location, evidence already present in the ordinary tool result, or the active unresolved subgoal.

Choose between direct terminal-effect prediction and a structured decomposition with auxiliary acquisition predictions. For the latter, do not mistake observational “eventually read this file” labels for causal utility labels.

Also quantify opportunity prevalence. The first anchor-containing tool result may already supply the key implementation. A positive result on selected difficult checkpoints does not establish that routine interception is worthwhile.

The accounting identity should include every eligible attempt:

    expected net benefit
      = expected downstream savings
        − gate cost
        − expected preparation and intervention cost.

You already include these costs conceptually. Supply a numerical sensitivity analysis over opportunity prevalence, savings conditional on opportunity, and gate/preparation overhead. Label all assumed values. Repeated abstention can still cost money.

## 9. Claude Code comparison and the user's runtime constraint

I inspected the user's local Claude Code source snapshot. It contains a memory relevance selector in src/memdir/findRelevantMemories.ts:

- It scans memory headers and excludes previously surfaced files.
- It provides the user query, filenames/descriptions, and recently used tool names to Sonnet.
- It asks for up to five useful memories, permitting an empty selection.
- It validates returned names and returns the chosen paths.

The selection judgment is a model call. It is not a locally trained utility network, does not evaluate arbitrary source snippets in that implementation, and does not predict terminal success/cost or optimize an explicit combination objective.

The user explicitly rejected a separate LLM call as the solution to context selection. The desired deployment mechanism is a cheap local evaluator. Offline model-assisted research or labeling, if proposed, must be distinguished from runtime selection and have its costs reported.

Treat this selector as a comparison point, not the recommended architecture. An optional model-selection research baseline must charge its input/output and latency. Joint selection by an LLM is not automatically calibrated marginal utility. Asking it for numeric savings does not make those numbers validated.

Its other inspected mechanisms include model-driven Explore searches, model-generated compaction summaries, recency-based file restoration, and clearing old tool results. Those patterns are useful engineering precedents. They do not supply the missing trained Contextfish evaluator.

Anthropic's [architecture documentation](https://code.claude.com/docs/en/how-claude-code-works) independently describes the distinction between the model's decisions and the harness that supplies tools and manages context. Claims about the inspected selector here concern this local source snapshot, not every current Claude Code build.

## 10. Investigate OpenCode's FFF ranker as a concrete reusable component

The user's local OpenCode copy contains a non-LLM ranking component worth investigating: FFF. Do not dismiss it merely because search relevance and conditional utility differ; determine exactly which implementation pieces and signals can transfer.

Verified in the local snapshot at /Users/piousvir/Developer/personal/agentic_deep_dive_(cc&opencode)/opencode:

- packages/core/package.json declares @ff-labs/fff-bun version 0.9.4.
- packages/core/src/filesystem/search.ts imports FFF, creates it with the project base path and aiMode: true, and uses fileSearch, directorySearch, and mixedSearch.
- Its find path consumes numeric total scores, sorts descending, and breaks ties by shorter path. That adapter returns paths/types rather than exposing the score as a context-utility estimate.
- The fallback uses fuzzysort for path queries and ripgrep for glob/content search.
- packages/core/src/filesystem/fff.bun.ts exposes the native library wrapper. The inspected Node adapter reports FFF unavailable; do not assume every runtime uses the same native backend.
- The inspected compaction code uses token/recency rules and model-generated summaries. No dedicated evaluator of snippet combinations was found in the searched core paths.

Upstream [FFF](https://github.com/dmtrKovalenko/fff) provides a Rust search core, persistent indexing, and numeric ranking. Its current [scoring implementation](https://github.com/dmtrKovalenko/fff/blob/main/crates/fff-core/src/score.rs) includes fuzzy matching, access/modification frecency, Git-related boosts, and optional location-related scoring. Frecency combines frequency and recency. Upstream main may differ from OpenCode's pinned version: inspect the exact version before asserting which signals aiMode enables or disables. The flag's name is not evidence of a neural evaluator.

Please resolve these questions as part of the revised evaluator:

1. Can we reuse FFF's index, source metadata, query matcher, and scoring components as the evaluator's cheap input layer? Identify what is already available versus what we would have to build.
2. Which scores measure query resemblance, navigation history, or current work—and which, if any, predict additional task-solving value? Do not treat a retrieval score as calibrated success probability or expected savings.
3. Can these signals be combined with task anchors, symbol/caller relations, snippet completeness, already-visible evidence, and token cost in one explicit local evaluator? Specify the feature computation and parameter learning, not just a weighted-sum placeholder.
4. How would the score update after choosing a snippet? Give an actual rule that discounts repeated evidence and rewards supported complementary snippets. Determine whether this belongs on top of FFF or requires changing its internals.
5. Does the reusable component address our feature-collision counterexample, or only find candidates faster? Show that distinction using actual extracted features.
6. What are cold-index, warm-query, incremental-update, memory, and end-to-end preparation costs? Report unmeasured values as unknown and avoid adopting upstream performance claims as our benchmark results.

Choose one concrete architecture. A candidate to analyze is:

    persistent local retrieval/index
      → task- and state-conditioned snippet features
      → signed conditional-utility evaluator
      → incremental bundle search under a token budget.

Retain the Stockfish-inspired split between a cheap evaluator and bounded search where useful. Explain whether the best first step is FFF-backed candidate generation, reuse of particular ranking features, or a different implementation. A faster retriever does not by itself solve the evaluator, but it may make a richer evaluator affordable.

Compare the proposed design against ordinary agent search, FFF retrieval with a simple budget rule, and Contextfish's current scorer. The primary evidence must be total cost and correctness on real agent continuations. Do not replace that comparison with retrieval speed alone, and do not default back to another LLM choosing the context.

## Required response and artifacts

Please deliver a single revised design with the following concrete outputs:

1. A novelty ledger separating existing Contextfish mechanisms, established techniques applied here, and genuinely new hypotheses. Do not label the entire assembly a research breakthrough.
2. A corrected source- and task-conditioned evaluator specification, including the complete feature extraction contract and actual parameter sharing.
3. Two parsed source examples demonstrating semantic relevance and partial redundancy, plus one unsupported case.
4. A complete numerical forward pass for individual snippets and a bundle using the actual tied parameters; show updated marginal values after selection.
5. A revised admission rule aligned with the chosen quality constraint, including boundary behavior and assumptions.
6. A full-controller error decomposition and operational support predicate.
7. The smallest identifiable training experiment and the exact comparison against ordinary search, FFF with a simple budget rule, the current Contextfish scorer, and a simple coverage baseline.
8. Executable checks for the corrected representation and formulas. Distinguish arithmetic validity, representational capacity, causal identification, prediction accuracy, and deployment benefit.
9. A component-level FFF reuse assessment and one implementable runtime architecture with no separate LLM selection call, including the marginal update rule and full preparation-cost accounting.

For every remaining assumption, state what would falsify it and whether that evidence is available now. If a compact evaluator cannot reliably preserve the necessary semantic distinctions at a viable preparation cost, say so. A precise impossibility or break-even result is more useful than an unimplemented general-purpose evaluator.

The target is not merely a formula that could express useful behavior with oracle inputs. The target is an implementable mechanism that obtains those inputs cheaply enough, learns supported conditional effects, selects useful combinations, and improves total coding-agent cost without unacceptable loss of correctness.

## Reproducibility

- [Reviewed design snapshot](evidence/conditional-utility-review/DESIGN.md)
- [Input hashes and original paths](evidence/conditional-utility-review/source-manifest.json)
- [Original arithmetic checks](evidence/conditional-utility-review/check_math.py)
- [Reproduced original check results](evidence/conditional-utility-review/math-check-results.json)
- [Independent constructed review checks](evidence/conditional-utility-review/review_checks.py)
- [Independent check results](evidence/conditional-utility-review/review-check-results.json)

These checks establish the stated algebraic examples. They do not establish empirical agent gains, train a model, or exercise a complete source-to-feature extractor.
