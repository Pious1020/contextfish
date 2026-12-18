# Contextfish: independently validate the idea before we train

## Assignment and working rules

You are an independent research adviser with expertise in machine learning, information retrieval, causal inference, optimization, and coding-agent systems. You are receiving a fresh context because previous discussions may have become anchored on a particular architecture.

Your assignment is to determine whether Contextfish has a credible route to improving the efficiency of real coding agents, identify the strongest version of the idea, and choose the smallest next experiment that would materially change our decision to pursue it.

**Do not assume that the current proposal deserves to be built. Equally, do not dismiss it merely because perfect prediction of arbitrary program semantics is impossible. The target is a useful statistical improvement on a specified workload.**

This is a thinking-only assignment. Do not write or execute code, edit files, launch agents, install packages, or run experiments. Mathematical definitions, derivations, conceptual pseudocode, experimental tables, and numerical illustrations are welcome. Give clear justifications and inspectable calculations, not a transcript of private deliberation. Do not claim to have inspected our filesystem or measured anything.

Everything needed to understand the project is below. Local paths identify existing artifacts; you do not have access to them. Treat reported findings as project evidence with the stated limitations. Where external knowledge matters, distinguish established concepts from uncertain recollections. Do not invent citations, benchmarks, current product features, or model capabilities. This prompt does not require a web search.

We want a candid, technically specific decision. “Collect data, train a ranker, then evaluate” is not enough. An impressive architecture without identifiable supervision and an economic mechanism is not enough. A universal impossibility argument that ignores useful restricted cases is also not enough.

## 1. The practical question

An AI coding agent spends resources finding, reading, understanding, editing, and testing code. A hosted language model often performs several search/read cycles before it has the evidence needed to act.

Could a small local system choose source evidence so well, and so cheaply, that the complete agent solves tasks with less total resource use at an acceptable level of correctness?

The difficult part is conditional value:

- A snippet can be relevant but unnecessary because the agent already has the information.
- Two files can be individually useful but mostly redundant together.
- Two weak-looking snippets can jointly reveal a bug.
- A test can explain a contract while the implementation explains the defect.
- A correct snippet can still be a bad insertion if the agent would recover it cheaply anyway.
- Extra evidence can distract the agent, anchor it on a wrong hypothesis, or increase subsequent prompt costs.
- The best action can be to do nothing.

We are interested in source snippets and meaningful ranges, not exclusively whole files. File-level ranking is a possible component, not the full objective.

The user wants an evaluator that accounts for both individual source value and combinations. But if a simpler retrieval or tool-output improvement captures most of the benefit, say so and explain whether that would satisfy the underlying goal.

## 2. Original Stockfish intuition

The project began with this analogy:

1. A chess engine evaluates a position rather than treating every piece independently.
2. It explores candidate moves and combinations using a cheap evaluation function.
3. It updates parts of the evaluation incrementally instead of recomputing everything.
4. Source snippets could be treated as interacting evidence in an agent's current context.

We considered literal chess mappings, unchanged Stockfish search, and taking Stockfish's neural network. Those are not requirements. Chess-trained weights do not arrive with code-understanding capability.

The remaining architectural intuition is:

> Do expensive feature extraction outside the selection loop; maintain a compact state; evaluate changes cheaply; use bounded search over useful context decisions.

Coding differs from chess: the state is partially observed, the hosted agent's response is stochastic, counterfactual continuations are expensive, and there is no cheap exact transition or terminal utility function.

Tell us which parts of the analogy provide a real computational advantage, which are ordinary retrieval/ranking techniques under another name, and which distract from the actual bottleneck. You are free to recommend a different formulation.

## 3. Product constraints and present status

- Contextfish already has a standalone CLI, source indexing, snippet candidates, token-budget packing, heuristic evaluators, and bounded-search experiments.
- The deployed evaluator should run locally and cheaply. The user rejects an extra hosted large-model call for every context decision.
- Offline hosted agents and offline teacher supervision are possible if their costs are justified.
- The selected agent environment is the user's installed OpenCode, with the requested model identifier `opencode/muse-spark-1.3-contributor-free` (Muse Spark 1.3). Treat this as our configured teacher/continuation policy, not as a claim about its internals or general capabilities.
- Local hardware previously inspected: Apple M3 Pro, 18 GiB unified memory, 11 CPU cores, 14 GPU cores.
- Large duplicated repositories, environments, and dependencies previously caused disk pressure. A useful proposal must avoid a proliferation of complete checkouts.
- No learned evaluator has yet demonstrated a convincing end-to-end advantage in this project.
- No useful real causal-utility training dataset has yet been established.
- A synthetic OpenCode/Muse plumbing smoke produced a patch that passed independent fixture tests. That establishes only that the agent can be invoked and graded.
- That smoke is not clean training evidence: inspection found orchestration script text appended in an exported user message, and run-stream versus session-export accounting/order still needs reconciliation. The exact cause has not been established. Prompt identity, session identity, workspace scope, event order, and usage must be audited before collecting a dataset.
- The next proposed milestone was five correctly logged real coding tasks and a dataset audit, before any substantial collection or training. This fresh review happens before treating that plan as validated.

Do not assume a five-task smoke can validate an economic hypothesis, learn a broad representation, or establish correctness parity.

## 4. What OpenCode can and cannot provide

OpenCode is a harness around a hosted coding model. Instrumentation can observe explicit actions and interface data:

- Task text and source snapshot.
- Search queries and results returned through tools.
- Presented result order and paths/ranges, when logged.
- Explicit file reads and returned source text.
- Edits, tool outputs, tests, and assistant messages.
- Model usage as reported by the provider/harness.
- Potentially the exact ordered messages, system content, tools, and delivery payload at a provider-call boundary, with additional instrumentation.

It does not automatically expose:

- The hosted model's hidden ranking of all files.
- Attention weights, beliefs, internal usefulness scores, or neural-network weights.
- Which facts the agent has actually understood or remembered.
- Counterfactual outcomes for sources it did not receive.
- Exact provider-visible requests merely because a session export exists.
- A replayable hidden model state.

A source read is an observed action. It is not automatically proof that earlier delivery would help. An edited file is not necessarily the best context file. An unexposed source is not an observed negative. A failed run can contain essential evidence.

Concurrent tool calls may make next-read order ambiguous. A search result can itself expose evidence before any explicit file read. Shell commands can read code without a dedicated read tool. A file that was read before compaction is not necessarily still visible afterward. These distinctions matter to the dataset.

The inspected OpenCode source snapshot uses FFF (`@ff-labs/fff-bun` 0.9.4) for local file search, with a repository base path and AI mode. The adapter obtains numeric scores, sorts results, and returns paths/types. Fallback paths use fuzzy matching and ripgrep. Raw scores are not necessarily preserved in the exported tool outputs. Do not assume the installed binary and inspected source snapshot are identical without verification.

FFF is candidate retrieval and a source of cheap features, not an outcome evaluator. Its AI-mode flag is not evidence of a neural utility model. Which upstream signals are active depends on the actual version and configuration.

The inspected Claude Code copy did not yield a transferable local context-value neural net: search is substantially model-driven, compaction can use a model, and one memory selector asks a hosted model to choose items. We are not proposing to copy unavailable hidden evaluators.

## 5. Existing evidence: do not erase the negative results

### Broad real-agent development evaluation

The project ran 145 primary coding attempts: five policies on the same 29 eligible issues across Django, SymPy, and Sphinx.

| Policy | Solved / 29 | Total model tokens versus ordinary, 28 matched usage-observed tasks |
|---|---:|---:|
| Ordinary search | 18 | Baseline |
| Structure | 16 | +5.2% |
| Focus plus global BM25 | 18 | +6.4% |
| New spans evaluator | 16 | +13.6% |
| Pretrained neural reranker variant | 16 | −2.8% |

These were Codex CLI runs with the same `gpt-6-luna`/max settings and a 240-second agent limit. Treatments supplied an initial context pack capped at 2,000 tokens. The agent retained normal search tools afterward. This tested initial seeding, not a complete dynamic context controller and not the proposed OpenCode-trained student.

The pretrained neural variant combined a StaQC MiniLM reranker with other signals. It was not trained on measured marginal agent utility.

Important limitations:

- One attempt per task/policy; these are development results, not independent final confirmation.
- All three repositories are Python projects.
- Native historical regression-test adaptations were used, not the official SWE-bench execution harness.
- Usage was unavailable for two timeout runs across the table; the token comparison uses the same 28 complete tasks for every policy. Missing usage was not zero-filled. Solve counts include all 29.
- There was a cross-phase prompt mismatch on one issue and candidate order/serialization differences elsewhere. These weaken strict scorer-isolation claims.
- Thirty additional attempted replications encountered an account usage limit and are not clean replication evidence. An earlier 64-attempt campaign was separate.
- The neural variant solved two fewer issues; its small observed token reduction is not evidence of a favorable correctness–cost tradeoff.
- Preparation was expensive: median measured pack construction was approximately 26–54 seconds depending on policy, excluding some startup costs. End-to-end benchmark elapsed included setup and grading and was affected by concurrency; it is not clean deployment latency.

What we learned: better-looking initial context did not reliably remove downstream work. Candidate generation, representation, scoring, delivery, and agent adaptation were not fully isolated. More sophisticated selection did not demonstrate an overall benefit.

### Narrow pretrained embedding diagnostic

A Jina code embedding probe achieved 17.4% positive-over-explicit-decoy pair accuracy versus 82.6% for BM25F on a tiny generated candidate-pool screen. Cached-document query/ranking was roughly 29 ms versus roughly 0.82 ms for BM25F in that screen.

These are narrow diagnostics, not a general impossibility result for learned retrieval. Useful implementations were sometimes absent from the candidate pool, which no reranker could fix.

### Earlier mathematical designs

One design formalized conditional intervention utility, separate success/cost predictions, saturating evidence coverage, sparse dependencies, signed interference, abstention, and randomized checkpoints. Thousands of arithmetic checks validated parts of the formulas. It did not train a real evaluator or establish that its source features retained the relevant distinctions.

A revision used a narrow AST interpreter and tied feature heads. It distinguished one toy semantic example but admitted 0 of 271 audited Contextfish functions; common constructs and ordinary task prose were outside its supported domain. Feature collisions remained. Its utility weights were invented, with synthetic coefficient-recovery demonstrations. No real coding-agent utility training or continuation study occurred.

The lesson is to avoid confusing mathematical expressiveness, unit checks, source coverage, learnability, and actual policy benefit. Each is a separate claim.

## 6. Most recent proposal: assess it, do not inherit it

A previous adviser recommended this sequence:

1. Instrument ordinary OpenCode runs.
2. Learn a local behavioral student predicting which exposed source the agent consumes next, with later reads/edits/tests as auxiliary labels.
3. Establish an improvement over strong cheap retrieval baselines.
4. Collect a smaller randomized outcome dataset at checkpoints.
5. Fit success/cost heads with signed interactions.
6. Search small bundles and compare the resulting complete policy on untouched tasks.

Its proposed architecture was:

- Original source bodies plus lexical, parser-derived, retrieval, and exposure features.
- A compact source encoder with cached embeddings and a task/state encoder.
- Roughly 65,536 hashed token/character-feature buckets, 64-dimensional token embeddings, lightweight convolution/gated pooling, and 96-dimensional source/task vectors.
- Roughly 4–6 million parameters, largely in the embedding table.
- Task-conditioned candidate features built from source, task, elementwise interactions, lexical overlap, structure, length, and exposure.
- Separate success and expected-cost heads.
- Sixteen-dimensional signed low-rank pair factors per head.
- Exact hashes/range overlap for known duplicates, plus learned context/exposure summaries.
- Pair seeding followed by bounded additions/removals/swaps over perhaps 20–40 shortlisted snippets.
- An empty-bundle option.

These dimensions and runtime targets were proposed, not benchmarked or established as optimal. Warm scoring under 50 ms and modest state updates under 250 ms were desired targets, not measurements.

The previous collection proposal ranged from approximately 80–120 passive runs initially to 200–400 tasks for representation learning, followed by 25–40 four-arm checkpoints and later independent policy evaluation. A subsequent planning conversation suggested five logging-validation tasks first, then perhaps 100 tasks, then 16 checkpoints × four arms × two continuations = 128 continuations. None of these counts has a validated sample-complexity justification.

You may reject the architecture, reverse the order of imitation and intervention data, choose a smaller model, recommend no model initially, or change the intervention boundary. Explain why.

## 7. Define the target precisely

One candidate formulation is a single context decision before a specified provider call.

Let:

- `s` denote the observable checkpoint, source version, ordered prompt/context, exposure history, relevant harness state, remaining budgets, and model/harness policy identifiers.
- `C(s)` denote candidates produced using only checkpoint-time information.
- `B` denote a feasible bundle, including the empty bundle.
- `π` denote the ordinary continuation policy after intervention, with search/edit/test abilities intact.
- `pπ(s,B)` denote expected independently graded success.
- `cπ(s,B)` denote expected remaining downstream resource cost over successes and failures.
- `h(s,B)` denote additional local selection/delivery overhead not already counted in downstream cost.

A candidate objective is:

`ΔUλ(s,B) = λ[pπ(s,B) − pπ(s,∅)] − [cπ(s,B) − cπ(s,∅)] − [h(s,B) − h(s,∅)]`.

Here λ expresses an explicit value for correctness in cost units. It is not a learned magic constant. We should preserve success and resource results separately and not choose an acceptable correctness loss silently.

If you prefer a constrained objective, define its correctness margin and population. A strict zero-margin confidence-bound gate can reject nearly all quality-neutral savings: with a normal estimate centered at zero, requiring a positive one-sided lower bound admits with probability near the test size. Merely increasing sample size does not make that boundary rule appropriate for all desirable effects.

We are asking for a research decision, not a blanket deployment guarantee. Distinguish mechanism evidence, practical promise, and strong noninferiority evidence.

Also identify what is missing from `s`. Exact logs do not imply a cheap model can use every logged detail. Exposed evidence is not necessarily understood evidence. Unobserved state can introduce irreducible prediction error without invalidating randomized policy comparisons.

## 8. First challenge: are we intervening at the wrong place?

This is an open question, not a requirement to preserve initial seeding.

Compare at least these boundaries:

1. Preload a source bundle before the agent's first substantive model call.
2. After a search tool request, improve the actual returned evidence or attach selected source bodies instead of only paths.
3. After a read request, choose a better range/representation or include adjacent dependencies under a fixed budget.
4. Provide a local search-intent or query aid that changes retrieval without adding a separate hosted call.
5. Reduce redundant evidence at an admissible context boundary while preserving provenance and necessary information.
6. Add a bundle at a later checkpoint after a failure/traceback has clarified the task.

For each serious contender, identify which real work can disappear. The hosted model already chooses files inside calls that may also perform necessary reasoning. Correctly predicting a file does not automatically remove a billable model call. Faster filesystem search may be too small a benefit to matter.

A tool-output substitution changes the baseline action and may require a different no-treatment comparison than empty insertion. Define treatments consistently; do not compare unlike changes and attribute all benefit to the evaluator.

Choose the single most promising first boundary. Explain why it offers a better learning signal or economic opportunity than the alternatives. If initial seeding remains best, defend that decision against its negative history.

## 9. Second challenge: should we test headroom before training?

Consider whether an expensive offline teacher, expert-selected evidence, or deliberately strong candidate selector should first establish that a particular context intervention can help at all.

We reject an extra large-model call at deployment, not necessarily offline research supervision. Could a strong offline selector reveal an opportunity for later distillation? Would a positive result establish only headroom, or also that a cheap student can recover it?

Be precise about “oracle” evidence:

- An expert restricted to checkpoint-visible information is a possible expensive policy, not an oracle.
- A selector using the eventual correct patch has privileged future information and is not deployable.
- A retrospective best-outcome bundle picked from many continuations has selection bias and stochastic noise.
- A deliberately generous evidence treatment can be useful as a mechanism probe but is not automatically a causal upper bound on every achievable policy.
- Failure of one teacher or one handpicked bundle does not prove no helpful intervention exists.

Design a small headroom test if worthwhile, or explain why it would be less informative than collecting ordinary traces first. Specify what positive, negative, and ambiguous results would mean. Do not spend months training a student before establishing the premise if a cheaper test can challenge it.

## 10. Third challenge: what can passive imitation actually learn?

Evaluate the user's original training idea seriously: instrument OpenCode, observe relevant file consumption, and train a local student.

Separate these targets:

1. Imitating FFF rank.
2. Predicting the agent's next explicit source choice among exposed alternatives.
3. Predicting future read/edit/test associations.
4. Predicting total outcome under an observed policy.
5. Predicting the effect of changing delivered context.

For a source-choice loss such as conditional cross-entropy, define the action set, the “other/no read” action, exposure eligibility, concurrent reads, and censoring. Nonselected alternatives are relative behavioral choices, not intrinsically useless files.

Address these problems:

- Search terms and exposed candidates are already selected by the teacher.
- The student may need to choose before the teacher has formed those search terms.
- A next-read model evaluated after a search can have high accuracy while being unsuitable for initial preloading.
- Tool choice may reveal task understanding that the student lacks at an earlier decision.
- Teacher errors and inefficient habits can be learned faithfully.
- Position bias and unexposed candidates cannot be corrected with invented propensities.
- Difficult tasks produce more reads and more failures; raw associations can reverse causal interpretation.
- Deployment changes the agent's future reads, so the original labels cease to describe the same policy distribution.
- A file already visible can still be reread intentionally because of forgotten details or a changed question.

Choose the passive prediction target with the best connection to your selected intervention. State exactly what label quality and diversity are needed. If passive imitation is mainly representation pretraining, justify that investment against cheap lexical features or a smaller frozen representation plus learned head.

## 11. Fourth challenge: combinations and the evaluator mathematics

One proposed raw prediction head is:

`F(s,B) = b(s) + Σ_i∈B a(s,i) + Σ_{i<j in B}[u(s,i)ᵀu(s,j) − v(s,i)ᵀv(s,j)] + G(s,B,visible,history)`.

With `U_B = Σ_i∈B u_i` and `V_B = Σ_i∈B v_i`, its pair contribution to an addition is:

`ΔF(i|s,B) = a_i + u_iᵀU_B − v_iᵀV_B + ΔG`.

Separate heads can produce `p̂ = sigmoid(F_p)` and `ĉ = softplus(F_c)`; selection uses differences in the final outcome predictions, not raw logit differences alone.

Challenge this representation rather than accepting “it models interactions” as sufficient:

- Unconstrained vector dot products are signed. A term called the positive factor need not always be positive, nor the negative factor always negative. Clarify the actual algebra and interpretation.
- State the expressive limits of a low-rank signed Gram construction on feasible off-diagonal pair values. Account for diagonal freedom; do not casually identify the relevant pair matrix with a fully specified low-rank matrix including its diagonal.
- A nonlinear link can create nonadditivity in probabilities or costs even when the raw head is additive. A nonzero A+B contrast on an outcome scale does not by itself prove learned pair factors are needed.
- A source that provides both required facts must not be treated as two independent random evidence events. Shared providers invalidate naive products of marginal soft coverage probabilities.
- Pairwise models can miss pure three-way dependencies.
- A compact sum can erase which fact belongs to which symbol, case, or role.
- Exact range overlap is not semantic redundancy across different files.
- A source encoder conditioned only through a weak task vector may confuse superficially similar but behaviorally different implementations.
- A state variable used only in an intercept may not change action ranking as claimed.
- Optimizing predicted bundle utility can exploit model errors, especially for unsupported combinations.

If this is still your preferred architecture, specify the smallest trainable version and the training information each parameter group needs. Otherwise replace it with a concrete alternative. An unspecified semantic embedding or unspecified uncertainty gate does not solve the problem.

Work through at least four cases using your actual proposed parameterization, with clearly invented numbers:

1. Two useful snippets with mostly redundant content.
2. Two weak singletons with strong joint value.
3. A snippet whose marginal value changes after its evidence is currently visible.
4. A relevant snippet whose earlier delivery has negative net value because ordinary recovery is cheap or anchoring is harmful.

Show one failure case your model cannot distinguish. Explain whether adding data, changing the representation, or abstaining could address it.

Do not demand arbitrary-program equivalence. Do demand that the information required for important distinctions reaches the predictor.

## 12. Fifth challenge: can the data support the model?

The 4–6 million parameter encoder is a proposal, not a commitment. Hundreds of tasks may produce many snippet rows, but those rows are correlated and do not create hundreds of thousands of independent outcome experiments.

Compare at least:

- Strong lexical/structural scoring with hand-set rules.
- A small linear or boosted-tree model on cheap task/source features.
- Frozen source representations with a learned head.
- A compact encoder trained from scratch on the proposed traces.
- Offline teacher distillation followed by a small outcome head.

Do not assume a generic code embedding will work because it exists, or reject all embeddings because one probe failed.

Identify the binding scarcity: distinct tasks, repository diversity, candidate exposure, successful and failed continuations, semantic supervision, randomized effects, or computational budget.

For a causal pilot, one proposal is empty/A/B/A+B at matched checkpoints, with randomized order and known assignment mechanisms. Define what such data identifies in expectation under the chosen continuation policy. Replicated forks are not independent tasks. A single binary outcome per arm is not a precise task-specific utility label.

If fitting only a few parameters, specify which ones and which contrasts identify them. Examine rank/feature coverage or the information needed for an analogous identifiability argument. Training every encoder parameter on a tiny intervention dataset is not credible.

Distinguish:

- Nonidentifiability from passive observations.
- Sampling noise in randomized labels.
- Representation misspecification.
- Lack of action support.
- Cross-repository or policy-version distribution shift.

These require different remedies. A large model does not automatically fix any of them.

## 13. Economic accounting: require a plausible route to savings

Retain a resource vector rather than blindly adding all token counters:

`r = (uncached input, cached input, output, reasoning if separately billed/reported, model calls, tool time, wall time, local compute)`.

Provider conventions differ. In the old Codex study, cached input was a subset of total input. Do not assume that convention for OpenCode/Muse without checking its reported fields. Avoid double-counting cache or reasoning, and distinguish a zero reported price on a free endpoint from zero resource use.

Charge for:

- Cold indexing and source encoding, with an explicit amortization denominator.
- Task/state encoding, changed-file updates, retrieval, scoring, and search.
- Delivered evidence across every later prompt where it persists, with actual cache behavior.
- Added outputs, tests, and recovery caused by the intervention.
- Failures, aborted attempts, missing usage, and the no-action path.
- Training and engineering amortization separately from runtime operating cost.

Specify which ordinary work is actually avoided. A prediction of eventual source consumption is not itself a saving. An avoided filesystem read is not the same as an avoided model–tool–model round trip.

Give optimistic, middle, and pessimistic break-even examples with symbolic prices or explicitly invented assumptions. Consider both repeated tasks in one indexed repository and one-off work in a cold repository. Do not produce a claimed percentage improvement from an architecture diagram.

Could the valuable product instead be a fast deterministic tool wrapper with a learned admission decision? Could strong retrieval already capture the economically important gains without a bundle evaluator? Compare these seriously.

## 14. Design the smallest decision-changing experiment

Choose one primary experiment. It should decide whether to invest in training, not attempt to prove every claim at once.

Specify:

1. The hypothesis and its strongest competing explanation.
2. The exact intervention boundary and control.
3. Whether a headroom/expensive-teacher probe precedes training.
4. How tasks and checkpoints are sampled using only admissible information.
5. Which tasks are development versus untouched confirmation.
6. How source snapshots, prompt identity, tool definitions, model policy, candidate contents, and time order are preserved.
7. What must be instrumented beyond CLI JSONL and session export.
8. Which forms of incomplete telemetry invalidate a comparison and which can be reported with bounds.
9. Independent correctness grading and treatment of agent-modified tests.
10. Primary and secondary metrics, including the proposed mechanism such as removed model turns or repeated reads.
11. How many distinct tasks, checkpoints, arms, and repeated continuations are proposed, and why that scale is informative for this decision.
12. Matched analysis, uncertainty, clustering, and the limits of a small pilot.
13. A stopping rule for quota/provider/environment failures so an unavailable model does not consume an entire queue.
14. Concrete proceed, revise, and stop outcomes.

An enriched experiment deliberately selecting redundant or complementary examples can test a mechanism. It does not estimate prevalence or population savings. Include that distinction.

Do not demand thousands of runs before any useful learning. Do not claim tens of runs establish a one-percentage-point correctness margin. Explain which uncertainty is acceptable for a research decision and which claim must wait.

One budget lens you may use is a maximum of approximately 100–150 bounded hosted continuations for the first decision-changing study, excluding very small plumbing checks. If your proposal needs less, prefer less. If it cannot answer the chosen question within that budget, narrow the question rather than pretending it can. These are planning constraints, not permission to execute anything.

## 15. Retrieval and controller failure decomposition

A useful evaluator cannot select missing evidence. A useful selected bundle can still fail to be delivered faithfully. A useful intervention can fail to change the agent's behavior.

Separate at least:

- Candidate omission.
- Source/task representation error.
- Standalone or interaction prediction error.
- Shortlist/proposal loss.
- Search/optimization loss within the admitted menu.
- Excessive abstention or unsafe extrapolation from admission rules.
- Rendering, timing, or stale-source failure.
- Agent response and ordinary recovery.

If you use a bound like `2ε + optimization_gap`, state the domain where uniform error ε is assumed. Such a bound does not control candidates excluded before search, representation collisions, or downstream outcomes under a different continuation policy.

Give practical diagnostics that distinguish these failures without relying on future patch information as runtime features. Privileged future information can be used as a clearly marked offline diagnostic label, not deployed candidate generation.

## 16. Questions we especially want answered

Answer these directly, even if the answer is negative:

1. What is the strongest version of the idea after removing the chess branding?
2. What, if anything, is novel or technically valuable beyond established retrieval, learning-to-rank, caching, contextual decision-making, and distillation?
3. Is the bottleneck the evaluator, the intervention boundary, candidate recall, teacher behavior, or lack of causal headroom? Rank them for this project and explain your uncertainty.
4. Is “learn what OpenCode reads” the right first target? If not, what is?
5. What work could a cheap student truly eliminate while leaving the hosted agent capable of reasoning and verifying?
6. Should we establish intervention headroom with a stronger selector before training a small one?
7. Are learned snippet combinations likely to matter enough to justify their supervision and search complexity? What observation would show that they do not?
8. What is the smallest model justified by the first plausible dataset?
9. Which single unproven assumption is most likely to kill the project?
10. What is the cheapest credible test of that assumption?
11. What plausible positive result would still fail to justify building Contextfish?
12. What negative pilot result should cause us to stop, and what negative result would instead justify changing boundaries or features?
13. If the initial plan is misguided, what concrete alternative better satisfies the user's goal under the same constraints?

## 17. Required response format

Use enough detail to support a decision, but prioritize an answer over an encyclopedia. Structure your response as follows:

### A. Decision first

In approximately 300–500 words, state your recommendation: proceed as proposed, proceed with specified changes, test a narrower premise first, or stop. Give the strongest supporting argument, strongest objection, and most important unknown.

### B. Reconstruct the best version of the idea

Define the decision, state, action, target, and efficiency mechanism in plain language and mathematical notation. Separate what is known, derived, plausible, and unmeasured. Avoid preserving unnecessary architectural commitments.

### C. Adversarial technical review

Challenge the previous proposal's boundary, imitation target, source representation, interaction parameterization, dataset size, causal support, and cost accounting. Offer specific repairs or explicitly reject components. Include the worked conditional-value cases and one remaining representation failure.

### D. Compare the serious alternatives

Use a compact table comparing no change, retrieval/tool-wrapper improvements, an imitation student, an outcome-refined evaluator, and any better alternative you propose. Compare supervision, overhead, expected mechanism, and decisive failure mode. Do not invent measured rankings.

### E. The one experiment to run next

Give the detailed bounded protocol requested above. Include a minimal logging-validation stage and identify exactly when training should begin. Explain why this experiment has greater information value than simply collecting 100 ordinary traces immediately.

### F. Conditional implementation path

Only if the experiment succeeds, describe the smallest subsequent training plan: input representation, fitted/frozen parts, labels, losses, batching/caching requirements, likely hardware fit, and first independent evaluation. Label estimates as estimates. Do not write code.

### G. Falsification ledger

Provide a table with columns: claim, current evidence, missing evidence, smallest falsifier, consequence if false. End with five prioritized next actions and a clear list of what we should avoid building yet.

Be willing to say that we have not found a trainable evaluator yet. Be equally willing to identify a useful restricted opportunity instead of demanding an impossible universal solution. The objective is to make the next project decision substantially better, not to make the current idea sound more sophisticated.
