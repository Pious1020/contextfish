# Contextfish: reason out a practical learned context evaluator

## Your assignment

You are advising a researcher building Contextfish, a system intended to reduce the total cost of AI coding agents by choosing better context. Your job is to reason through the central learning problem and recommend a concrete, economically plausible approach.
e
Respond in text only. Do not write or run code, create files, modify a repository, install packages, invoke tools, run experiments, or claim measurements. Mathematical notation, derivations, worked numerical examples, and conceptual diagrams are welcome. Explain the arguments needed to assess your conclusions; a diary of your reasoning process is unnecessary.

You have all necessary project context below. Do not assume access to local files. The paths and references identify existing work; they are not instructions to inspect it.

The question is:

> Can we learn a cheap local evaluator from instrumented OpenCode coding runs, so that it predicts the additional value of a source snippet or bundle given the task and context already available—and does so cheaply enough to improve the complete coding workflow?

We want more than a literature overview, another general architecture, or an assurance that neural networks can approximate functions. Choose a first learning strategy, work through its consequences, and tell us where it will and will not work.

Do not assume that either neural training or the Stockfish analogy must succeed. A well-supported alternative or negative conclusion is acceptable. But do not dismiss an imperfect representation merely because it lacks complete program semantics: the practical target is statistical improvement on a defined workload, not universal semantic equivalence or perfect prediction.

## 1. What the user actually wants

The original intuition came from Stockfish:

- A position has a value that depends on the arrangement of pieces.
- An engine explores combinations and sequences using a cheap evaluator.
- A piece's isolated value does not explain its value in the position.
- Similarly, a code snippet's isolated relevance does not explain its value alongside the agent's existing context and other snippets.

The desired transfer is a learned position evaluator plus efficient incremental search. We do not require converting files into literal chess pieces, using unchanged Stockfish weights, or preserving chess legality. If a literal reduction offers something useful, explain it; otherwise focus on the transferable computation.

The user specifically rejected making a separate large-model call every time we select context. Training may use hosted agents or model-generated supervision offline. Deployed context evaluation should run locally and cheaply. Do not hide a second LLM behind “semantic feature extraction.”

The evaluator should understand that:

- A complete implementation can be more useful than a cheap signature.
- Two individually relevant snippets can repeat the same evidence.
- Two individually weak snippets can jointly explain a bug.
- A test can clarify an implementation's contract without replacing the implementation.
- Already visible evidence usually changes additional value.
- An agent may cheaply recover omitted context through ordinary search.
- More context can distract, anchor the agent incorrectly, or increase later prompt costs.
- The best action can be to add nothing.

We care about correctness and total cost across attempts, including failures. Lower context-pack size alone is not success.

## 2. Current proposal: learn from instrumented OpenCode

The user proposes modifying OpenCode so it records which files appear relevant and how the agent uses them, then training a neural network on those records.

Clarify precisely what this proposal can observe:

- OpenCode is an agent harness around a hosted language model.
- We can observe explicit search queries, candidate results returned to the agent, file reads, rendered source ranges, tool calls, edits, tests, assistant outputs, and usage.
- We can add logging of the exact ordered context supplied at a provider call, subject to the observable interface.
- We cannot assume access to hosted model weights, attention, internal beliefs, hidden ranking scores, or a ranking of every file.
- A model's decision to read a file is an action, not a numeric estimate of its causal usefulness.
- A path that was never returned or considered is not automatically a negative example.
- A file appearing in a final patch is evidence of editing relevance, not proof that its earlier inclusion reduced agent cost.

We can instrument selection at two levels:

1. Passive logging of ordinary coding runs, for learning agent behavior and useful representations.
2. Selected controlled interventions at reproducible checkpoints, for estimating the effects of alternative delivered context.

We prefer to exploit passive data first if useful, and spend on interventions where they provide information that passive data cannot. Do not turn this preference into an assumption that passive imitation identifies utility.

## 3. Components actually found in the local agents

### OpenCode and FFF

The inspected OpenCode snapshot uses @ff-labs/fff-bun 0.9.4. Its filesystem search adapter creates FFF with a repository base path and aiMode enabled, obtains numeric search scores, and sorts results by total score. A fallback uses fuzzysort and ripgrep.

FFF is a local Rust search/index library. Its upstream scoring machinery includes fuzzy path matching, access/modification frequency and recency, Git-related signals, and optional location-related scoring. The precise active signals depend on the version and mode; do not assume all are enabled in OpenCode's pinned AI mode.

FFF provides retrieval candidates and input features. Its scores do not directly estimate coding success or token savings. The adapter we inspected returns paths/types after ranking rather than a calibrated utility estimate. The flag aiMode does not imply neural utility prediction.

OpenCode already records tool activity and model usage through its event infrastructure. Additional instrumentation is needed to preserve candidate exposures, raw retrieval scores, exact delivered ranges, and feature freshness. Full reproducible context checkpoints and grading are not supplied automatically by the existence of event logs.

### Claude Code

The inspected local source uses model-driven search and exploration, model-generated compaction, and deterministic recency/token rules. A memory selector calls Sonnet with memory filenames/descriptions and asks for up to five relevant items. That is not a local evaluator network we can extract. The user does not want this extra runtime-model-call approach.

### Hardware and operating constraints

The available local machine was inspected: Apple M3 Pro, 18 GiB unified memory, 11 CPU cores, 14 GPU cores. A small ranker can be considered; training a large code model from scratch is not the intended first step.

Hosted coding-agent runs are available conceptually, but no new spending or campaign is authorized by this prompt. Estimate resource needs; do not initiate anything.

Large duplicated checkouts and dependencies caused disk pressure during earlier evaluation. Prefer content-addressed snapshots, incremental logs, bounded environment reuse, and explicit retention accounting in the proposed data strategy. Do not assume every fork needs a full physical repository copy.

## 4. Existing project and evidence

Contextfish already has a standalone CLI, source indexing, snippet candidates, token-budget packing, heuristic evaluators, and greedy/bounded-search experiments. It has tested lexical/BM25-style relevance, source structure, graph relations, calibrated source-evidence preferences, and pretrained neural ranking.

Some failures:

- Useful implementations can be absent from the candidate pool.
- Cheap signatures can outrank the implementation containing the bug.
- Higher standalone score does not guarantee selection when coverage and value-per-token terms dominate.
- Better evidence retrieval does not necessarily improve coding outcomes.
- A better optimizer cannot repair a utility model that prefers the wrong evidence.

### Broad real-agent evaluation

There were 145 primary coding-agent attempts: five policies on the same 29 eligible issues across Django, SymPy, and Sphinx.

| Policy | Solved / 29 | Total input-plus-output tokens relative to ordinary, 28 matched tasks |
|---|---:|---:|
| Ordinary agent search | 18 | Baseline |
| Structure | 16 | +5.2% |
| Focus with global BM25 | 18 | +6.4% |
| New spans evaluator | 16 | +13.6% |
| Pretrained neural reranker variant | 16 | −2.8% |

The neural variant was a pretrained StaQC MiniLM reranker combined with other scores. It was not trained on randomized marginal agent utility. Its lower observed token count came with two fewer solves.

All policies used Codex CLI with the same gpt-6-luna/max configuration and a 240-second agent limit. Contextfish treatments supplied an initial pack capped at 2,000 tokens; normal search remained available. These experiments test initial seeding, not dynamic context management or an OpenCode-trained evaluator.

The token totals use 28 tasks with usage observed for every policy. Two timeout runs across the full table lacked final usage; missing values were not treated as zero. Solve counts retain all 29 tasks. This was native regression-test adaptation, not an official SWE-bench harness evaluation. Single attempts, Python-only repositories, a cross-phase prompt mismatch, and candidate serialization/order differences limit conclusions.

Thirty additional attempted replications were affected by an account usage limit and are not clean replication evidence. An earlier 64-attempt development campaign is separate.

Treat all these tasks as development history. A new final evaluation needs separate tasks and repository-aware splits. Neither repeated tuning on the same tasks nor thousands of snippets from those tasks creates thousands of independent task outcomes.

### Earlier embedding probe

A pinned Jina code embedding model performed poorly on generated evidence-versus-decoy ranking: 17.4% positive-over-explicit-decoy accuracy in the actual 56-snippet candidate pools, versus 82.6% for BM25F in that screen. Cached-document query/ranking took about 29 ms versus roughly 0.82 ms for the tiny BM25F pool screen. These are narrow diagnostic results, not proof that learned utility or every embedding architecture fails.

### Two previous mathematical proposals

The first proposal formalized state-conditioned utility, separate success/cost predictions, saturating evidence coverage, signed terms, pair/triple factors, and randomized checkpoint learning. Its arithmetic was checked, but its task/source feature map could erase relevant distinctions. No real utility model was trained.

The second proposal implemented a narrow AST interpreter and 22 action features with tied success/cost heads. It repaired one constructed distinction and supported some exact redundancy arithmetic.

However:

- Its semantic domain was simple unary Python integer functions and explicitly formatted literal task cases.
- Ordinary constructs such as assignments, loops, classes, many imports, and arbitrary task prose were unsupported.
- It admitted 0 of 271 audited top-level Contextfish functions across 21 Python files.
- Two exact feature collisions remained, including loss of which requested case was wrong.
- Utility predictions used invented weights. A small coefficient recovery demonstration used synthetic outcomes.
- No coding-agent continuations, real utility training, or end-to-end benefit measurements were performed.
- Its 3,487 checks established specified mechanisms, not practical usefulness.

FFF warm preparation measured 1.417 ms median on a tiny cached fixture. That does not establish affordable full neural encoding, production coverage, or savings.

The lesson is not “exact interpretation is impossible, therefore abandon evaluation.” The lesson is to avoid replacing the statistical learning problem with a semantic whitelist that rejects the target workload. We need useful representations with measured limitations, not exact understanding of arbitrary programs.

## 5. Define the decision and the target before choosing a network

Use notation if helpful:

- s: observable task, source snapshot, ordered visible context, exposure history, remaining resources, and relevant harness state.
- C(s): a cheaply retrieved candidate set of original-source snippets.
- B: an admissible bundle, including the empty bundle.
- π: the specified ordinary continuation policy after context is delivered.
- pπ(s,B): expected independently graded success.
- cπ(s,B): expected remaining resource cost, including failures.
- h(s,B): selection, retrieval, representation, rendering, and delivery overhead.

Explain how a learned evaluator would estimate the difference between B and empty, or the marginal effect of adding i to B.

Choose whether the first target is next-read imitation, outcome prediction, pairwise bundle preference, direct utility difference, or a staged combination. Specify the loss and supervision in enough mathematical detail to determine what is being learned.

Keep success and resource cost distinguishable. A scalar training reward is permissible if its tradeoff is explicit and sensitivity is analyzed. Do not silently choose an acceptable correctness loss on the user's behalf.

State whether you are solving one context insertion at a fixed checkpoint or a repeated control problem. Prefer the smallest useful first decision, but explain how exposure-dependent values and later adaptation fit. Do not demand a full POMDP solution before testing a local intervention.

## 6. The central issue: imitation, distillation, and actual efficiency

Work through the user's idea seriously.

Could a student learn enough from ordinary OpenCode behavior to improve total efficiency even before causal utility training? If so, identify the mechanism:

- Deliver evidence earlier?
- Avoid repeated reads?
- Replace several search round trips?
- Filter tool output more effectively?
- Approximate an expensive teacher selection process?

There is an important accounting trap: the hosted agent already chooses reads inside the reasoning calls needed for coding. Predicting its next read locally does not necessarily eliminate that provider call. Explain exactly which work disappears and which work merely moves elsewhere.

Separate:

1. Learning to mimic FFF's rankings.
2. Learning to imitate the hosted agent's explicit source choices.
3. Learning representations from future use/edit/test signals.
4. Learning which delivered contexts causally improve correctness or cost.

For each, say what its labels actually establish. Address exposure bias, position bias, unobserved candidates, failed runs, noisy terminal grades, delayed credit, teacher mistakes, and changes in policy after the student is deployed.

Do not label every unchosen file irrelevant or every read helpful. If inverse propensity weighting is proposed, explain where the propensity is known and where it is not.

Give a practical division of labor: which lessons can come from plentiful passive traces, which require randomized alternatives, and which cannot yet be learned from our available observations.

## 7. Choose a concrete source-aware neural representation

Compare a few serious candidates briefly, then select one first architecture.

You may consider frozen pretrained code features plus a small head, joint task/snippet encoders, attention over candidate bundles, graph models, low-rank interaction models, incremental pooled representations, or another justified option. Do not treat any choice as mandatory.

For your chosen model specify:

- What text and structured features enter it.
- How task meaning reaches snippet scores.
- What is cached per repository, per source version, and per task.
- What is frozen versus trained.
- The approximate dimensions and parameter counts.
- How existing visible context is represented without re-encoding an entire long transcript for every candidate.
- How code changes invalidate caches.
- How redundancy, complementarity, negative interference, and token burden can affect scores.
- Whether candidate order is ignored and delivered prompt order is fixed or modeled.
- How much computation is reused between nearby candidate bundles.

Do not hide a large encoder behind a tiny head and call inference cheap. Include query encoding, changed-source encoding, context-state updates, interaction computation, and every search evaluation.

A finite learned representation can have collisions. Explain why the proposed information is likely adequate for a specified workload and how harmful collisions would be detected. Do not promise universal semantic sufficiency.

## 8. Work through the mathematics of combinations

Give at least four numerical examples with invented values explicitly labeled:

1. Two useful snippets that largely duplicate each other.
2. Two weak standalone snippets that are useful together.
3. A previously useful snippet whose marginal value drops after exposure.
4. An apparently relevant snippet with negative net intervention value because the ordinary agent would find it cheaply or because it distracts.

Show how the chosen parameterized model can represent these examples, not just how an oracle utility table could. Where the architecture cannot express a case, say so.

Derive or explain the marginal update used in search. Account for the possibility that a learned pooled state loses identity or higher-order information.

Do not assume global submodularity if complementarity is required. Do not assume pairwise interactions cover every dependency. Do not use multiplication of soft evidence coverage as an exact expectation without the required dependence assumptions.

Also consider whether optimizing a learned score over many bundles exploits its errors. Explain the role of conservative search, ensemble disagreement, regularization, or support restrictions without claiming these establish guarantees they do not have.

## 9. Design the smallest informative data strategy

Propose an economical sequence, not an immediate enormous experiment.

Explain what to log in ordinary OpenCode runs, how to create training examples, what constitutes a negative or censored example, and how to avoid future information leaking into runtime inputs.

Training targets may use later outcomes. Runtime features may not use later patches, hidden tests, or future agent actions.

For controlled data, explain how to choose checkpoints and alternative bundles, whether to use empty/A/B/A+B comparisons, and when repeated continuations are worth their cost. Do not require exhaustive subset enumeration.

Explain what a reproducible fork means for a hosted agent: serialized observable history, source state, model settings, and ordinary policy—not guaranteed restoration of hidden model state. Cache, scheduling, and delay effects need consistent treatment.

State the minimum evidence that would:

- Justify proceeding from imitation to a limited policy trial.
- Distinguish learned interaction benefits from a stronger additive baseline.
- Justify a larger evaluation.
- Cause us to stop or change representation.

Dataset sizes must be proposals with assumptions, not invented sample-complexity guarantees. Distinguish task count, checkpoint count, continuation count, and correlated snippet examples. Include a repository-held-out or otherwise defensible transfer test and policy/version drift.

## 10. Estimate time, compute, storage, and break-even honestly

Separate engineering time, hosted-agent collection time, local feature extraction, neural training, local inference, and evaluation.

Provide small/medium/larger scenarios, stating assumptions about task length, concurrency, model size, context size, and number of examples. Give formulas so the estimates can be revised.

At minimum:

    collection wall time ≈ total continuation minutes / effective concurrency

with adjustments for setup, rate limits, failures, and shared hardware.

Distinguish training a small head on cached representations from fine-tuning an encoder and training a code model from scratch. Say what is plausible on an 18 GiB M3 Pro and when a rented GPU becomes worthwhile. Do not invent benchmark throughput or quote unverified current prices.

Estimate memory for weights, optimizer state, activations, cached vectors, and process overhead. Explain how repository/test artifacts could dominate disk even when model weights are small.

Write a complete break-even identity. For example, any avoided agent work must exceed indexing amortization, source/task encoding, per-decision scoring/search, and extra delivered-context costs across all attempts, including abstentions.

Cached input, uncached input, output, and latency are different quantities. If converting to money, leave unknown prices symbolic rather than claiming a universal cost per token. Training cost can be amortized over deployments, but it does not disappear.

Explain how a cheap student can beat the teacher on efficiency without necessarily being a better reasoner, and what evidence would show that mechanism actually operates.

## 11. Evaluation must answer the user's question

Specify comparisons against:

- Ordinary OpenCode search.
- FFF retrieval with a simple token-budget rule.
- A strong cheap lexical/structural baseline.
- The existing Contextfish scorer where comparable.
- The proposed imitation-trained model.
- An outcome-refined model only if the data strategy supports it.

Use ablations sparingly and explain what each resolves. Separate candidate-pool improvements from evaluation improvements without losing the end-to-end product comparison.

Report all-attempt success and total resource use. Avoid success-only cost averages, selected positive examples, missing usage as zero, or lower token counts achieved by failing earlier.

A small pilot can reject a bad idea or demonstrate a mechanism. It cannot automatically establish tight correctness parity. If recommending noninferiority bounds, distinguish the desired product constraint from the evidence achievable with the proposed sample. Do not let a need for impossible certainty force permanent abstention.

Repeated model calls on the same issue are not independent repositories. Training and test tasks must stay separate. Search latency and plausible rankings are diagnostics, not proof of coding benefit.

## 12. Specific questions you must settle

1. Is the best first model an imitation policy, a value evaluator, or a hybrid? Choose and justify.
2. What exactly can OpenCode traces teach without intervention?
3. What minimal extra intervention data buys information passive traces cannot supply?
4. Can a small network understand enough task/source semantics without expensive online encoding? Give a concrete representation and limitations.
5. How can the model evaluate combinations cheaply without scoring every subset with a large cross-encoder?
6. Where does FFF help: candidate recall, latency, feature quality, or learned utility? Distinguish them.
7. Which teacher work does deployment actually avoid?
8. How does training handle ordinary search recovering missing evidence?
9. What part of the Stockfish/NNUE architecture transfers, and what assumptions fail?
10. What is the strongest plausible failure mode even if training loss looks good?
11. What is the smallest result that would convince you this is worth building?
12. What observation would make you recommend abandoning the learned evaluator and keeping only faster retrieval?

## 13. Required form of your answer

Lead with your recommendation and confidence. Then provide:

1. A short explanation of the idea in ordinary language.
2. A rigorous distinction between the learnable targets and available observations.
3. One selected architecture, including source/task representations, combination scoring, and incremental computation.
4. The objective, learning procedure, and worked examples.
5. A staged data plan grounded in modified OpenCode, including the role and limits of passive imitation.
6. Resource estimates and the conditions for economic break-even.
7. A compact evaluation plan with explicit stop/proceed criteria.
8. The strongest objections to your own recommendation and how each could be resolved.
9. A final decision table: known from supplied evidence, mathematically derived, plausible hypothesis, and requires measurement.

You may reject assumptions in this prompt. If you do, replace them with a better-defined alternative and explain the practical consequence.

Do not spend most of your answer repeating that more data is needed. Explain what data, why it changes the decision, and how to obtain it economically. Do not answer only “use a neural network,” “use reinforcement learning,” “add embeddings,” or “train on successful traces.”

Do not produce code or attempt implementation. The desired output is a reasoned technical recommendation that a separate engineering agent can later implement.

## Optional conceptual references

These are research leads, not proof that our application works. Use only details you can support from your knowledge or the descriptions given here; do not invent results or claim to have opened them.

- FFF: https://github.com/dmtrKovalenko/fff — local search/indexing and ranking machinery.
- Set Transformer: https://proceedings.mlr.press/v97/lee19d.html — attention-based modeling of sets and interactions.
- Learning To Retrieve Prompts for In-Context Learning: https://arxiv.org/abs/2112.08633 — learned retrieval using language-model feedback.
- Learning to Retrieve In-Context Examples for Large Language Models: https://arxiv.org/abs/2307.07164 — model-feedback supervision and retriever distillation.
- Repoformer: https://arxiv.org/abs/2403.10059 — selective retrieval for repository-level completion, a narrower setting than whole coding-agent control.
- Learning to Search in Branch and Bound Algorithms: https://proceedings.neurips.cc/paper_files/paper/2014/hash/533d190f5aa2926b2a8a30c8bea0e05d-Abstract.html — learning search decisions rather than hand-designing every heuristic.
- Doubly Robust Policy Evaluation and Learning: https://arxiv.org/abs/1103.4601 — evaluation with outcome models and logging probabilities, subject to support and other assumptions.

The important contribution of your answer should be the reasoning that connects these ideas to our actual observations, constraints, and decision—not a catalog of names.
