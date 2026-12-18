# Semantic reranker prototype

This experiment tests a small local cross-encoder as a second-stage scorer for a fixed Contextfish retrieval pool. Its public API is `evaluate(index, task, diagnostics, retrieved) -> dict` in `evaluator.py`. It keeps the retrieved candidate IDs and order, source text and metadata, costs, mandatory pins, conflicts, and relationships fixed. It only changes `value`, `covers`, `reasons`, and the scorer record. It adds no trusted relationship edges.

For an in-process evaluator adapter, add this experiment directory to `sys.path` and call `evaluate(index, task_text, diagnostics, retrieved)`; the process can set `CONTEXTFISH_SEMANTIC_PYTHON` and `CONTEXTFISH_SEMANTIC_MODEL_DIR` to select the isolated runtime and pinned local model. For standalone scoring, `score_cli.py` accepts one JSON object on stdin with schema `contextfish.semantic-score-request.v1`, string `task` and `diagnostics`, and a `candidates` array containing string `id` and `text` fields (plus optional `path`, `kind`, and `symbols`). It returns JSON candidate logits plus model-load and inference timings. The public evaluator wraps that CLI and applies Contextfish validation.

The semantic model scores `(task + diagnostics, candidate)` pairs and converts raw logits to within-query midrank percentiles. The candidate document concatenates path, kind, symbols, and source text. The current fusion is `0.45 * semantic midrank + 0.30 * structure value + 0.25 * BM25F value`; direct executable-source anchors retain their structure score as a floor. It uses no candidate cost feature. The API validates its result with Contextfish's existing evaluator validator.

Inference is a standalone JSON-in/JSON-out CLI in `score_cli.py`, launched by `evaluator.py` in an isolated Python environment. The caller can stay on the project Python 3.12 environment without PyTorch or Transformers. Inference is local and offline after model fetch. The scorer loads the model for each call, so the measured latency includes a roughly 1.3 s model load; the 18-case DEV screen measured about 37 ms median model inference per fixed pool. The model uses a maximum pair length of 384, at most 192 query tokens, and batches of 16 candidates. Model and environment artifacts stayed below the 1 GB research limit.

## Model choice and provenance

The selected probe is `NamanAgnih0tri/code-reranker-miniLM-staqc`, revision `9bcf5f1cceef4914e2fc564b2e4ee78410626702`. Its model card describes a MiniLM cross-encoder fine-tuned on StaQC question-to-code pairs and declares Apache-2.0. The exact weights hash and hashes for every downloaded tokenizer/config artifact are in `model-manifest.json`. The card's self-reported CoNaLa results were not treated as Contextfish evidence, and the declared license is recorded without an independent legal audit. `trust_remote_code` is disabled, the pinned configuration has no `auto_map`, and the scoring process requires local files.

A second, out-of-domain probe uses the official `cross-encoder/ms-marco-MiniLM-L6-v2` passage-ranking model at revision `233902d25c440f23af6f7d6e94d2946bac0bee0a`. It declares Apache-2.0 and its card documents Transformers `AutoModelForSequenceClassification` loading. Its hashes are recorded separately in `msmarco-probe-manifest.json`. It was included to avoid interpreting the prior Jina embedding result or the StaQC result as evidence about every neural reranker; MS MARCO passage ranking is not code retrieval, so it is an intentionally weak domain match.

Code-search literature supports testing a cross-encoder after candidate generation: jointly encoding the query and code allows token-level interaction, and a retriever-ranker cascade controls scoring cost. The cited work also emphasizes ranking-based hard-negative sampling for distinguishing difficult code candidates. That is a useful design direction, but the current small StaQC model does not establish that a pretrained model will transfer to Contextfish's exact source-evidence task. See [Dong et al., *Improving Code Search with Hard Negative Sampling Based on Fine-tuning*](https://arxiv.org/abs/2305.04508), and the [pinned StaQC model card](https://huggingface.co/NamanAgnih0tri/code-reranker-miniLM-staqc/tree/9bcf5f1cceef4914e2fc564b2e4ee78410626702) and [official MS MARCO cross-encoder card](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/tree/233902d25c440f23af6f7d6e94d2946bac0bee0a).

## Reproduction

Use an isolated environment so the project's dependency set stays unchanged:

```sh
uv venv --python 3.13 /tmp/contextfish-semantic-v3/.venv
uv pip install --python /tmp/contextfish-semantic-v3/.venv/bin/python \
  -r experiments/evaluators-v3/semantic/requirements.lock.txt
CONTEXTFISH_SEMANTIC_PYTHON=/tmp/contextfish-semantic-v3/.venv/bin/python \
  /tmp/contextfish-semantic-v3/.venv/bin/python \
  experiments/evaluators-v3/semantic/fetch_model.py
```

Then run the DEV-only ranking screen and the comparable greedy-pack screen:

```sh
CONTEXTFISH_SEMANTIC_PYTHON=/tmp/contextfish-semantic-v3/.venv/bin/python \
CONTEXTFISH_SEMANTIC_MODEL_DIR=/tmp/contextfish-semantic-v3/model \
  .venv/bin/python experiments/evaluators-v3/semantic/screen_dev.py
CONTEXTFISH_SEMANTIC_PYTHON=/tmp/contextfish-semantic-v3/.venv/bin/python \
CONTEXTFISH_SEMANTIC_MODEL_DIR=/tmp/contextfish-semantic-v3/model \
  .venv/bin/python experiments/evaluators-v3/semantic/screen_pack_dev.py
```

Both scripts read only `docs/evidence/evaluator-loop/fresh-specs/development.cases.json` and `docs/evidence/evaluator-loop/round2-specs/development.cases.json`. The pack screen holds one retrieved pool fixed across baseline, structure, focus, and semantic evaluators, uses the project's exact tokenizer and greedy selector, checks final rendered budgets, and evaluates requested budgets at 0.70, 1.00, and 1.35 scales. Results retain per-case IDs, selected evidence, negative hits, costs, timings, and pool hashes. These generated cases are DEV-only, not natural heldout data and not coding-agent outcomes. They are an admission screen; they cannot stand in for the authorized real coding-agent comparison. Retrieval/selection metrics do not imply token savings or task-success gains.

On the fixed-pool greedy-pack screen, the three requested budget scales selected the same evidence in these cases. Fresh-spec weighted evidence recall was 0.609 baseline, 0.688 structure/focus, and 0.625 semantic; all four arms hit 9/12 explicit negative requirements. Round-2 DEV recall was 0.474 baseline, 0.763 structure/focus, and 0.711 semantic; semantic and structure each hit 7/8 negatives, while focus hit 6/8. Mean semantic evaluator latency was 1.52 s on fresh-specs and 1.81 s on round2-specs, compared with 1–5 ms for structure/focus. This is negative admission evidence for the current hybrid on generated DEV data. The API is retained as a concrete experimental candidate for the separately authorized agent trial, not as a recommended default.

The initial rank screen and fusion-weight sweep are preserved as distinct artifacts. The StaQC sweep fits its grid only on the 12 fresh-spec DEV cases and reports the 6 round-2 DEV cases separately; neither is heldout. Higher StaQC neural weights reduce fresh-spec ranking recall, and the current 0.45 blend has no supporting DEV evidence. The API is retained as a concrete experimental candidate for the separately authorized agent trial, not as a recommended default. Review both negative and positive examples before interpreting any result.

The separately pinned MS MARCO probe can be fetched and screened with:

```sh
/tmp/contextfish-semantic-v3/.venv/bin/python \
  experiments/evaluators-v3/semantic/fetch_ms_marco_probe.py
CONTEXTFISH_SEMANTIC_PYTHON=/tmp/contextfish-semantic-v3/.venv/bin/python \
CONTEXTFISH_SEMANTIC_MODEL_DIR=/tmp/contextfish-semantic-v3/model-msmarco \
  .venv/bin/python experiments/evaluators-v3/semantic/sweep_dev.py \
  --output msmarco-probe-fusion-sweep-results.json
```

The standard API metadata identifies the StaQC model. The MS MARCO run is a raw model/weight-grid probe through the same scorer CLI and is reported separately; it is not the `evaluator.py` artifact.

That out-of-domain probe's top-K weight grid is mixed: at neural weight 0.05, fresh-spec recall was 0.624 versus structure's 0.671, while round-2 DEV recall was 0.917 versus 0.817; weight 0.10 scored 0.574 fresh and 0.900 round2. This is a reason to test alternatives rather than generalize from one embedding or one cross-encoder. It remains ranking-only, has no budgeted-pack screen, and is not evidence for code retrieval or task-success gains.

For admission, `screen_pack_dev.py --proposals` also compares the strongest grid ablation (StaQC n00, which disables the model), the best nonzero StaQC weight (n05), and the MS MARCO n05 candidate using the same fixed-pool greedy pack. On fresh-specs, all three tie structure at 0.688 weighted recall and 9/12 negative hits. On round2-specs, StaQC n00 reaches 0.842 but hits 8/8 negatives; both neural n05 variants tie structure at 0.763 but hit 8/8 negatives versus structure's 7/8. Mean scorer time is 1.73 s for StaQC n05 and 1.75 s for MS MARCO n05. None meets the two-suite rule of no recall loss and no increase in explicit decoys, so this experiment admits no semantic adapter. `evaluator.py` remains the explicitly unqualified .45 StaQC prototype, available only for a separately chosen real-agent stress test; it is not the recommendation or default.
