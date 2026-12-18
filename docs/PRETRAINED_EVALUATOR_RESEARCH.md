# Pretrained code/query scorer probe

## Finding

This probe did not find a viable fifth evaluator for the current Contextfish
selection path. Jina's `jina-embeddings-v2-base-code` has an Apache-2.0 model
card and a 322 MB weight file, and it runs locally on CPU. On the twelve
generated development tasks, its cosine scores separated declared positives
from explicit decoys poorly and in the wrong direction. BM25F was substantially
better on the same evidence. The model also adds a large dependency and model
footprint and slows online query scoring. This is a rejection for admission on
this screen, not a claim about real held-out tasks or coding-agent utility.

The model card identifies a 137 million parameter JinaBERT embedding model
trained on GitHub code and more than 150 million coding question/answer and
docstring/source pairs. It supports 8,192 input tokens but says training used
512-token inputs. The probe compares a 512-token cap with a 2,048-token cap
that includes every supplied query and snippet. Both use mean pooling,
L2-normalized embeddings, and cosine similarity. The model card requires
`trust_remote_code=True`; its config points to a separate Jina architecture
code repository. The probe pins both repositories and redirects those imports
to the pinned local code files.

[Pinned model card and use instructions](https://huggingface.co/jinaai/jina-embeddings-v2-base-code/blob/fa8baa2e34f0fe28aae07f9bd7bcd1215de41dce/README.md),
[pinned model files](https://huggingface.co/jinaai/jina-embeddings-v2-base-code/tree/fa8baa2e34f0fe28aae07f9bd7bcd1215de41dce),
[pinned JinaBERT architecture code](https://huggingface.co/jinaai/jina-bert-v2-qk-post-norm/tree/84441b5f091d8f6b5e907d4f15774791fd2c8240),
and the [Jina Embeddings 2 technical report](https://arxiv.org/abs/2310.19923) are
the primary sources for the model and implementation.

## Frozen inputs and scoring

The probe uses only `/tmp/contextfish-evaluator-dev-v3/fixtures.json`, its
twelve materialized development repositories, and the ten public SWE-bench
Lite query texts declared as `development` in
`bench/manifests/pilot.issue-only.json`. The sealed generated confirmation
handoff was not read. The v3 manifest SHA-256 is
`0477eee8ac4882e1a5860f9db859b686f7a89fdb69b672a7093872db003220e`; the public
query manifest SHA-256 is
`5608994beb90e9b8a02b71cfed5828f49733976667a45f1a66b5f1209c6e11c0`.

The 128 inference pairs comprise all 116 indexed source snippets paired with
their own task query, plus twelve cross-corpus public-query smoke pairs. The
smoke pairs only expand the runtime sample and are excluded from quality
statistics. The 56 snippets in Contextfish's actual retrieved candidate pools
are also measured and repeated separately. Forty of the 116 indexed snippets
are whole-file candidates; none of the 56 actual pool entries is a whole-file
candidate. Every unmatched snippet remains unjudged. Pairwise separation
compares only evidence-positive snippets with snippets matching an explicit
`negative_evidence` predicate.

The scorer embeds raw query text and raw source snippet text separately. It
does not use task labels or repository-specific rules at inference. BM25F
values come from `contextfish.evaluator_bm25.evaluate`; separate control passes
score all indexed snippets and the exact retrieved pools.

| Development set | Jina positive-over-explicit-negative accuracy | BM25F control | Comparisons | Jina mean positive-minus-negative | BM25F mean margin |
|---|---:|---:|---:|---:|---:|
| All 116 indexed snippets | 24.1% | 81.9% | 116 | -0.078 cosine | +91.6 points |
| Actual retrieved pool only | 17.4% | 82.6% | 23 | -0.083 cosine | +95.4 points |

Mean cosine was 0.517 for positive snippets, 0.569 for explicit decoys, and
0.489 for unjudged snippets. Corresponding BM25F mean values were 162.2, 68.2,
and 82.8. The comparisons exclude unjudged snippets from negative pairs.

Positive-only weighted recall@K uses
`K = min(eligible snippet count, max(1, evidence requirement count))`. This
ranking diagnostic does not apply a token budget or the packing stage.

| Candidate set | Candidates | Jina micro / macro recall | BM25F micro / macro recall |
|---|---:|---:|---:|
| All indexed snippets, whole files included | 116 (40 whole files) | 0.250 / 0.219 | 0.594 / 0.633 |
| All indexed snippets, whole files excluded | 76 | 0.422 / 0.383 | 0.734 / 0.755 |
| Actual retrieved pool, whole files included | 56 (0 whole files) | 0.391 / 0.350 | 0.594 / 0.624 |

Excluding whole-file snippets makes function, class, and source-window
expansions easier to compare. It raises BM25F recall as well as Jina recall,
but does not close the gap. The actual pool row is unchanged by that filter
because it contains no whole-file snippets. Applying full-index BM25F scores
to the same retrieved candidates yields 0.656 micro / 0.671 macro recall; the
table uses a BM25F pass over the exact pool as the direct reranker control.

The two indirect-behavior cases show when evidence is missing from the original
retrieval pool. In case 01, pool BM25F, all-index BM25F, and all-index Jina
each recover 0.4 weighted recall. In case 02, the current pool gets 0.0;
BM25F over the expanded full index reaches 1.0, while Jina reaches 0.4. Both
rerankers remain at 0.0 when restricted to the original pool. The second
case's pool lacks `export-filter` and `zero-duration-test`. Thus this embedding
model does not recover missing implementation evidence in these examples,
while candidate expansion plus BM25F can.

At both input caps, pairwise separation and recall rankings were identical.
The 512 cap truncated 8 of the 150 encoded inputs (22 unique queries and 128
snippet encodes); the 2,048 cap truncated none. The longest supplied input was
1,989 tokens. This short probe does not test or support a quality claim for
the model's full 8,192-token context.

## CPU and package cost

The machine was Apple Silicon `arm64` with Python 3.12.12. The probe ran
PyTorch 2.8.0 and Transformers 4.44.2 on CPU, with four PyTorch threads. Neither
PyTorch nor ONNX Runtime was available in the original environment. The
inference stack and model cache live in `/tmp/contextfish-pretrained-probe`; no
project dependency or shared environment was changed. The isolated virtual
environment occupies about 505 MB. The weights are 321,767,312 bytes (322 MB
decimal; 307 MiB).

| Input cap | Model load | 128 document embeddings + 22 query embeddings + pair scores | Cold load + score | Re-embed 56 retrieved snippets, median of 3 repeats | Cached-doc query + rank, median / P95 |
|---|---:|---:|---:|---:|---:|
| 512 tokens | 1.63 s | 7.06 s | 8.70 s | 1.71 s | 28.6 / 30.0 ms |
| 2,048 tokens | 1.45 s | 42.75 s | 44.20 s | 6.31 s | 29.3 / 30.7 ms |

For comparison, BM25F took 20.6 ms to score all indexed snippets for the
twelve development task queries and 9.0 ms to score the actual retrieved
pools. The cached-document neural path spends about 28.6 ms per query at the
median, versus about 0.82 ms per nonempty task for the measured BM25F pool
pass. The repeated 56-pair pass includes source embedding and represents a
reindex/update pass, not query-only latency. Model download time is excluded
from all inference timings.

## Reproducibility and provenance

The model weight repository was pinned to
`fa8baa2e34f0fe28aae07f9bd7bcd1215de41dce`; `model.safetensors` SHA-256 is
`8b53bfd4ae2cd586004a6ca4a16551b630a2a1b1d655ff1ee9be1286a1781c5b`. The
separate architecture code repository was pinned to
`84441b5f091d8f6b5e907d4f15774791fd2c8240`. The downloaded
`configuration_bert.py` SHA-256 is
`3866dabde9264ef5057df1d0d7eefb4dbdf79a49e5bce6c699e7889792eaf650`; the
`modeling_bert.py` SHA-256 is
`0b39ed77af135b9d19b831c83d72d189b776a43805a04294a8b6e968a37adf07`. Both
architecture source files carry Apache-2.0 license headers. The probe patches
the local `config.json` so Transformers loads those pinned local files instead
of following the model card's mutable external `auto_map` reference.

Run the frozen experiment with the isolated environment:

```sh
uv run --extra dev --extra chess -- python bench/pretrained_probe.py prepare
uv venv --python 3.12 /tmp/contextfish-pretrained-probe/.venv
uv pip install --python /tmp/contextfish-pretrained-probe/.venv/bin/python \
  torch==2.8.0 transformers==4.44.2 huggingface-hub==0.34.4 safetensors==0.6.2
/tmp/contextfish-pretrained-probe/.venv/bin/python bench/pretrained_probe.py fetch-model
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  /tmp/contextfish-pretrained-probe/.venv/bin/python bench/pretrained_probe.py score
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  /tmp/contextfish-pretrained-probe/.venv/bin/python bench/pretrained_probe.py score --max-length 2048
```

`prepare` verifies the v3 repository commits and file hashes before building
the 128-pair manifest. `fetch-model` obtains only the pinned files and verifies
the resulting model/code hashes. Both scoring passes run offline. The
machine-readable pair manifest and results are in
`/tmp/contextfish-pretrained-probe/pairs.json`,
`/tmp/contextfish-pretrained-probe/result.json` (512), and
`/tmp/contextfish-pretrained-probe/result-2048.json`. These are experiment
artifacts, not package data or frozen evaluator parameters. The virtual
environment creation and install are isolated from the shared project
environment.
