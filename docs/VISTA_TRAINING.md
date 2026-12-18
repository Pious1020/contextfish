# CPU training campaign

The remote project is now `~/run_ext_mega/contextfish`. The earlier Muse campaign
stopped after HTTP 429 responses. This separate job makes no hosted-model calls.
Vista's compute node could install PyPI dependencies but could not resolve the
dataset host. Shards are therefore staged to the persistent remote cache using
ordinary file transfers; compute jobs verify all hashes again before use.

`bench/vista/train_choices.sbatch` reserves one 144-core GG node in allocation
`IRI25015`. It verifies parser/metric contracts, downloads twelve SHA-256-pinned
Parquet shards (1.114 GB combined), and reads only `instance_id`, `model_name`,
and `trajectory`. Final patches, test logs, and success labels are excluded from
the reader. Dataset source: [Nebius SWE-agent trajectories](https://huggingface.co/datasets/nebius/SWE-agent-trajectories),
revision `68195a1450865274106246d0d0296a1d6807b88e`. CC BY 4.0 attribution is
retained in the lock file; repository licenses and originating model terms also apply.

The objective is predicting the next explicit `open` request following a parsed
`find_file` or `search_dir` result. OTHER is a competing action. Missing or
unparsed next actions are censored. Paths, query, task lexical overlap and prior
exposure produce 22 numeric features; there is no learned code encoder here.
An attempted open is not necessarily a successful read or useful evidence.
No logged command is executed.

Repository-hash partitions are fixed before training. All issues and repeated
trajectories from a repository stay together. The four repositories used in the
Muse development campaign are excluded. Identical state/choice duplicates are
removed, candidate training weights give issues equal total influence, and
evaluation averages decision accuracy within each issue before averaging issues.

Execution uses a bounded process queue with 96 parser processes. Fifteen model
configurations (3 regularized logistic and 12 histogram-gradient-boosting models)
run in parallel. A benchmark on full training rows compares 1/4/16 native threads
before choosing a thread count; concurrent fits are bounded by 128 total native
threads and the fifteen available configurations. Arrays are read-only
memory maps shared by workers. Model choice uses validation repositories only;
the selected model and three fixed baselines are scored on test repositories.
Source and dataset hashes, all fitted models, metrics, and five-second node CPU
samples are retained. Parallelism limits are configurations, not utilization claims.

Raw data are cached once under `datasets/`; no repository clones or disposable
agent environments are created. Dependencies live in node-local `/tmp` and are
removed when the job exits. Results survive under `results/training-JOBID/`.

Submit from the remote project directory, after installing a frozen source bundle:

```sh
sbatch -A IRI25015 training-source-v3/bench/vista/train_choices.sbatch
```

If extraction and fitting finished but reporting was interrupted, set
`CONTEXTFISH_REUSE_RUN` to the absolute result directory before submission. The
new run verifies feature-source, dataset and dependency versions and hard-links
arrays and completed fits into its own result directory. It preserves the
original failed report and avoids repeated fitting or copying large arrays.

The selected model is also evaluated, without fitting, on saved complete control
Muse runs. Censored next messages are excluded, and parallel reads can have
multiple positive labels. Trace hashes pin the transfer cohort. This is reused
development data, not fresh confirmation. Source-policy and Muse metrics are
reported separately.

This is behavioral warm-start training using other agents. Its test accuracy does
not establish insertion benefits, coding success parity, or token savings. No
model is automatically deployed into the agent experiments.
