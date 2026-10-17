# Vista compute-node setup

This setup uses one GG compute node for at most 15 minutes. It verifies the
Linux ARM OpenCode 2.0.29 package against pinned NPM SHA-512 integrity, creates
an ephemeral Python environment, runs probe/installer contract tests, and runs
two concurrent synthetic Muse agents with independent grading and payload audit.
It does not run a research campaign or train a model.

The remote project is `~/psv/contextfish`. Source, logs, saved tools and results
live there. Active source copies, virtual environments, agent workspaces and
isolated XDG state use compute-node `/tmp`, with cleanup on ordinary exit.
No local authentication files are transferred. The verified binary is saved at
`tools/opencode-2.0.29-linux-arm64/opencode`. Source manifests accompany results.

Submit from the remote project root:

```bash
cd ~/psv/contextfish
sbatch --test-only -A YOUR_PROJECT source/bench/vista/bootstrap.sbatch
sbatch --parsable -A YOUR_PROJECT source/bench/vista/bootstrap.sbatch
```

Use the project's exact accounting capitalization. The lowercase account shown
by Slurm associations can fail TACC's accounting preflight. The setup never
requests a specific compute node; Slurm chooses it. No `--mem`, GPU request, or
login-node agent invocation is used.

Evidence is under `results/setup-JOBID/`; Slurm output is `setup-JOBID.log`.
`summary.json` records status, version, host, contract tests, and smoke outcome.
Each smoke arm preserves original/delivered requests, provider responses,
session export, patch, audit, and an independent grade. Concurrent smoke results
only validate deployment; they cannot establish context-selection efficiency.

For subsequent experiments, add a rate-limited worker queue and port task/runtime
paths before scaling. Keep per-worker writable state separate and cap nested
test threads. Larger active logs/checkouts should remain node-local or in the
appropriate scratch area; retain compact archives and decision reports in `psv`.
Do not copy Mac binaries, virtual environments, Rust build directories, old
benchmark working trees, or credentials into the source bundle.

Policy references: [Vista jobs](https://docs.tacc.utexas.edu/hpc/vista/running/),
[TACC AI and login-node guidance](https://docs.tacc.utexas.edu/basics/conduct/).
GG jobs currently have a 15-minute minimum accounting charge; verify current
rates and limits before larger campaigns.


## Sustained campaign

`campaign.sbatch` reserves one GG node (144 CPUs) for at most two hours. It
runs eight previously used development tasks, three frozen policies and four
replications: at most 96 Muse Spark 1.3 task attempts. These are full-task policy
comparisons, not exact checkpoint forks. Repeated tasks do not establish fresh
repository generalization or correctness parity.

Agent concurrency ramps through 2, 4, 8 and 16, advancing only after the previous
wave passes payload, session, usage and independent grading infrastructure
checks. Provider/integrity/environment errors halt further scheduling; ordinary
timeouts remain censored outcomes. No model fallback or automatic attempt retry.
Every worker has separate workspace, temporary directories and XDG state.
Original test/config paths are restored in separate grader trees.

Alongside the hosted agents, up to 112 CPU workers extract deduplicated static
Python features and fit a 96-setting linear-ranker grid with archetype-held-out
folds on the 12 **generated development** fixtures. This is a sensitivity study,
not causal utility training; no winning weights are automatically deployed.
Sealed fixtures and upstream implementation patches are excluded.

Prepare `campaign-source/` from a source-only package and stage the output of
`prepare_inputs.py` as `campaign-inputs.tgz`, then submit from `psv/contextfish`:

```bash
sbatch --test-only -A IRI25015 campaign-source/bench/vista/campaign.sbatch
sbatch --parsable -A IRI25015 campaign-source/bench/vista/campaign.sbatch
```

Results, source hashes, all attempt evidence, waves and node resource samples
are saved under `results/campaign-JOBID/`. Active environments and source trees
are node-local and removed at job exit. The queue stops before the next wave if
node-local free space falls below 25 GiB or saved evidence exceeds 8 GiB.
The node is released as soon as useful work finishes; idle CPU is not filled
with repeated tests merely to raise utilization.
