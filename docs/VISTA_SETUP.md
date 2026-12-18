# Vista deployment verified

Remote project: `/home1/11613/archishman770/psv/contextfish`.
Connection uses the user's SSH multiplexed session to Vista. All persistent
project tools, source revisions, and results are under this project directory.
Active virtual environments, writable agent state and workspaces use a compute
node's temporary storage and are cleaned after the job.

Job **1072914** completed successfully under allocation **IRI25015**, partition
`gg`, on a 144-core Linux ARM compute node. Slurm reports 34 seconds elapsed;
the Python setup and smoke work took 23.4 seconds. TACC minimum accounting time
still applies. No compute job remains running from this setup.

- OpenCode **2.0.29** downloaded from its official platform NPM package, checked
  against pinned SHA-512 integrity, and installed at
  `tools/opencode-2.0.29-linux-arm64/opencode`.
- **16 contract/installer checks passed on the compute node**.
- **Two isolated synthetic Muse Spark 1.3 agents ran concurrently**, one control
  and one augmented. Both exited normally and passed the independent original
  tests. Each used five provider requests with complete usage.
- Both independent payload/session/usage audits passed. Only augmentation
  received a source attachment. No local authentication files were transferred.

Evidence: `results/setup-1072914/` on Vista. A local copy of the
[summary](../runs/vista/setup-1072914.json) and
[deployment metadata](../runs/vista/deployment.json) is retained under `runs/`.

Earlier setup jobs **1072909** and **1072912** failed before provider requests:
the first exposed a version-banner parsing mistake, the second a temporary
binary/directory name collision. Both were corrected, and earlier source bundles
and failure logs remain preserved. TACC accounting accepts uppercase `IRI25015`;
the lowercase Slurm association name fails the site's preflight check.

These are deployment results, **not context-efficiency evidence**. No neural
model was trained and no larger research campaign was launched. The next useful
step is a fresh-task selector comparison with isolated workers and a separate
global Muse concurrency/rate limit. The existing eight-task study still has
Mac-specific task/cache/runtime paths that need porting before remote reuse.

See [setup scripts and usage](../bench/vista/README.md).
