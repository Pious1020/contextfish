# Running the post-search feasibility experiment

See [the protocol](POST_SEARCH_PROBE_PLAN.md) and frozen
[task roster](post-search-probe-plan.json). This is an opt-in research harness,
not an installed Contextfish default or a trained evaluator.
The completed pilot's [decision report](../docs/POST_SEARCH_FEASIBILITY_REPORT.md)
recommends against training or deploying this selector on the current evidence.

## What it does

`opencode_probe.py` launches the installed OpenCode 2.0.29 with Muse Spark 1.3.
It sends only the intended task over explicit stdin and sets the actual workspace
as both cwd and PWD. Configuration is written only inside a newly created
disposable workspace; existing workspace configuration is never overwritten.

The installed binary differs from the inspected older source snapshot: native
Muse requests bypass the AI SDK hook. A local OpenCode plugin therefore changes
only this model's base URL to a loopback audit transport. The transport forwards
requests to the fixed original HTTPS endpoint, `opencode.ai/inference/v1`.
Authorization headers are forwarded without being written to evidence. The
original and delivered model payloads and raw SSE response bodies are captured.
Both experiment arms use this same transport and logging.

The control forwards request bodies byte-for-byte. The augmentation arm appends
at most two complete Python function/method spans to the first supported grep or
glob output, under a 1,500-token **cl100k_base proxy** cap including framing.
Muse's actual tokenizer is not available here. The source ranges are drawn only
from returned paths at that moment, selected by a frozen lexical rule. Existing
results and tool-call arguments are preserved. The same historical attachment
is restored in later outgoing requests while its tool result remains visible.
No claims of semantic redundancy or exact runtime dependency analysis are made.

Eight existing Python development tasks are paired across policies, with
alternating arm order, one attempt per arm, and a 240-second process limit.
They are not fresh confirmation tasks and the prefixes are not checkpoint forks.
Unpatched baselines must fail the independent regression grader before attempts.
Agent patches are applied in separate exact-base grader snapshots and original
tests/configuration are restored. No upstream fix history is placed in agent
snapshots. Existing object caches supply sources; no new full clones are needed.
Only new temporary workspaces are removed after their patch/logs are saved.

## Commands

From the repository root, using the project virtual environment:

```sh
.venv/bin/python -m pytest -q tests/test_opencode_probe.py
.venv/bin/python bench/run_post_search_study.py run bench/post-search-probe-plan.json
.venv/bin/python bench/audit_post_search_study.py
.venv/bin/python bench/summarize_post_search_study.py
```

The supplied plan is already frozen. To prepare a different study, use `freeze`
with a new plan filename before collecting outcomes; overwrites are refused.
Run uses preserved outcomes when resuming the same study. It refuses to proceed
past a core identity/payload failure or unrecovered provider failure. Protocol
amendment 1 permits censored task timeouts and one visibly recovered read timeout;
these attempts are retained without a replacement run and lack complete cost.
Use a new output path for a new campaign, never overwrite existing attempts.

The roster's existing local Git caches and historical runtime paths must exist.
Their source commits are verified before trials. The script checks the selector
hash against the plan before execution. No neural network is trained.

## Evidence and interpretation

Default evidence: `runs/post-search-probe/study/`.

- `REPORT.md`, `results.json`, `results.csv`: every attempt, paired totals, actual
  spans, parent-file rereads, and illustrative price sensitivity.
- `audit.json`: independent reconciliation of prompt/session identity, tool IDs,
  provider/session usage, and intended payload changes.
  `pass=false` means not every raw check passed; inspect the status counts and
  `no_integrity_failures`. Two timeout attempts are explicitly censored, including
  one with complete token usage but a verified aborted final tool missing in CLI.
- Each attempt preserves `request.json`, original model requests, delivered
  `wire.jsonl`, provider SSE responses, CLI events, session export, agent patch,
  and independent grading output. These raw local artifacts include task/source
  context and opaque provider state; they are not a publication-ready dataset.
- `baseline/`: unpatched regression and positive-control test evidence.

Provider input includes cached input. Provider output includes reasoning.
OpenCode session export separates both components. The audit checks their
equivalence. CLI `step_finish` events can omit the final text-only call and are
therefore not the authoritative total. Missing terminal usage is unavailable;
core integrity failure, HTTP error, or repeated/unrecovered transport error halts
queued trials. A censored task timeout does not silently discard the task.

Wall time covers invocation and local audit transport but excludes source
preparation and independent grading; Python/tokenizer import startup precedes
that timer. Report these limits rather than calling it production latency.
Raw total tokens, uncached input, output, model calls, and solves must all be
shown. Hypothetical cache/output price weights are sensitivity analyses only.
An OpenCode endpoint reporting zero dollars does not imply zero resources.

A parent-file reread may legitimately obtain missing context. Fewer read calls
can coexist with larger returned ranges and greater total consumption. Neither
reread frequency nor next-read accuracy alone establishes utility. This small
study can reveal feasibility and failure modes; it cannot establish correctness
noninferiority, general learned utility, or a stable savings percentage.
