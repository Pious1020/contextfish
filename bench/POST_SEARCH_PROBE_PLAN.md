# Post-search Contextfish feasibility probe

Status: all 16 attempts complete. See [the results](../docs/POST_SEARCH_FEASIBILITY_REPORT.md).
Execution started 2026-10-14. Research configuration, not a production default.

## Decision and stages

Test whether attaching compact source evidence to the first supported search result
causes Muse Spark 1.3 to finish real coding tasks with less work. Do not train a
model before demonstrating this mechanism.

1. Implement isolated OpenCode invocation with stdin closed, exact prompt/session
   verification, model-request logging, and explicit missing-usage handling.
2. Verify the plugin on a synthetic repository; independently grade its patch.
   Synthetic success is plumbing evidence only.
3. Freeze a deterministic selector and run a small paired full-task feasibility
   study on eight existing development tasks, control versus augmentation. Use
   identical task prompts, source snapshots, limits, and native grading per pair.
   Alternate arm order. Preserve failures and no-search/no-action cases.
4. Summarize correctness, model requests, raw usage components, source reads,
   duration, actual attachments, and telemetry completeness. Decide whether a
   larger fresh-task experiment is warranted. No neural training or deployment.

## Scope and controls

Model: `opencode/muse-spark-1.3-contributor-free`; no model fallback. Initial
wall limit: 240 seconds per task attempt. Stop on model unavailability, integrity
failure, or repeated environment failures. Run one task attempt at a time to
avoid machine-load interference and uncontrolled disk growth.

Both arms use the same logging plugin. The control leaves model inputs unchanged.
The treatment appends at most 1,500 tokens of original source ranges to the first
supported search result; subsequent requests retain that same attachment while
the underlying result remains in history. No mutation of source, prompts, search
arguments, or ordinary search results. Paths must resolve inside the workspace;
symlinks, unsupported languages, parse failures, or insufficient evidence cause
abstention. All contents and hashes are captured at selection time.

This first selector uses Python AST-aligned spans and lexical query matches.
Structural expansion and learned pair terms are deferred. The two-arm probe
tests the intervention mechanism, not the added value of structural combinations.
Do not alter selection constants in response to outcome results.

The initial implementation planned AI SDK hooks. Plumbing tests established that
the installed native Muse provider bypasses those hooks. Both arms therefore use
the same workspace-only plugin and loopback transport, forwarding to the original
fixed HTTPS provider endpoint. Capture original request bytes, delivered payloads,
and raw provider responses. Authorization is forwarded without being logged.
Preserve provider usage field meanings rather than assuming Codex conventions.

## Repositories and grading

Use exact historical source commits and existing independent native graders.
Existing development tasks are intentionally reused for feasibility; this is not
fresh held-out confirmation. Freeze the exact eight-task roster before attempts.
Use fresh source snapshots with one base commit and no upstream refs, then apply
agent changes in separate fresh grader trees and restore protected tests/config.
Snapshots contain no upstream solution history. Reuse repository object caches
and remove only newly created disposable workspaces after evidence capture.

This is a paired task-level policy comparison, not exact checkpoint replay.
Search queries and prefixes can diverge between arms. Record that divergence.
Tasks without supported searches remain in policy totals and are no-action cases.

## Analysis and decision

Report every attempted task. Missing usage is unavailable, never zero. Retain raw
components; do not add reasoning/cache fields unless their accounting relation
is established. Report provider-request and main-agent-call counts separately
from read-tool counts; one read may share a model call with other tools.

Do not treat a reread as automatic failure: it may obtain surrounding context.
Inspect exact-range repeats separately. Lower calls alone may reflect premature
failure, so always show independent correctness alongside all-attempt costs.

Eight task pairs can expose substantial failures and plausible avoided work.
They cannot establish correctness noninferiority or a stable percentage saving.
Proceed to fresh-task study only if real attachments produce useful behavioral
change and complete accounting suggests a worthwhile opportunity. A null result
rejects this particular configuration, not every evaluator or intervention.

## Amendment 1: retain censored task outcomes

After the first pair and the Requests 1963 augmentation attempt, the latter hit
the unchanged 240-second wall limit. Its captured patch passed independent
grading, but the final provider call had no terminal usage. The initial queue
correctly stopped for audit. Prompt/session identity, payload changes, observed
usage arithmetic, and model identity passed. Further inspection found one
upstream read timeout on request 14, followed by successful complete responses
on later requests; the final request was also interrupted at the wall limit.

Continue the frozen roster without rerunning this attempt. Ordinary task wall
timeouts are retained as censored outcomes and do not alone stop subsequent
tasks. One recovered upstream read timeout is also retained with censored costs.
HTTP errors, repeated or unrecovered transport failures, and core identity/payload
failures still stop the queue. Recovery must be visible in subsequent complete
response records before the queue resumes.
Separate complete token totals from observed partial lower bounds. Complete
paired-cost summaries exclude incomplete pairs with explicit counts; correctness,
call counts, and wall-time tables retain them. Do not claim a complete all-task
cost comparison or invent an upper bound from the largest observed call.

The selector, roster, budgets, arm order, and grading remain unchanged. This is
an explicit post-start protocol correction and must accompany reported results.

## Final operational notes

The pytest augmentation hit the same wall limit after the final provider response
completed. Full provider/session usage agrees, but session export retains one
final tool as aborted while CLI never emits it. Its ID is verified against that
final provider response; this is censored tool telemetry, not an unexplained
identity mismatch. The independent audit preserves the raw failed equality check
and records the narrow cancellation explanation separately.

A cleanup race interrupted the queue after Django 11001 augmentation. That saved
outcome was not rerun. Process-local Git automatic maintenance was disabled for
subsequent disposable snapshots; the selector and model policy were unchanged.
Requests 1963 and Django 11001 resumed in different temporary directories, so
their first request environment text differs across arms. The other six initial
requests match after excluding the session-specific prompt-cache key.

This deliberately smaller two-arm feasibility gate does not implement the full
proposed 120-continuation, three-arm checkpoint study. No strong teacher arm,
one-hop structural bundler, exact checkpoint forks, or utility training was run.
