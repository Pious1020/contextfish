# Multi-model conditional utility evaluator — 2026-10-15

The target is Contextfish's evaluator. OpenCode coding models generate real
continuations; their foundation-model weights are not being trained. The
previous completed behavioral model predicts reading choices, not utility.

## Target and experiment

Predict changes in independently graded success and remaining resources for a
proposed original-source bundle relative to inserting nothing. Preserve success,
provider input, provider output (including reasoning), and model-call counts as
separate heads. Do not turn an assumed cache discount into a measured saving.

The first implementation is a regularized linear treatment-effect projection,
with explicit lexical, length, exposure, and structural pair features, plus
model-specific admission effects. It is a learned numerical evaluator, not a
custom neural encoder. No utility fit has completed at the time this plan was
written. The implementation refuses to fit without minimum randomized support.

At the first **candidate-bearing native grep/glob result** in each run, construct
checkpoint-only A/B spans and admissible choices empty, A, B, AB. The joint arm
exists only when within the 1,500-token proxy budget. Randomize uniformly over
the actual admissible set, log every probability and feature vector, and deliver
only the assigned original source. Historical ineligible results are never
reconsidered against later source edits. Search/read/edit/test tools remain
available normally. No-search and unsupported searches remain in the attempt
denominator and applicability report.

Assignment happens within each independently evolving run. These are **not
identical-state checkpoint forks**. Known assignment probabilities support
conditional causal projections; repeated issues do not become independent tasks.

The trainer uses centered treatment features:

`z(s,A) = phi(s,A) - sum_b probability(b|s) * phi(s,b)`.

Their conditional assignment mean is zero. Cross-fitted nuisance means remove
some between-task/model difficulty variation, while ridge regularization bounds
the small fit. Success output is a risk-difference projection, not a calibrated
success probability. Held-out factual prediction error is a diagnostic, not
proof of counterfactual effect accuracy or policy improvement.

## Current remote jobs

Project: `/home1/11613/archishman770/run_ext_mega/contextfish`.

- `1073138`: initial model qualification, stopped after HTTP 429 responses.
  Cat Jam and LongCat passed both control and augmentation coding/audit checks.
  A report exception suppressed the initial automatic throttle stop; fixed and
  regression-tested. Big Pickle, MiMo, and Muse returned 429; not retried.
- `1073147`: qualification of the remaining Nemotron Ultra, Nemotron Lightning,
  Space Bunny, and Step preview models, with the corrected stop guard.
- `1073163`: randomized collection and gated utility fitting, dependent on
  qualification. Supersedes pending job `1073148`, which was cancelled before
  execution. Uses immutable `multimodel-source-v3`; qualification uses v2.

The collection reads only qualified model IDs. It stops if the most recent
qualification reports an unresolved provider failure, or if collection encounters
provider, integrity, or grading infrastructure failure. No paid/model fallback,
hidden retries, or automatic evaluator deployment. Attempts and raw evidence
remain preserved. The job runs independently of the SSH terminal.

## Scope and acceptance

The available source bundle contains **eight reused Python calibration tasks**
across four repositories. Four repetitions per qualified model are planned,
subject to the 100-minute collection guard inside a two-hour Slurm job. At six
qualified models that is up to 192 attempts; this is a ceiling, not a completed
count. Collection is initially serial because prior concurrency hit hosted
provider limits. The 144 local CPU cores cannot speed up hosted inference.

The initial fit needs at least 64 usable randomized outcomes, eight distinct
tasks, two models with at least 16 usable examples each, at least 16 empty-arm
outcomes, and eight each for A, B, AB. More than 5% incomplete outcomes prevents
fitting. These are research plumbing/support gates, not sufficient statistical
power for correctness parity or general context utility. If support is
insufficient, `training.json` records a refusal rather than inventing labels.

Before describing this as a serious general evaluator, collect more distinct
tasks/repositories, retain an untouched issue/repository confirmation set, and
compare actual chosen-policy continuations against ordinary search and strong
deterministic selection. Report all-attempt correctness, total trajectory costs,
local overhead, model-specific effects, and uncertainty. Eight reused issues
cannot establish these claims regardless of replicate count.

## Implementation and verification

- `bench/vista/free_models.lock.json`: nine observed free CLI identifiers.
- `bench/opencode_probe*`: exact provider-boundary intervention and audits for
  Responses and Chat Completions. Unknown cache/reasoning details stay marked
  unknown, even where zero defaults are needed for export reconciliation.
- `bench/vista/multimodel_smoke.py`: actual coding and independent-grader model
  qualification; no utility conclusion from this synthetic fixture.
- `bench/vista/utility_actions.py`: original-source candidates, known-propensity
  randomization, singleton/pair features, and explicit empty option.
- `bench/vista/collect_utility.py`: immutable snapshots, protected independent
  grading, complete/partial usage records, disposable workspaces, bounded disk.
- `bench/vista/train_utility.py`: success/resource effect heads and support gates.

Twenty-four focused checks pass locally. They cover both API formats, payload
identity, source confinement, usage arithmetic/observability, rate-limit stopping
even after reporting exceptions, exact randomization support, exclusion of old
search results, recovery of a known synthetic pair effect, and missing outcomes.
They do not establish gains on real coding agents. NumPy 2.2.6 is a research-only
training dependency, installed by the Slurm collection script.

Next evidence is the qualified-model report, the real randomized dataset, and
the fit/refusal artifact. Broad evaluation remains outstanding.

## Subsequent status check

Job 1073147 passed Nemotron Ultra and Nemotron Lightning, then Space Bunny
returned HTTP 429 `FreeUsageLimitError`. Step was not attempted. Job 1073163
refused collection because the latest qualification had halted. It collected
zero utility examples and performed no fit. Both jobs have finished; no hidden
background collection survived that failure.

Jobs 1073168 (health qualification) and 1073169 (dependent collection) were
submitted next for the four previously passed models only: Cat Jam, LongCat,
Nemotron Ultra, Nemotron Lightning. The error did not identify whether the quota
was shared, so a clean fresh health qualification is required before collection.
No retry of Space Bunny, Big Pickle, MiMo, or Muse was scheduled. The new maximum
is 128 calibration attempts (4 models × 8 reused tasks × 4 repetitions), subject
to the same time, provider-health, completeness and training-support guards.

## Scheduler repair and resumed collection

The repeat health check 1073168 encountered a Cat Jam 429; dependent collection
1073169 again refused to start. This exposed the campaign-wide latch as the
wrong scheduling behavior.

Immutable `multimodel-source-v4` and job **1073180** replace that behavior:

- Qualification successes survive an unrelated model's later failure.
- Each unavailable model gets its own persisted exponential cooldown, with
  `Retry-After` honored when reported. Other healthy models continue.
- Failures on two distinct models within 60 seconds trigger shared-service
  backoff. No requests are issued during the shared cooldown.
- Completed task/model/repetition runs and all failed attempts persist. Resume
  skips completed work and uses distinct attempt directories for retries.
- Atomic state, a campaign lock, and idempotent outcome reconciliation prevent
  overlapping jobs and duplicate completion accounting.
- Cooldown and time-budget exits submit delayed Slurm continuation jobs using
  the same campaign/data directory. No compute node sits idle for a cooldown.
- Availability retries are bounded at three failures per model; automatic
  continuation is bounded at eight jobs/24 hours. Integrity and grader failures
  still halt rather than silently becoming training labels.

Thirty focused checks pass locally. Job 1073180 passed its 29 selected checks
on ARM and passed all eight independent grader preflights before entering the
real-agent collection loop. Utility fitting still requires the same outcome
support/completeness gates and does not deploy a model automatically.

## Post-reconnection audit and source v5

Job 1073180 ran for 49 minutes and recorded ten attempts: one complete run
without an eligible intervention, nine incomplete runs, and zero usable
randomized utility outcomes. All nine incomplete attempts hit the five-minute
wall budget. Several socket resets occurred exactly when our CLI was killed;
those local cancellations were incorrectly treated as model outages. Genuine
Cat Jam HTTP 429/502 responses also occurred. The delayed continuation command
failed; Vista's wrapper requires explicit partition and time arguments before
it reads the batch directives. The campaign stopped, independently of SSH.

Immutable `multimodel-source-v5` repairs the failure paths:

- Slurm continuation supplies explicit partition, account, and time; preserves
  rejection diagnostics; the actual command was validated by `sbatch --test-only`.
- Local timeout cancellation is marked before killing the CLI. The proxy
  distinguishes cancelled/client transport from upstream failure and preserves
  received stream bytes without pretending terminal usage is complete.
- Telemetry audit failure takes precedence over availability errors.
- Each attempt has a 900-second budget and an explicit continuation-policy ID.
  Prior 300-second-budget evidence is retained separately.
- Summary fields distinguish finished trials from fully complete attempts.

Thirty-three focused checks passed locally, including interrupted-stream data
retention and cancellation classification. Job **1073734** is submitted with
one repetition across four previously qualified models and eight reused tasks
(32 planned attempts), following completed neural job 1073730. At last check it
was pending priority. This is a repaired collection pilot, not enough to meet
the 64-outcome fit gate even if every trial is usable. Continuing repetitions
and genuinely new task coverage require a later campaign after this plumbing
and outcome completeness are verified.

The neural representation experiment completed separately; see
`VISTA_TEXT_TRAINING_PLAN.md`. Its best model is numeric-only and predicts
observed next choices. Its offline improvement does not supply missing utility
labels or prove any coding cost improvement.

At the user's request, job 1073734 was moved in place to `gh-dev` after a
test-only `vip` QoS request was rejected as unavailable to this allocation.
Its CPU request, minimum CPUs per node, and task TRES were all reduced to 72
to match a Grace-Hopper node. Development-queue submission was validated; the
job is pending priority and no refreshed actual-job start estimate is available
yet. Source v5's automatic follow-up command still requests `gg`; this queue
change applies to the current job only.

## HTTP-200 provider errors and source v6 restart

Job 1073734 started on `gh-dev` and stopped after 17 minutes with one complete
randomized empty-arm outcome (Nemotron Lightning, Django 11133, independent
grade passed) and one incomplete run (Nemotron Ultra, Requests 1963). The
second patch passed grading, but only 19 of 40 provider requests reported
terminal usage. All 21 remaining responses contained explicit streamed API
errors: upstream 503 overload or 504 idle timeout, despite HTTP status 200.
Prompt, session, tool IDs, observed-usage arithmetic, and intended-payload
audits agreed. The campaign-wide halt came from failing to classify these
streamed provider errors. The missing request billing remains unknown.

Immutable `multimodel-source-v6` addresses that observed failure:

- Recognize structured provider errors inside SSE/JSON response bodies.
- Stop forwarding after two consecutive upstream failures and interrupt the
  retrying CLI, rather than spending the remaining budget on internal retries.
- Explain a missing terminal-usage request only when that exact request has a
  logged explicit provider/transport error. Any unexplained gap still fails.
- Keep prompt, tool, payload, and observed-usage integrity requirements. A
  provider error cannot hide any of those failures. Provider-unavailable runs
  stay incomplete and excluded from utility fitting; missing bills stay unknown.
- Preserve valid prefix usage when an error terminal contains null usage.
- Separate incomplete pre-assignment attempts from missing randomized outcomes
  in the support report. Non-applicable attempts cannot dilute the missingness
  rate among randomized outcomes. All attempt exclusions remain reported.
- Preserve the current supported partition and CPU count in delayed follow-ups.

Forty-one focused local checks passed, including a real subprocess watchdog
check, streamed-error forwarding cutoff, unexplained accounting gaps, and
prompt-integrity protection. All 78 deployment files were hash-verified remotely.
The old campaign, valid control outcome, and failed-run evidence remain intact.
A separate derived provider-health report records the exact 21 error response
hashes and seeds a model-local cooldown for Nemotron Ultra.

Restart job **1073806** is submitted to `gh-dev`, with four repetitions across
the four qualified models and eight reused issues (128 planned attempts,
subject to bounded availability and time guards). Its continuation policy ID
is `post-search-v6-900s-stop2`; the earlier shorter/error-handling policies remain
separate. Last observation: pending priority, estimated 10:47:34 Central on
2026-10-15. Automatic utility fitting still requires at least 64 usable outcomes
plus task/model/action support. Only one usable empty-arm outcome exists from
the prior campaign; no treatment benefit or utility fit is established.
