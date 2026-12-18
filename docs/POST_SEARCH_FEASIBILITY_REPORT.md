# Muse Spark post-search feasibility: completed decision report

**Decision: do not train or deploy this selector yet.** We implemented the
post-search delivery mechanism and ran 16 real OpenCode attempts on eight coding
tasks. The frozen lexical selector did not improve aggregate resource use. This
rejects advancing this configuration on the present evidence; it does not settle
whether better selection or a different intervention can help.

## What was executed

The [protocol](../bench/POST_SEARCH_PROBE_PLAN.md) sequenced instrumentation,
synthetic verification, a frozen real-task comparison, and independent audit.
Installed OpenCode 2.0.29 used
`opencode/muse-spark-1.3-contributor-free` throughout, with no fallback model.

Control forwarded ordinary model inputs unchanged. Treatment attached up to two
complete Python function/method spans, with original paths and line numbers, to
the first supported `grep`/`glob` result. A frozen lexical rule selected only
from returned paths. Framing and source together fit a 1,500-token cl100k_base
proxy cap; Muse's actual tokenizer was not verified. Seven of eight treatment
attempts received attachments. Ordinary search, edits, and tests remained enabled.

We reused eight development tasks across more-itertools, Requests, pytest, and
Django, with one attempt per arm and a 240-second limit. Unpatched source failed
each independent regression grader. Captured patches were then applied to fresh
base snapshots and graded with original protected tests/configuration restored.
Both timeout attempts retained their patches and grades.

This was a deliberately smaller **two-arm feasibility gate**, not the proposed
120-continuation study. There was no strong teacher arm, one-hop structural
bundler, exact checkpoint replay, passive-data campaign, or neural training.
Task prompts and source snapshots were matched, but stochastic prefixes could
diverge. Two interrupted pairs resumed in different temporary directories; six
of eight first requests match after removing only the prompt-cache key.

## Results

| All eight task pairs | Control | Augmentation |
|---|---:|---:|
| Independently passing captured patches | 8/8 | 8/8 |
| Agent completed within limit | 8/8 | 6/8 |
| Attempted provider requests | 135 | 159 |
| CLI-reported read calls | 51 | 56 |
| Agent wall time, summed | 743.8 s | 1,039.0 s |

That is **17.8% more provider requests** and **39.7% more agent time**.
Passing patches from unfinished agents do not establish equal operational success.
The sample cannot establish correctness noninferiority.

One augmentation attempt, Requests 1963, lacks complete terminal usage. It remains
in correctness, request-count, and time totals; its pair is excluded from complete
token comparisons. Its observed partial usage is preserved, never treated as zero.

| Seven pairs with complete token usage | Control | Augmentation | Change |
|---|---:|---:|---:|
| Raw total tokens | 4,732,159 | 8,293,413 | +75.3% |
| Uncached input | 718,654 | 808,469 | +12.5% |
| Cached input | 3,976,259 | 7,441,597 | +87.2% |
| Output, including reasoning | 37,246 | 43,347 | +16.4% |

These are resource counts, not Muse dollar charges. Illustrative cost weights
tested in the detailed report all favor control on these seven pairs, including
when cached input is free. There is no complete all-eight-pair cost estimate.

The pytest treatment is a major outlier: 50 requests versus 25, and a timeout.
As a **post-hoc diagnostic**, excluding pytest from the complete-token subset
leaves six pairs with 32.6% more raw tokens but 11.2% less uncached input. The
resulting economics depend on cache/output pricing; the outlier must not be
silently removed from the main result.

## What we learned

There is an encouraging individual case: Django 11179 used 11 requests versus
15 and 306,551 raw tokens versus 465,826 after attachment. It nevertheless took
52.1 seconds versus 46.1. One stochastic pair cannot establish a repeatable gain.

Django 11133's treatment was also cheaper, but **never attached anything**. Its
apparent improvement cannot be attributed to source delivery. This illustrates
why exact checkpoint forks and repeated continuations matter.

The selector still makes poor evidence decisions. Requests 1963 first searched
tests, and received two tiny test bodies rather than the implementation.
More-itertools used fewer read calls with augmentation, yet consumed much more
input. Counting reads alone misses changes in read range and later behavior.
Several attached parent files were read again; those reads can legitimately seek
surrounding evidence and are not automatically failures of compliance.

Measured selection operations took roughly 10–56 ms. This excludes Python and
tokenizer import startup and does not establish full production preparation cost.
Cheap scoring did not compensate for more downstream model work in this pilot.

## Integrity and operational corrections

The installed native Muse provider bypassed the initially planned AI SDK hook.
A workspace-only plugin therefore routed both arms through the same loopback
audit transport to the original HTTPS provider. Original request bytes, delivered
payloads, and provider SSE responses were preserved. Authorization was forwarded
without logging headers. Prompt contamination found in older smoke artifacts was
avoided by explicitly supplying only the task over stdin.

The final independent audit records **14 complete attempts, two censored attempts,
and zero unexplained integrity failures**. Raw all-checks `pass` remains false;
this is not an assertion of perfect telemetry. Requests 1963 augmentation had
one recovered upstream read timeout, then reached the wall limit with incomplete
usage. Pytest augmentation had complete provider/session usage, but its export
retained a final aborted tool missing from CLI events. That exact call ID appears
in the final provider response, reconciling the narrow cancellation discrepancy.

The initial queue stopped for the Requests timeout. Protocol amendment 1 allowed
retaining censored timeouts and one visibly recovered transport timeout; that
outcome was not rerun. A later disposable-directory cleanup race interrupted the
queue after Django 11001 augmentation; its saved outcome was also not rerun.
Process-local Git maintenance was disabled before resuming. Selector hash,
roster, limits, and grading stayed fixed. These are exploratory results with an
explicit post-start amendment, not pristine preregistered confirmation.

Provider input includes cached input; provider output includes reasoning.
OpenCode exports separate those components. The audit reconciles them without
double counting. CLI step-finish events alone omit some final-call usage.
Agent time includes logging/transport, but excludes source setup, grading, and
pre-import startup. Source snapshots were isolated, not OS-sandboxed. Recorded
task-created temporary test copies were cleaned after evidence capture.

## Next decision

Keep the instrumentation and independent grading. Do not collect hundreds of
passive runs or fit a neural bundle evaluator on this evidence. The main missing
test is still **whether a better checkpoint-admissible selection causes useful
work to disappear**. This weak lexical selector is not an oracle headroom bound.

If pursuing the idea further, the next bounded experiment should compare
unmodified output, this lexical baseline, and a stronger selector from the same
observable search checkpoint, with repeated continuations and fresh tasks.
Demonstrate eliminated work and net cost before training a student. The present
study does not justify scaling directly to 120 continuations, claiming structural
pair value, shipping a wrapper, or abandoning all context optimization.

## Artifacts and reproduction

- [Runnable instructions](../bench/POST_SEARCH_PROBE_README.md)
- [Frozen roster and selector hash](../bench/post-search-probe-plan.json)
- [Per-task results and price sensitivity](../runs/post-search-probe/study/REPORT.md)
- [Machine-readable outcomes](../runs/post-search-probe/study/results.json)
- [Independent audit](../runs/post-search-probe/study/audit.json)

Nine probe contract tests pass, including payload scope, historical attachment
persistence, path containment, token framing, transport/auth handling, provider
recovery rules, and verification of aborted terminal tools. All 16 real attempts
were independently audited. Raw evidence is local under the ignored `runs/`
directory and is not a publication-ready dataset.
