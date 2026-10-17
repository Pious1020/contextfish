# Operational timing audit

This report reconstructs task-worker intervals from the registered dispatcher JSONL logs. It uses only plans, status/attempt summary metadata, dispatcher source, and compaction timestamps; it does not inspect result records or patches.

Dispatcher rows record monotonic elapsed time rounded to milliseconds, then a UTC observation timestamp after the task future completes. The actual finish-to-observation delay is not measured, so concurrency upper bounds are conditional on the lag scenarios below. Timestamps are printed to whole seconds to avoid false precision.

## Campaign checks

- Registered attempts: 175 (ceiling 180).
- Attempt summaries: 175 known; exact total: True; tasks with unknown summary: 0.
- Known attempts within ceiling: True; planned-limit check: True.
- Launch cutoff: 2026-10-14T07:20:00Z; see phase start classifications for timer-bounded evidence.
- Combined nominal worker peak: 5 (limit 4; nominal_peak_exceeds_limit_but_actual_peak_is_unresolved_by_timer_bounds).
- The reconstructed nominal >4 spans occur in 25 short handoff windows; longest is 18.27 ms. These are point estimates, not evidence of a sustained fifth worker.
- The tested-lag conservative peak floor is 4; the logs do not prove a strict <=4 maximum because finish-to-observation lag has no measured upper bound.
- Phase-A/B finished-worker coverage: 29/29 registered task IDs.

Combined lag sensitivity:
- Lag cap 0.1s: minimum consistent peak 4; maximum possible 5 (within 4 under this assumption: False).
- Lag cap 1s: minimum consistent peak 4; maximum possible 6 (within 4 under this assumption: False).
- Lag cap 5s: minimum consistent peak 4; maximum possible 6 (within 4 under this assumption: False).
- Lag cap 30s: minimum consistent peak 4; maximum possible 7 (within 4 under this assumption: False).

Per-dispatcher worker defaults/ranges are extracted from source and the Phase-C registered command where available:
These are per-dispatcher settings. Separate repository dispatchers can overlap, so their individual caps do not by themselves establish a global cap.
- phase-a: default 4, allowed range [1, 4], registered max None, planned invocation None.
- phase-b: default 2, allowed range [1, 4], registered max None, planned invocation None.
- phase-c-replication-v3: default 4, allowed range [1, 4], registered max 4, planned invocation 4.
Controller-reported invocations (not independently retained argv): A SymPy and Django used one worker each, Phase B used two, and Phase C used four. The Sphinx A worker count is unavailable; its source default is not proof of the invocation setting.

## Worker timing by phase

Nominal concurrency treats each UTC observation timestamp as process finish. The sensitivity rows widen possible intervals by the stated maximum observation lag; they are conditional scenarios, not a strict bound from the log format.

| Phase | Finished task rows | Nominal peak | Lag cap | Minimum consistent peak | Maximum possible peak |
|---|---:|---:|---:|---:|---:|
| phase-a | 29 | 5 | 0.1s | 4 | 5 |
| phase-a | 29 | 5 | 1s | 4 | 5 |
| phase-a | 29 | 5 | 5s | 4 | 5 |
| phase-a | 29 | 5 | 30s | 4 | 6 |
| phase-b | 29 | 3 | 0.1s | 2 | 3 |
| phase-b | 29 | 3 | 1s | 2 | 3 |
| phase-b | 29 | 3 | 5s | 2 | 3 |
| phase-b | 29 | 3 | 30s | 2 | 4 |
| phase-c-replication-v3 | 10 | 5 | 0.1s | 4 | 5 |
| phase-c-replication-v3 | 10 | 5 | 1s | 4 | 6 |
| phase-c-replication-v3 | 10 | 5 | 5s | 4 | 6 |
| phase-c-replication-v3 | 10 | 5 | 30s | 4 | 6 |

Combined sensitivity is reported in the JSON alongside this table. Each task interval includes runner/setup/test time, so it is an envelope for coding-agent work.

## Phase C ordering

- Lag cap 0.1s: proven_after_all_phase_a_b_observed_finishes_under_lag_cap.
- Lag cap 1.0s: proven_after_all_phase_a_b_observed_finishes_under_lag_cap.
- Lag cap 5.0s: proven_after_all_phase_a_b_observed_finishes_under_lag_cap.
- Lag cap 30.0s: ordering_indeterminate_from_available_timer_bounds.

## Concurrent dispatch streams and shared load

The following pairwise overlaps cross separately registered dispatch logs. Positive overlap under a 5-second maximum observation-lag assumption rules out handoff-only overlap for those task pairs, but remains conditional because logger delay is not measured.

| Dispatch logs | Nominal overlapping task pairs | Positive pairs under 5s cap | Longest positive overlap under 5s cap |
|---|---:|---:|---:|
| phase-a-plan-django.dispatch.jsonl + phase-a-plan-sphinx.dispatch.jsonl | 2 | 2 | 309.5s |
| phase-a-plan-django.dispatch.jsonl + phase-a-plan-sympy.dispatch.jsonl | 18 | 18 | 383.9s |
| phase-a-plan-django.dispatch.jsonl + phase-b-plan.dispatch.jsonl | 43 | 42 | 303.8s |
| phase-a-plan-ready03.dispatch.jsonl + phase-a-plan-sphinx.dispatch.jsonl | 3 | 3 | 149.3s |
| phase-a-plan-sphinx.dispatch.jsonl + phase-a-plan-sympy.dispatch.jsonl | 11 | 10 | 427.9s |
| phase-a-plan-sympy.dispatch.jsonl + phase-b-plan.dispatch.jsonl | 45 | 45 | 401.2s |

These intersections show extended cross-stream work periods, including A Django/SymPy/Sphinx and A/B overlap. They indicate concurrent load exposure, not by themselves a fifth active worker. All point-estimate >4 spans are short handoff clusters; the longest is under 20 ms. Phase C's controller-reported four-worker executor also bounds its own pool at four, making its nominal fifth interval a timer artifact.

## Compaction and I/O

Compaction operations: 29; nominally overlapping at least one task-worker envelope: 29 (archive intervals: 29, prune intervals: 28). Compaction is reported as an I/O caveat and is not counted as a coding worker.

## Evidence gaps

- No plan/log consistency issues were detected.
