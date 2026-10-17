# Coding benchmark preregistration worksheet

Complete and freeze this document and the task manifest before running any
agent arm. Keep test patches, reference patches, fix commits, and labels outside
the agent checkout and runner input.

## Dataset and infrastructure

- Dataset name, revision, and source URL:
- Frozen manifest SHA-256:
- Container image digest and Docker version:
- Coding runner, exact CLI version, model, reasoning setting, and tool policy:
- Tokenizer profile and exact pack budget:
- Wall-time, provider-token, and turn limits, with enforcement method for each:
- Configured input, cached-input, and output prices, or `not reported`:
- Date, machine, operating system, and Python/Git versions:

## Eligibility criteria

Write the criteria before selecting instances. Include supported Python version,
reproduction status, base-commit availability, independent test command, and
how environment failures are handled. Do not replace failures after seeing an
arm's output.

## Frozen task roster

| Task ID | Repository | Base commit | Split | Reproduced baseline failure | Test command | Environment image |
|---|---|---|---|---|---|---|
| | | | | | | |

Freeze the roster and record its manifest hash. Keep development and held-out
repositories separate. Record excluded candidates and the preregistered reason.

## Arms and attempt order

Use ordinary, greedy, and beam with the same runner, model, prompt scaffold,
search tools, and ceilings. Run three attempts per held-out task for the pilot.
Rotate order using the deterministic rule implemented by Contextfish and keep
every failure in the result set.

## Outcomes

Primary correctness outcome and exact independent grader:

Primary resource outcome (all calls, including cached input):

Secondary outcomes: model cost, wall time, test regressions, patch validity,
selector/index time, and pack token counts.

State how task-level pairing and uncertainty intervals will be calculated.
Thirty tasks are a pilot, not population-level proof.

