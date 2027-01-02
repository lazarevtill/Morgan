# Separate revocation from effective time in a restart test

Test maintainers need to distinguish a change in membership from a change in which
records are effective. In [one traced replay][step] the last three-row comparison in
the live revocation test failed after the observed wall clock moved backward 2.481 seconds.
Only revision state and eligible leaf counts and IDs differed. The first failure lacked
a clock trace. Test the fixture without changing the service.

## Choices and controls

Reviewers can trace the current write and read boundaries through
[publication][publish], [the client][client] and [the service][service]. A note without
an explicit effective time begins when the service handles the write. A current read on
an earlier clock can see that record as inactive. A portable read requires live time.

- **A** is main `d046439ec52519357627ae08ec51989b933b0056`. **B** may change only
  [the integration test][fixture]. Give all three requests the same historical effective
  time, 2020-01-01 00:00 UTC. Keep `publish_artifact`, real HTTP, fresh recorded times,
  text, IDs and all existing equality, preview, withheld text and permission assertions.
  Require each initial record to be active with exactly its own eligible leaf.
- Reject relaxing the dictionaries, adding sleeps or retries, replacing all evaluation
  times with a constant or changing production time semantics. No system-clock edits.
  Keep coverage of implicit current publication in [the adjacent tests][related].
- A separate combination with [#208][preview] must retain the same comparisons and
  authorization outcomes. It intentionally reduces discovery requests per preview.

## Paired schedules

Reproduction engineers should first run the exact live test with no wrappers. Then run
the same test with an observer on the real client. Number only direct three-ID evidence
calls in the platform space with no explicit cutoff or portable namespace. There are five.
A schedule optionally passes one documented `as_of` through the normal evidence call.
Never edit returned data, errors, authorization, the service or clocks.

| Panel | Read getting the earlier cutoff | UTC cutoff | Expected first difference on A |
| --- | --- | --- | --- |
| Development | None | Live | None |
| Development | 2, inherited grants | 2026-12-01 00:00 | 2 |
| Development | 5, restarted writer | 2026-12-01 00:00 | 5 |
| Confirmation | 3, refused reload | 2026-12-15 12:00 | 3 |
| Confirmation | 4, repaired roster | 2026-12-15 12:00 | 4 |
| Confirmation | 1, original writer | 2026-12-15 12:00 | 2 |

These schedules isolate the effect of crossing the effective time. They do not reproduce
the duration or frequency of a physical jump. The chosen cutoffs must precede every
implicit write and follow the historical time. Stop on a bracket failure.

## Acceptance

Validation engineers should demand a full pass on live A and every B schedule. For each
injected A schedule require the predicted comparison failure and **only** changes to
`revision_state`, `eligible_leaf_ids` and `eligible_leaf_count`. The earlier read must
have zero active rows and the other comparison three. All prior successful comparisons
must match. Report early exits with their actual checks, without credit for later steps.

Every complete run must include three accepted writes, five three-row observations, four
portable successes, one foreign 403 and four 401 responses across roster changes and
restart. Require 22 total evidence calls for ordinary complete runs and 18 with #208.
Repeat outside the ordinary request counts with a negative control on B. At one
microsecond before the chosen effective time all three records must be inactive and at
the exact time all three active, before and after restart. Freeze the observer and
schedules before running. Keep confirmation separate until both operators pass development.
Any disclosure, dropped assertion, unexpected failure or changed runtime file vetoes B.

Use clean checkouts, fresh loopback services, synthetic agents, disposable storage, no
live models, Ubuntu WSL2 and Python 3.12. One core, 512 MiB RAM, 40 MiB temporary data
and ten minutes per panel per operator. Score exact outcomes only. No estimate of how
often CI or a deployment experiences a time change.

[step]: https://github.com/lazarevtill/Morgan/blob/1f7096fe31ce109fbf888d64bdfeb8d78021e0be/docs/measurements/2027-01-01-structured-records/observer-replay.json
[publish]: ../../../morgan_brain/team_artifacts.py
[client]: ../../../morgan_brain/team_client.py
[service]: ../../../morgan_brain/surfaces/team_memory.py
[fixture]: ../../../tests/integration/test_team_portability_revocation.py
[related]: ../../../tests/integration/test_team_artifact_portability.py
[preview]: https://github.com/lazarevtill/Morgan/pull/208
