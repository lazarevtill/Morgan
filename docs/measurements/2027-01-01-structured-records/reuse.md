# Can one resolution avoid reading the same parent text twice?

SDK reviewers can use this extension to test D against [main][a].
[C][c] passed the development, service and 73 compatibility controls.
It still failed the [cost gate](protocol.md#cost-limits-and-controls).
At 32 records the median increase in mean CPU was 13.52% and 282 µs on
[CPU 4](C-4.json) and 12.60% and 239 µs on [CPU 9](C-9.json). Reject
C. Leave its confirmation unopened. A failed evidence comparison on
C after restart prompted a separate cutoff and lifecycle investigation.

## Bounded reuse

Maintainers can review D as a change to the lifetime of parsed edges.
Keep C's unique-field reader. During discovery retain references to
successfully decoded, built-in parent strings of at most 16,000 characters.
Use these only for the same ID with exactly equal text in the final response
of this resolution. Leave the root check alone. Always make the same final
authorized read, use its current metadata, and perform both verifications of
the full bundle. Do not trust a digest in place of comparing the strings.

This can retain at most 31 strings per call. With four bytes per character,
the maximum character data is 1,984,000 bytes plus object overhead. Do not
retain a client, row, grant or parse result across calls. Never reuse a
failed parse. Re-evaluate a change, disappearance or conversion to plain
text as before. Include tests for altered edges, identical edges with new
text, an invalid revision, missing rows, equal text in separate objects
and changed revision status. A restore can change a graph between reads.

## Controls for the final decision

Independent operators must retain every [original check](protocol.md)
and [compatibility gate](single-pass.md). Test identical objects with the
unchanged cost driver. Also run [a second driver](distinct.py.txt) using a
separately allocated equal string in each final response. Generate these
before starting the timer. Require the [same inputs](distinct-inputs.json),
preview digests and requests. Only the driver hash may differ.

Both workloads must pass the original mean and p95 CPU thresholds on
both logical CPUs. Serialize timing. Keep the same pairs, warmups, sample
counts, scoring, budgets and stop conditions. Independent validation must
confirm the development comparisons before opening confirmation.
Check the [shallow preview change][preview] separately for functional
compatibility. Do not merge a candidate with a reproduced lifecycle
regression. Retain the unsuccessful measurements in every outcome.

[a]: https://github.com/lazarevtill/Morgan/tree/d046439ec52519357627ae08ec51989b933b0056
[c]: https://github.com/lazarevtill/Morgan/tree/f8b210cd5ca44340ebca2d423a1f2296946f5664
[preview]: https://github.com/lazarevtill/Morgan/pull/208
