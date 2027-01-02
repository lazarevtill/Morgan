# Can a reader distinguish historical fact records?

CLI maintainers can use this test to decide whether to show the fact interval and
successor that [exact reads](../../MEMORY_GUARANTEES.md#exact-evidence-contract)
already return. At `f2d8857d41928d60f456461b61afdf7f076c91cc`, an open fact, a closed
fact and a scheduled replacement all print the same line. A support warning describes
source revisions independently of the fact's validity. Using `--json` is the existing
workaround and remains the reference for machine clients.

## Cases and threshold

Reviewers can run [observe.py](observe.py) from a checkout with development dependencies.
The script creates three temporary stores, writes through the gate with embeddings off
and reopens each store for each exact read. It requests only `f`. All cases start on
2026-01-01 UTC. The second case ends one day later. The third schedules `g` for that
same boundary. Each array contains the implicit query time, then one microsecond before,
exactly at and one microsecond after the boundary. The support event stays current.

```bash
PYTHONPATH=$PWD python -B docs/measurements/2026-12-31-evidence-display/observe.py
```

Require 12 distinct outputs from 12 cases. Any collision hides an actual difference.
All 12 must show the exact start. Eight must show the end and four must show the quoted
successor ID. Show the nine explicit query times and no invented default time. A
successor can be scheduled. Do not infer activity, fetch the successor or print its
content. Require unchanged missing IDs, ordering, support and revision warnings, JSON,
MCP, and event-only text without an explicit query time. No new database or model calls.

## Independent check and limits

Maintainers should check these invariants on a separate set of synthetic histories
through the CLI. The validator froze its fixture before the change at SHA-256
`c2a6221105559707cfe495c93c72d30e11242ac1e175680ebc190798abb29a5c`.
Check temporal fields, scoped reads, warnings and read-only operation. Positive support
labels and the list of source IDs remain in JSON. Showing those extra fields is outside
this test. Require no regression in the independent cases.

The cases are deterministic. Count exact matches and UTF-8 output bytes. Population
uncertainty, reader comprehension, answer quality and speed cannot be inferred from them.
