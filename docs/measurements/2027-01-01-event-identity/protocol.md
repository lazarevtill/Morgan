# Event time through the repeated hour

SDK maintainers can use this plan to test whether an immutable event means
the same instant on insert, validation and replay. Run it before changing
the product. The baseline is Morgan `9226100f5596468749b3f58f12690eca59c704ae`.

[Python's equality rules][eq] ignore `fold` when two datetimes share a
timezone object. [PEP 495][pep] also specifies a special case for equality
across zones when the offset depends on the fold. Morgan stores an ISO
offset and reads back a fixed offset. A repeated local time with a named
zone could therefore conflict with its own persisted representation,
while two different instants could pass the model's time alias check.

## Frozen inputs

Benchmark engineers should use CPython 3.12.3 on Linux, system tzdata
2026f, Pydantic 2.14.4, SQLite 3.45.1 and sqlite-vec 0.1.9. The UTC
pairs below are independent labels for the two folds. Stop on any
difference from the zone database. Cross each pair with microseconds
0, 1 and 999999. Each panel has twelve distinct instants.

| Panel | Zone | Local wall time | UTC at fold 0 | UTC at fold 1 |
| --- | --- | --- | --- | --- |
| Dev | America/New_York | 2024-11-03 01:30 | 2024-11-03 05:30 | 2024-11-03 06:30 |
| Dev | America/New_York | 2025-11-02 01:30 | 2025-11-02 05:30 | 2025-11-02 06:30 |
| Held | Australia/Lord_Howe | 2023-04-02 01:45 | 2023-04-01 14:45 | 2023-04-01 15:15 |
| Held | Australia/Lord_Howe | 2024-04-07 01:30 | 2024-04-06 14:30 | 2024-04-06 15:00 |

## Comparisons and decision

Reviewers should count deterministic identities. Different representations
are paired checks of one instant. A is unchanged Morgan. B uses the same
build with a caller converting each aware datetime to its own ISO string
before validation. C compares event instants without rewriting inputs.
Implement only corrections with a reproduced failure in A. Report B ties.

- Pair the named datetime with a fresh zone object, UTC, fixed offset and
  ISO string in both orders of `created_at` and `effective_at`. Require
  96 agreements. Compare opposite folds in both directions and perturb
  the UTC instant by ±1 µs in both field orders. Require all 60 conflicts.
- Retry immediately and seven days later with and without reopening, in
  four file-backed fixtures. Store a root and a correction to a separate
  earlier parent per instant via `MemoryGate`. The original plus the four
  equivalent forms must return the same ID in 480 trials. The other fold
  and ±1 µs must give `EventIdentityConflict` on `created_at` in 288 trials.
- Preserve ISO text, recorded time, lineage and attribution. Require zero
  writes or embeddings per retry. Check activation at the correction,
  scope, changed content, chronology and atomic turn refusal. Include
  ordinary, omitted, legacy and naive times, spring gaps with a supplied
  offset and extreme dates. Preserve the current civil-time policy.
- Freeze C before opening confirmation. Require every oracle and unchanged
  controls on both panels and in a separate checkout. Any scope or
  integrity regression stops the proposal.

Use one CPU, hash seed zero, local synthetic data and a fake embedder.
Cap each execution at four minutes, 512 MiB RAM and 20 MiB scratch.
No models or providers. This measures correctness only. Scheduling,
frequency in production and zone database changes remain untested.

[eq]: https://docs.python.org/3.12/library/datetime.html#datetime-objects
[pep]: https://peps.python.org/pep-0495/#aware-datetime-equality-comparison
