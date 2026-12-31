# Follow-up on the per-event guard lookup

Use this addendum to distinguish the second experiment from the [original protocol](protocol.md).
It gives reviewers a separate ablation and fresh synthetic IDs before any C implementation or
measurements. The same fixture grammar limits conclusions to these workloads.

## Candidate and alternatives

The query currently looks up every candidate by primary key again to test its origin.
Maintainers can eliminate this lookup by carrying the guard flag through the materialized
eligible rows. C1 starts from B. Filter only in the final selection. Even a procedural child
must still suppress its parent. Retain missing-column handling and SQLite NULL behavior.
If C1 fails development, C2 may additionally skip expanding literal empty parent arrays.
Reject changes to invalid JSON handling, scope, validity, eligibility, or any returned metadata.
Use the original SQL as the main control and B alone as the simpler alternative.

## Selection and confirmation

Benchmark engineers should freeze this panel before viewing the new holdout. Use
`scoped_recall.py` at `6fbb065b3708fefb4e7a8161c6d58310f2c8c547` with just the split
definitions changed to development (2,048 events, four projects, seed 431), held-out
(8,192 events, eight projects, seed 2213) and single (8,192 events, one project, seed 2213).
Keep the 32 queries, eight warmups, seven alternating pairs and paired bootstrap. Run only
development for selection. Use raw panel statistics in place of the A-specific timing gate.

- On development require at least 20% median paired savings against main and 5% against B,
  winning at least six of seven pairs in each comparison. For C2 require the additional
  5% and six wins against C1 as well. Stop if neither clears development.
- Confirm only the selected candidate. The primary is single-project, where every row in
  scope needs the guard check. Repeat both main and B thresholds and require both paired
  lower bounds above zero. Also require positive held-out named-project savings versus main
  and at most 10% loss on any median block time or median block p95 against either control.
  Test the full scope and lifecycle gates, including legacy schemas and procedural children.
- A fresh independent run on the exact revision is required. Treat SciFact as supporting
  evidence only. Record resource differences and apply the same security veto as before.
