# Repeated support checks during exact evidence reads

Use this test to decide whether Morgan spends avoidable time checking several facts from
the same sources. The gate already deduplicates requested IDs. On the
[baseline reader](https://github.com/lazarevtill/Morgan/blob/f2d8857d41928d60f456461b61afdf7f076c91cc/morgan_brain/memory/evidence.py)
the resolver retains family state but still loads all source events for each fact.

## Scope

Reviewers should hold the lookup contract fixed. Main `f2d8857d41928d60f456461b61afdf7f076c91cc`
uses one snapshot and one resolver for up to 32 requested IDs within a single owner,
project and cutoff. For identical nonempty ordered support tuples, reuse only a successful
state string during that invocation. Keep both lookups for each requested ID, every fact
projection, validation, empty-support source distinction and ambiguous ID refusal.
Do not change the resolver, SQL or other requests.

The real frequency of repeated supports is unknown. The hypothesis concerns batched
facts. Team handoff events and ranked searches are separate workloads.

## Workload

Benchmark engineers should seed one temporary database per split via the write gate.
Use a fixed UTC clock, two owners, overlapping project names and synthetic text only.
Each worker opens the same read-only database. No models or external requests.

- Development uses seed 2633 and 16 facts in four equal groups, each group sharing
  three sources. Confirmation uses seed 6269, fresh bilingual records and eight facts
  grouped as three, three and two with two, three and four sources respectively.
- Use eight histories with three cutoffs around correction, conflict and resolution
  for 24 primary requests. Add six each with unique support sets, partial overlap,
  mixed IDs including empty supports and denied records, and one-fact reads.
- Run eight alternating AB/BA pairs of fresh processes per split. After eight warmups
  measure five passes of the 48 requests in a frozen shuffled order. Time complete
  `MemoryGate.evidence` calls on a reused connection with a monotonic clock.
  Keep checks and instrumentation outside timing.
- Pin one Ryzen AI Max+ 395 CPU per run under WSL2 Ubuntu 24.04 with Python 3.12.3,
  SQLite 3.45.1, sqlite-vec 0.1.9, Pydantic 2.14.4, hash seed 0 and one thread.
  Allow 25 minutes of measured time and 512 MiB of working memory.

## Decision

Reviewers should require practical savings over the existing batch reader. Reject any
difference in ordered records, reasons, attribution, scope, missing IDs or support states.
Check lookup counts separately. Exercise overlapping and reversed supports, malformed
later rows, ambiguity, caller-owned transactions, restart and scoped deletion.

1. Require at least 20% median paired saving in clustered block totals and seven wins
   in eight. Require a positive lower 95% percentile bound over 10,000 bootstrap
   resamples of whole pairs with seed 301. Use exact ratios at inclusive thresholds.
2. Allow at most 10% increase in each control's median block total. Apply the same guard
   to the median block p95 for clustered calls and all calls.
3. Stop if development fails. The confirmation split and separate validation must pass
   the same gates at the exact revisions before acceptance.
