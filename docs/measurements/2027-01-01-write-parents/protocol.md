# Does parent validation need a read query plan?

This study helps storage maintainers decide whether to delay resolver setup
until an actual ranked or family read. In [main][base], a stored event is
validated before preparing a write and again in its write transaction.
Each resolver constructor registers `morgan_effective_us` on the [SQLite
connection][sqlite] and reads the schema. Parent validation itself uses
only the episodic store, the incoming event and scoped parent rows.

Keep every validation, timestamp, clock call, lock and generation check.
The [recall clock study][clock] tried changing registration across resolver
lifetimes. Here the question is narrower. Can a writer avoid SQL setup it
never uses, while a reader still initializes its own resolver once?

## Development before a product change

Benchmark engineers should compare unchanged Morgan with an isolated,
benchmark-only write validator retaining the implementation of
`RevisionResolver.validate_parents`, `instant(at)` and the episodic store.
Fail on any other method use in the replacement. Keep the ordinary evidence
reader. Include one diagnostic that retains registration but omits only
the schema read. Check setup counts outside timing. In order, expect one
setup for replay, two for a fresh event, four for a new atomic pair and
two for a correction, exclusive of any separate evidence work.

Use deterministic synthetic, file-backed SQLite. Freeze inputs and ordered
outcomes including IDs, history, attribution, timestamps, revision links
and searchable index digests. Use the [atomic-turn generator][fixture] as
a reference for two owners and four shared project names. Populate 512
existing events with seed 37057. Use a fixed aware clock for timing, then
verify a distinct advancing clock outside timing. Begin each measured arm
with a fresh, independent clone of the same checkpointed starting state.

## Measurements and thresholds

Engineers should keep ingestion, retrieval and attribution separate. Time
only the complete gate operation with process CPU and wall timers. Preserve
the clock and setup work inside the gate. Exclude generating the fixture,
the caller's preparation and checking the result. Use 64 new stores, 64
exact replays, 64 atomic chat turns and 16 single-parent corrections per
block, after eight warmups per workload. Half the turns should revalidate
four records of evidence. Compare keyword-only and a 16-wide fake embedder
separately. Keep the same input and order within each matched block.

Label current A, no schema read P and neither setup S. Run eight fresh-process
triples in APS, SPA, PSA, ASP, SAP, PAS, APS, SPA order on CPU 4. Keep all
calls. Use the median paired block saving `1 - S/A` for total process CPU.
Report nearest-rank p50, p95 and p99 and paired 95% percentile intervals
from 10,000 resamples of whole blocks (seed 301), plus elapsed time. For
the diagnostic P report the same data and no independent promotion decision.

Require one of the following on the **keyword** workload to justify a product
trial. Apply the win and uncertainty gates on each qualifying cell. These
margins exceed the 20% product target because the screen is only a proxy.

1. At least 25% on both fresh single events and atomic turns.
2. At least 30% and 20 microseconds per call on exact event replays.
   This can justify a replay claim alone.

Require at least seven of eight wins and a positive lower bound. Veto
increases over 10% in median block CPU total or block p95 on **any** cell,
including vector and correction controls. Reject mismatched outcomes or
control failures. Do not promote isolated constructor timings. If both
paths qualify, carry both into confirmation.

## Confirmation requirements

Maintainers should design a separate, pinned comparison only if S qualifies.
The smallest proposal would delay SQL setup until the resolver first needs
its schema. Keep every parent and generation check and the order of injected
clock calls. No connection-wide cache or API change. Cover legacy and read-only
schemas, family and ranked reads, consolidation ordering, lookup misses, active
cursors, rejection order and rollback. Confirm corrections across embedding and
the existing forget controls. A behavioral regression stops the change.

Repeat the original cells on an actual product revision, then 1,024 events
with untouched seed 61987 and changed lengths and scripts. Add 32- and
4,096-event controls and read controls before promotion. Require at least
20% whole-call CPU saving on each previously qualifying operation on both
panels, seven wins and a positive lower bound. Apply the same regression
veto to every control. Repeat independently on CPUs 4 and 9. No inference
latency or broad concurrent throughput claim follows.

Use one Linux CPU worker at a time, CPython 3.12.3 and SQLite 3.45.1.
Allow 512 MiB RAM, 100 MiB scratch and ten minutes per panel. Use no real
user data, service, model download, GPU or provider.

[base]: https://github.com/lazarevtill/Morgan/tree/d046439ec52519357627ae08ec51989b933b0056
[sqlite]: https://www.sqlite.org/c3ref/create_function.html
[clock]: https://github.com/lazarevtill/Morgan/pull/210
[fixture]: https://github.com/lazarevtill/Morgan/blob/d586107ae08aa6db826df0f3786cbf0e53377835/tests/benchmarks/turn_write.py
