# Time spent checking isolated revision roots

Memory maintainers can use this screen to decide whether a new SQL path is worth
testing. It measures time already spent inside complete `MemoryGate.recall` calls.
A high share could justify an experiment. It cannot establish a speedup.

## Frozen question

Use main `9226100f5596468749b3f58f12690eca59c704ae`, package tree
`5748509d27dc91e2bedda633afb2a0568148e0f2`. On broad, selective,
historical and empty requests, do first lookups of physically isolated roots
take at least 30% of a call on average and at least 20% in each primary cell?

The [earlier study](../2026-12-31-recall-cost/README.md) measured changes to
ranking SQL. This hypothesis concerns the later family lookup during hydration.
Time only the original uncached `RevisionResolver.family`, excluding calls
served by its request cache. Do not add filters, stop hydration early, infer
membership from eligibility or modify any Morgan code for the screen.

## Inputs for benchmark engineers

Derive events from [scoped_recall](../../../tests/benchmarks/scoped_recall.py)
with seed 4199. For each size, assign the first N events to owner/personal
including rows generated as foreign. Add two distinct 32-event groups with
overlapping content, one for another owner and one for another project.
Preserve every group's timestamps, parents, merge, replacement, quarantine
and procedural turn. Use a fixed UTC clock, skip external calls and build
the database through the gate using FakeEmbedder(16). Set keyword-only
explicitly per query. The deterministic vector mode makes no claim about
semantic quality or embedding service latency.

Run both modes at 64 and 512 scoped events as four equally weighted primary
cells. Report the same modes at 4,096 as separate scale controls. At each size
append `wide4199xj` to each event where (ordinal + j) modulo 8 is less than 4
for j from 0 to 7. Run 16 queries per cell, top eight, no relevance floor.

- Query each wide term at the fixed clock plus (j modulo 4) minus 2 microseconds.
- Query the unique item terms at zero-based offsets 2, 9, 18 and 26.
- Query `target4199x0` and `anchor4199x0` to cover replacement and a live fork.
- Query two distinct absent terms. Vector search may still return results.

Use the fixed clock for the last eight queries. Shuffle the list once with seed
4199. Hash all fixture and query inputs before timing. Preserve seed 10957 for
a new comparison only if the screen and later development gates pass.

## Measurement and rejection rules

Reviewers should calculate physical membership from the entire fixture before
timing. Include future and inactive members. Count only a single stored self-root
with no parents, keyed by owner, project and root. The instrumented worker checks
cache membership first and records hits, misses and eligible miss durations.
Subtract the median of 10,001 adjacent clock-read pairs per timed miss,
flooring at zero. Use monotonic nanoseconds for both the lookup and full call.

On each CPU, alternate eight pairs of fresh plain and instrumented workers,
plain first. Use the same prepared databases, query-only connections, eight
warmups per cell and three passes through all 16 queries. Each CPU measures
4,608 recalls after 768 warmups. Check eligibility and cardinality independently.
Outside timing compare ordered payloads, reasons and abstention across every
pass. Stop on any difference or missing block.

For each cell take the median across eight instrumented blocks of eligible
time divided by total recall time. Reject the measurement if either median
block time or median block p95 increases by over 10% under instrumentation in
any cell. Require the 30% mean and 20% cell thresholds independently on CPUs
4 and 9. At 30% even the average case needs two thirds of that work removed
to save 20% overall. A singleton probe would itself have a cost.

If the screen passes, measure that cost and require at least 20% remaining
average opportunity before trying a product change. Any change must then win
at least seven of eight paired blocks, have a positive paired 95% lower
bound, save at least 20% on the primary workload and preserve all results
and failure behavior. Add small budgets, supported facts, dense revisions
and more than 32 leaves before considering a change to shared family logic.

Use WSL Ubuntu, Python 3.12.3, SQLite 3.45.1, hash seed zero, one thread,
512 MiB RAM and 100 MiB scratch per CPU. Allow ten minutes per CPU, no
paid inference, downloads, personal data, model servers or production writes.
