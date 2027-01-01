# Does bounded text reuse still save enough?

Reviewers can use this follow-up to decide whether to try a native change.
[Rowid reuse](reuse.md) failed replication. The unbounded text arm looked
faster on short synthetic IDs. This new test includes every bound and charges
for sparse or empty searches. It is a feasibility screen inside the benchmark.
The package remains at the [earlier baseline](protocol.md).

## Candidate and baseline

Compare A, current Morgan, with B, eligibility collected once as an array of
external IDs in the existing read transaction. Use only current-schema,
single-project hybrid reads with no floor and a nonempty compiled FTS query.
A separate application, cross-request cache or storage changes are excluded.

Before aggregation, check for a 16,385th physical row via the scoped index.
Bypass reuse if present. Check text storage, a maximum of 64 UTF-8 bytes per
ID and absence of embedded NUL before admitting a member to the aggregate.
Keep the original eligibility predicate, aggregate only eligible safe IDs,
and fall back as a whole if any eligible ID is unsafe. Never truncate. A
sixfold JSON escape expansion bounds the array at 6,340,609 bytes before
decoding. Limit the transfer to 1 MiB, checking inside SQLite. Include the
cost of all checks, aggregation, fallback and parsing. The array is usable
only in the same snapshot.

## Workload and early stopping

Performance engineers should retain the fixed clock, structure and scope
checks from the [previous experiment](reuse-protocol.md) and use seed 7319.
Remap every ID and parent consistently. Use the existing 16 hybrid probes at
each combination of 512 and 4,096 scoped events with two ID distributions.
One distribution uses deterministic UUID-shaped strings. The other mixes
short and multilingual IDs with ASCII quotes, escapes and control characters.
Use the same content for both. Run before and after the two adjacent cutoff
boundaries already in the panel. Add one punctuation-only query at the
reference instant. Keep the last query out of the primary total.

On each CPU, alternate eight fresh worker pairs AB then BA, eight warmups
and two passes per cell. Preserve all timings, eligibility, ordered payload
hashes, cutoffs, query hashes and intermediate sizes. Require byte-identical
answers across arms, including reasons, abstention, provenance and all
revision annotations. Check vector scores and index order outside timing.
Base the decision on complete calls to MemoryGate.recall.

Use block totals for the original 16 queries across both passes. Form paired
savings as one minus the B/A ratio. Require at least 20% for the unweighted
mean of the four cell medians, positive medians in all four cells and at least
seven positive equal-weight block means out of eight. Bootstrap the same
mean of cell medians with 10,000 joint resamples of the eight block indices
using seed 301. Require a positive 95% lower bound. Reject a regression over
10% on the ratio of median totals or median block p95s per primary cell.
Separately veto a median-total regression over 10% on the two lexical misses
pooled across ID formats within each size or on the pooled punctuation bypass.

Stop on any failure on either CPU. Only after both screens pass, measure
64 events, keyword-only, both floor outcomes, 4,096 rows with one final
65-byte ID and a 16,385-row physical scope. Use eight paired blocks of
eight probes per control and the same total and p95 limits. Require behavior
parity for boundaries, fallback, malformed histories, partial and empty
vectors, multiple scopes, legacy schemas, concurrent commits and restarts.

Use the earlier pinned environment and two independent checkouts. Budget
600 seconds, one thread, 512 MiB RAM and 100 MiB scratch per CPU. Keep the
confirmation seed 10957 unused until a separate native trial qualifies.
No inference or deployment is involved.
