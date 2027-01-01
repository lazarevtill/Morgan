# Adding a second sort key to scoped keyword recall

Keep `ORDER BY rank`. Retrieval maintainers can use this result to avoid two
unproductive changes to SQLite lookup. A second key preserved the observed
results but missed both speed targets. Correlating the eligibility subquery
changed an error to an empty result. Neither change ships in Morgan.

## Where the time goes

Storage engineers can compare the [screen](protocol.md) with the
[preregistered trial](order.md). A is [current Morgan][base]. O replays
the exact eligible ranking from a fixed database. It skips the entire FTS
lookup, including work to decide eligibility. It establishes that the lookup
is expensive. Its large saving does not predict the benefit of sorting later.
B adds [one rowid tiebreaker][trial] to the same query.

Each cell uses 4,096 synthetic owner events and 32 lookalikes from another owner.
The scope is one of 16 projects, one of four, or all of the owner's projects
on the first database. The fixed set of 16 queries includes eight common terms,
four revision probes, two unique terms and two misses. The gate requests 16
keyword candidates and returns up to eight items. See [inputs](manifest.json).

| CPU | Scope | O saving | B saving | B paired 95% interval | B wins | B raw clock saving |
| --- | --- | --- | --- | --- | --- | --- |
| 4 | 16 | 76.72% | -0.43% | -4.35% to 2.97% | 6/12 | -0.42% |
| 4 | 4 | 83.67% | -7.60% | -9.76% to -4.05% | 0/12 | -7.60% |
| 4 | all | 92.49% | -4.59% | -7.94% to 1.85% | 4/12 | -4.59% |
| 9 | 16 | 74.98% | 2.13% | 0.37% to 9.71% | 9/12 | 2.13% |
| 9 | 4 | 82.79% | -2.28% | -5.46% to 2.33% | 4/12 | -2.27% |
| 9 | all | 92.58% | -10.73% | -13.40% to -3.23% | 2/12 | -10.73% |

Savings are medians of matched block ratios. Positive values favor the
candidate. O used six pairs per CPU. B used 12, alternating AB and BA.
We required at least 20% on **both** restricted cells, ten wins each and
positive lower endpoints. The best restricted result was 2.13% with nine wins.
The intervals resample whole blocks 10,000 times, seed 301. They reflect
repeated runs on these queries on one host.

## Tail latency and clock checks

Performance reviewers can use the pooled times below to assess the range
of a request. The veto compares medians of per-block p95 values. The last
column shows relative growth in that statistic, so positive is slower.

| CPU | Scope | A p50 / p95 / p99 in ms | B p50 / p95 / p99 in ms | Block p95 change |
| --- | --- | --- | --- | --- |
| 4 | 16 | 2.168 / 3.819 / 3.938 | 2.587 / 3.891 / 4.369 | -0.20% |
| 4 | 4 | 4.565 / 5.384 / 5.912 | 4.873 / 5.951 / 6.676 | 10.64% |
| 4 | all | 11.369 / 14.464 / 16.549 | 11.753 / 14.266 / 16.561 | 5.95% |
| 9 | 16 | 3.331 / 4.014 / 4.206 | 3.106 / 4.051 / 4.484 | -3.92% |
| 9 | 4 | 4.847 / 5.858 / 6.487 | 4.868 / 6.219 / 6.890 | 2.23% |
| 9 | all | 11.781 / 14.650 / 16.193 | 12.719 / 16.028 / 18.140 | 16.18% |

Each arm contributes 768 calls per cell and CPU after warmup, 9,216 calls
overall for A versus B. The screen used another 4,608 calls. The four-project
mix on CPU 4 crossed the 10% p95 veto, including +11.29% for common terms alone.
On CPU 9 the all-project median block total grew 11.42% and p95 grew 16.18%.
Both clocks produced the same failed requirements. Every sample was kept.

On this WSL host the [second screen's clocks](screen-9-clocks.txt) diverged.
We added a [second timer before running B][clocks]. During A versus B, UTC
went backwards in two of 24 workers on **each** CPU. Summed worker intervals
in seconds were as follows. Monotonic and raw call durations stayed positive.

| CPU | UTC | Monotonic | Raw | Process |
| --- | --- | --- | --- | --- |
| 4 | 36.18 | 41.18 | 38.01 | 37.98 |
| 9 | 38.14 | 43.11 | 39.79 | 39.75 |

Treat the paired decisions as local. The second run used separate database
files and an independent operator on the same machine. It cannot establish
absolute latency on another host. Each screen directory held three databases,
including the single-project control, totalling 11,284,480 bytes. The largest
screen child peak was 70,732 KiB, including preparation in the measurement.

## What the query plans can explain

Database maintainers can inspect the plan steps in the [first](screen-4.json)
and [independent](screen-9.json) receipts. For the common term in one of 16
projects there were 2,064 global hits, 128 in scope and 96 eligible. SQLite
3.45.1 consumed A's order in FTS5 (`32:M7`). B used `0:M7` and a temporary
B-tree. In this plan the outer query read rank at step 137, after the membership
test at 136, then sorted at 148. This identifies where SQLite requests rank.
It cannot count all operations inside FTS5.

| Check | Observation | Decision |
| --- | --- | --- |
| B at depths 1, 8, 16, 40 | Ordered IDs matched A under both rank configurations | Eligible for timing only |
| C specifies BM25 directly | Matched the default, changed scores on all 12 weighted probes despite matching IDs | Reject |
| S keeps only user and project | 82 excluded positions across 12 lists of depth up to 16 per mapping | Unsafe eligibility control only |

A and B attach the same diagnostic projection of configured rank to the
ordered IDs. C uses a projection of direct BM25. These projections run
separately from the ordered queries. S counts repeated positions. One revision
probe had five candidates in scope but only one eligible. Dropping the predicate
would admit all four excluded records. The same 96 plan and result cases ran on both
CPUs. See the
[matched order trials](order-4.json) and [replication](order-9.json) for every
timing, query digest and failed gate.

## Independent integrity check

Reviewers can compare [Linux](linux.json) with [native Windows](windows.json).
The [fixture](controls.py.txt) checked 432 gate calls per revision on each
platform, using SQLite 3.45.1 and 3.49.1 respectively. The phase digests agreed
across platforms. This covers tied scores, custom rank, reopening, optimization,
owner and project boundaries, personal inclusion, future records, forks,
synthetic vector fusion and fact slots. SQL leaves ties unspecified across
plans. These fixtures give no general guarantee of tie order.

A separate [correlated lookup](correlation.md) retained the two materialized
sets but restricted the final eligibility selection to the current FTS ID.
The failing query in the [frozen fixture](corpus.json) has a quarantined record
as its only keyword hit. In the same project an active **nonmatching** record has
a deliberately malformed list of parents. A reported SQLite error 1, malformed
JSON. K returned an empty list. Reporting a normal miss would hide this error.

Both engineers stopped at [comparison 271](correlation.json) with identical
receipt bytes. They compared 217 ordered lists and 54 score projections,
including 25 earlier matching errors. An independent direct `FtsIndex.search`
check confirmed the single quarantined hit, clean initial miss and rollback.
No unauthorized evidence was observed. The change fails the integrity gate.
No K timing, instrumentation or second seed was run.

## Reproduction and scope

Use the [replay instructions](replay.md) to verify the saved decisions and
the [ledger](wave.md) to see the remaining questions. The [integration
snapshot](combined.md) records a separate check of pending changes. The
rejected branches are outside that build.

No inference, live user data, network service, new index or session cache was
needed. This screen cannot establish retrieval relevance, semantic accuracy,
throughput under concurrency or behavior on storage other than the tested
SQLite builds. The larger confirmation inputs remain unscored.

[base]: https://github.com/lazarevtill/Morgan/commit/d046439ec52519357627ae08ec51989b933b0056
[trial]: https://github.com/lazarevtill/Morgan/commit/e68bde987efaf2323d1df46a9eb676dc919143c0
[clocks]: https://github.com/lazarevtill/Morgan/commit/0e159abb2132d65c19016c971ba51f36706160b4
