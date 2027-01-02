# Can hybrid recall reuse its eligibility check?

Storage engineers can use this follow-up to decide whether a per-request
optimization merits a product experiment. The [family screen](README.md)
attributed less than 4% to single-root lookups at 4,096 events. The vector
and keyword stores receive the same eligibility query before each limit.
SQLite can skip a subquery, so calls to search alone cannot show repeated work.

## Design and boundaries

Keep the same main package, synthetic histories, queries and oracle as the
[earlier protocol](protocol.md). Use all 16 hybrid queries with no floor at
512 and 4,096 scoped events as equally weighted primary cells. Include 64
as a secondary control. Count actual executions on plain calls separately
from timings. Count invocations of the timestamp function inside vector,
entity and FTS search against one full eligibility evaluation at each cutoff.
Every fixture timestamp is non-null. Report calls with zero or one evaluation,
absent lexical terms and any unexpected counts. Include untimed controls with
the floor enabled at 512 using accepting and declining thresholds, plus a
punctuation-only query. Check verdicts and whether FTS ran.

Test only in the benchmark, with the production package unchanged. Measure
the entire gate call in the existing [transaction][txn]. Each alternative
keeps the original eligibility query, order, vector search and keyword limits.

| Arm | Treatment inside a query |
| --- | --- |
| A | Current implementation, same eligibility SQL passed to each store |
| O | Vector search as on A. Give subsequent searches a precomputed set of eligible text IDs through json_each. Its construction is outside timing. |
| T | Aggregate eligible text IDs once using json_group_array, then bind the JSON to each store with json_each. Include its creation in timing. |
| R | Aggregate eligible memories.rowid integers instead, joining on the eligible ID. Resolve them back to IDs through memories for each store. Include both steps and an indexed scoped check for a 16,385th physical row before aggregation. |

O estimates the opportunity on immutable fixtures. It avoids paying to collect
IDs and offers no deployable implementation. T is the simpler comparison for
these short synthetic identifiers. Arbitrary text IDs lack a general length
bound. Neither arm establishes safety for unrestricted identifiers.

R must fall back to A beyond the cap, never truncate. An array of at most
16,384 [signed integer rowids][rowid] needs at most 344,065 bytes before
decoding. Report actual bytes. Never substitute one table's rowids for
another's. Keep them within one read snapshot. No cache across requests,
writes, temporary tables, schema changes, live servers or user databases.
SQLite [materialization][cte] stays within one statement. The proposed reuse
spans separate statements via [JSON functions][json].

## Decision

Benchmark reviewers should require identical ordered records, reasons,
abstention and eligibility. Match per-search IDs and vector scores on the
untimed controls. Report all failures and stop on unexplained work counts.
For each CPU run eight complete paired blocks of four fresh workers, rotating
A, O, T, R and reversing after four rotations. Use eight warmups and two
passes per mode and size, the original fixed query order, monotonic
nanoseconds and one thread. Preserve raw timings and hashes. Use CPU 4 and
an independent CPU 9 checkout. Allow ten minutes, 512 MiB and 100 MiB
scratch each, no model or inference costs.

Relative to A, O must save at least 30% on average over the two primary
median paired reductions and at least 20% in each cell. R must save at
least 20% on average, improve each primary cell, win at least seven of
eight equal-weight block pairs and have a positive lower bound in 10,000
paired bootstrap draws of the median block saving with seed 301. Do not
exceed a 10% regression in median totals or median p95 on any cell.
Require all gates independently. Report T even if it beats R.

Passage would justify a separate native trial with fresh development data,
the reserved confirmation seed and explicit legacy, integer, malformed
history, scope, floor, concurrency, storage and oversized controls. No
serving changes or release claim follow from this screen alone.

[txn]: https://sqlite.org/lang_transaction.html
[rowid]: https://sqlite.org/rowidtable.html
[cte]: https://sqlite.org/lang_with.html#materialization_hints
[json]: https://sqlite.org/json1.html
