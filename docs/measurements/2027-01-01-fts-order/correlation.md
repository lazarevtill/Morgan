# Can SQLite reuse both materialized sets during a single-ID lookup?

Storage maintainers can use this diagnostic to decide whether to time another
eligibility strategy. Sorting later did not help. [Earlier work][previous]
deferred validating only matching revision families. That shortcut could bypass
malformed history and repeat scans of large families. Keep every activation
and suppression rule. Change no product file.

## Frozen comparison

Reviewers should inspect two SQL expressions from a scoped read at
`d046439ec52519357627ae08ec51989b933b0056`. A keeps the captured query.
K appends only `AND candidate.id = fts_memories.memory_id` to the final
selection within the `IN` predicate. Both common table expressions keep
`AS MATERIALIZED`. SQLite's [materialization guidance][cte] and
[correlation semantics][correlation] motivate measuring the actual work.

Use [the same source generator](../../../tests/benchmarks/scoped_recall.py)
on fresh groups with four projects, 512 events plus 32 foreign lookalikes,
seed 46307. Use a second seed 91463 and 2,048 events only after the first
panel passes. Keep author and project consistent within a group. Use the same
fixed microsecond clock. Add synthetic single terms to 0, 1, 2, 8 and 32
known eligible rows in project1 and another to half of the entire corpus.
Include matches confined to quarantined and future rows. Freeze hashes
and expected counts before execution.

## First failure stops the track

Engineers should use isolated copies. Check scoped, project plus personal
and all-project reads, limits 1, 8, 16 and 40, default and weighted ranking.
Compare exact ordered IDs and score bits. Then inject one malformed timestamp
or parent array at a time on a nonmatching active row, a matching active row,
a future row or a foreign row. Use rollbacks. Compare successes, refusals,
exception types and SQLite error codes. Stop immediately on a difference.
Record the first failing case for an independent engineer to reproduce.

Only after correctness passes, count actual timestamp callbacks and calls
to a pass-through wrapper on the parent arrays. Verify that the observations
leave the access plan intact. Record plans for both forms. Reject repeated
activation or parent scans as the hit count grows or additional miss work.
Defer if instrumentation changes access paths. A passing screen could
justify a separate protocol for timing. No latency claim is in scope.

## Limits

Reproducers can use one Linux CPU, 384 MiB RAM, 35 MiB scratch and four
minutes per run. No update touches an existing user database. Use no model,
service, provider, real evidence or credential. Discard generated data after
the receipts have been checked.

[previous]: ../2026-12-31-recall-cost/README.md
[cte]: https://www.sqlite.org/lang_with.html#materialization_hints
[correlation]: https://www.sqlite.org/lang_expr.html#correlated_subqueries
