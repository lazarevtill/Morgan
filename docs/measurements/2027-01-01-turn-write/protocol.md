# Is there time to save within an atomic turn?

Memory maintainers can use this design to decide if a one-scan check deserves
an implementation. Start with Morgan `9226100f5596468749b3f58f12690eca59c704ae`.
Time the existing write of a user message and reply, including history and commit.
Leave generation, retrieval and waiting for models outside the claim.

## Why only two-event writes

Store authors should preserve the [earlier rejection][stop] of skipping
keyword replacement on the strength of a new episodic ID. SQLite stores
the identifier as an [unindexed FTS5 column][fts]. Older indexes can hold
duplicate or orphan entries. Every full replacement must keep its present
scope and order even when old metadata differs. A joint deletion could
change the rowid assigned to the first event when the second ID occupies
the last row. A long-lived cache would need invalidation across rollbacks,
erasure and writes through other connections.

The gate already requires two distinct IDs under [one write lock][lock].
Check both IDs for any old entry in one scan inside that transaction.
Only when neither exists could we omit the two empty deletes. Retain
ordered replacement for both if either exists. No change to single stores,
imports, schema, migrations, providers or atomicity. First measure whether
the avoided scan could save enough time.

## Attribution screen on unmodified Morgan

Benchmark engineers should build private on-disk WAL fixtures via the gate.
Use fixed UTC clocks and deterministic identifiers and content, seed 28157.
Represent two owners, four projects, distinct and repeated words, entities,
multilingual text and corresponding session history. Use user statements and
inferred replies of about 160 and 640 UTF-8 bytes. Record actual sizes and
SQLite durability settings. Give half of measured turns four matching
evidence records and the rest none. Use a keyword-only store and a separate
deterministic 16-wide FakeEmbedder. No provider clients or network.

Use 4,096 existing global events as the primary case. This is close to
the [3,010-record archive][archive] and large enough for an unindexed scan
to dominate. Keep 32 and 512 as smaller controls. Use independent clones
of a closed, checkpointed seed at the start of each block. Include a pair
of warmup writes, then 16 timed calls to `MemoryGate.store_turn` per block,
eight blocks per backend and size. Keep preparation under the gate,
revalidation, all indexes, two history rows and commit inside the timer.

For each block alternate the order of two copies, stock and instrumented.
Time both actual replacement deletes with a connection subclass only in
the latter. On another identical copy measure the following absent-ID
probe with its result consumed under the same kind of write lock. Exclude
the lock itself from probe timing. Count virtual machine steps separately
on a fixed database per size and backend and record [query plans][plan].
Keep raw timings, all cells, fixture digests and configuration.

```sql
SELECT 1 FROM fts_memories WHERE memory_id IN (?, ?) LIMIT 1
```

## Go or stop before changing code

Reviewers should compare the medians across blocks, using each block's
median stock duration S, instrumented duration I, sum of two deletes D
per turn (then median), and probe duration P (median).

- For each primary backend require median D/I ≥50% and median (D−P)/I ≥25%.
  Halving two scans needs at least half the write time to save a quarter.
  Leave five points of room for integration overhead above a 20% end-to-end target.
- Reject the measurement as inconclusive if median I/S exceeds 1.10 on
  either primary backend. Publish small control measurements separately.
- Repeat once on CPU 4 and independently on CPU 9 of the same Ryzen AI Max+
  395 under WSL2. Use Linux Python 3.12.3, SQLite 3.45.1, hash seed zero,
  one thread, warm filesystem caches and no other timed workload. Budget
  240 s, 512 MiB memory and 128 MiB temporary disk per sequential run.
  Record failures and stop on any discrepancy. No speed claim from this screen.

Only after both pass, freeze the end-to-end comparison and separate
confirmation (seed 49739, different lengths) before implementing.
Require at least 20% lower median paired time on both large workloads,
positive lower bounds, small and single-write controls, exact rollback
and restart behavior, ordered FTS rowids, stale entries, competing
failures, erasure, authorization, recall and provenance checks. Measure
orphan fallback cost independently. Any integrity change rejects the idea.

[stop]: ../2026-12-31-recall-cost/protocol.md
[fts]: https://www.sqlite.org/fts5.html#the_unindexed_column_option
[lock]: https://www.sqlite.org/lang_transaction.html
[plan]: https://www.sqlite.org/eqp.html
[archive]: ../2026-09-phase0-baseline.md
