# Lifetime of SQLite rows during recall

Maintainers can use this experiment to decide whether iterating SQLite rows lowers peak
allocation during complete recall after [deferred fact projection](../2026-12-31-fact-projection/).
The control at `6293b51420f7e36554d40e276e5dc9274c2d8455` calls `fetchall()` and retains
the resulting rows while validating every fact. The candidate uses a
[SQLite cursor](https://docs.python.org/3.12/library/sqlite3.html#cursor-objects) directly,
closes it on success or exception and still returns the full list of validated facts.
Keep SQL, order, exact interval checks, support resolution and evidence budgets fixed.

## Workload

Benchmark engineers should apply [the frozen patch](workload.patch) to a disposable copy
of the [fact benchmark](../../../tests/benchmarks/fact_projection.py). This reuses the
earlier procedure with different data. It tests allocation, with no relevance or answer
quality claim. Use only synthetic rows and local keyword retrieval.

- Generate 384 active facts per owner and project in development, seed 2081. Open the
  2,048-fact confirmation split, seed 7877, only after a development pass. Both use new
  identifiers and multilingual variable-length objects from the same generator family.
  Each has two owners, three overlapping project names and support, revision, conflict,
  future and legacy cases. Fix the clock at 2026-12-01 00:00 UTC.
- Use one database per split seeded through the baseline gate, read-only queries in
  both arms, 24 complete k=8 recalls per pass. Each of named, named plus personal and
  all projects gets two misses, two broad queries, a predicate query, a mixed query
  and two cutoffs one microsecond apart. Also check k=1 and absent-owner controls.
- Run eight alternating AB/BA pairs of fresh processes on one pinned Ryzen AI Max+ 395
  CPU with Python 3.12.3, SQLite 3.45.1, sqlite-vec 0.1.9, Ubuntu 24.04 under WSL2,
  hash seed 0 and one thread. No model, downloads or paid calls. Use one timed job
  at a time, at most 30 minutes for both runs, 2 GiB RAM and 256 MiB additional disk.
- Per process use two warmups per mode, collect before each measured query, trace one
  frame and record the Python peak above a new trace while holding the response.
  Repeat without tracing for monotonic latency. This excludes native SQLite allocations.
  Hash input records, queries, complete ordered replies and exact evidence. Require
  matching reason, abstention, identifiers, attributes and denied reads.

## Decision rules

Reviewers should stop at the first failed split and retain the raw result. The primary
endpoint is the median of the eight within-pair fractional reductions in each arm's
24-query median peak. The two-project scope retains the first list while fetching the
second, so removing one set of raw rows can save less than in either single-cursor scope.

- Require at least 15% overall, 7/8 wins and a positive lower percentile bound over
  10,000 bootstrap resamples of whole pairs with seed 301. On confirmation also require
  a median paired saving of at least 1 MiB, equivalent to 512 bytes per row in one
  2,048-fact project.
- Require at least 20% each on named and all-project probes, positive savings with
  personal included and at least 15% each on broad and unrelated probes. Compare
  the median of block totals and the median nearest-rank block p95 separately. Neither
  untraced time may exceed 110% of its control.
- Before acceptance require a separate validator to reproduce both splits at the same
  revisions. A small project or direct `current_facts` diagnostic cannot rescue a failed
  gate. A held validation exception must release its cursor, preserve a caller-owned
  transaction and permit subsequent correct reads. Test foreign rows, exact boundaries,
  malformed records, structural heads, recovery, checkpoint and consolidation behavior.
  Any regression in integrity, scope, failure handling or recovery rejects the change.

## Reproduction

Use these digests to verify the measurement program separately from both clean source
trees. Apply the patch in a temporary directory that contains a copy of the baseline
file at `tests/benchmarks/fact_projection.py`. Run with assertions enabled. Preserve LF.

| Artifact | SHA-256 |
| --- | --- |
| Workload patch | `d5c06f0dc4a76208473215f7915edac55667c81e7553acd0df1c36d6347b3243` |
| Patched benchmark | `3ae1f5a7e655fb93932da91feb20c1332b35aab3e185955067fbc6a705845642` |
