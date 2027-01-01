# Production trial for a second sort key

Database maintainers can use this preregistration to check whether proposal B in the
[screen](protocol.md) changes whole-request time without changing the answers.
The development screen already exercised these inputs, including ranking choices
at depth 1, 8, 16 and 40. This stage is a development test. Leave the unseen panel
alone unless both development comparisons pass.

## Only one order qualifies

Reviewers should exclude C before measuring speed. A weighted BM25 rank on the
disposable copy changed even the first score when the SQL spelled out the default
function. B preserved ordered IDs and scores in the preliminary checks. The
replay control omits both keyword search and eligibility evaluation within it.
Its saving cannot predict how much a SQL sort alone will recover.

Make B a one-line change from `ORDER BY rank` to `ORDER BY rank, rowid` in
`FtsIndex.search`, with focused coverage. Keep the entire original candidate query,
including current revision and owner checks, clock, database and limit. Fix the
baseline at `d046439ec52519357627ae08ec51989b933b0056`. Register the exact
candidate and timing driver before the first timed run. Prepare no adaptive path.

## Matched measurement

Benchmark engineers should reuse each CPU's existing development database and
verify the original SHA-256 of the complete database files before and after the run.
Use the frozen [worker](worker.py.txt) in ordinary mode on both checkouts. For a
fresh replication, build the databases with the screen first. Compare the two
arms only on the same files. Independently created SQLite files can differ in
physical layout. Check logical equality between runs with corpus and output hashes.

- Use 12 complete pairs in AB, BA order six times. Each arm gets a fresh process
  per pair and the three cells in the same order. Keep the 16-call validation
  pass, eight warmups and four measured passes per cell. Use a single pinned
  worker at a time. Do not run CPU 4 and independent CPU 9 timings concurrently.
- Preserve the ordered 16-ID ranking digest, full eight-item payload digest,
  manifest, query order, exact files and assertions in every block. Stop on
  any mismatched digest or changed eligibility. Run separate functional controls
  for weighted rank, overlapping scopes, restart and ties on a second build.
- Use the original [screen criteria](protocol.md#measurement-and-gates) unmodified.
  Each of the two restricted mixes must save at least 20% by median paired
  block total with at least ten wins and a positive 95% lower bound. Apply
  the 10% regression veto to median block total and median block p95 separately
  for every mix, common subset and miss subset, including all projects.
  Recompute all 10,000 bootstrap samples using seed 301. No score-based exclusions.
- Run both development comparisons even for a time failure, to distinguish a
  repeatable regression from noise. Stop immediately for correctness failures.
  A failed performance gate on either CPU rejects this revision and closes the
  timing track before any held-out query.

If both development runs pass, freeze the same revision and repeat with 8,192
owner events, seed 80273, on both CPUs. Apply the same thresholds. Require the
remaining integrity controls in the [original protocol](protocol.md) before any
recommendation to integrate. Keep one worker, 12 minutes and 512 MiB RAM per run,
160 MiB of new temporary storage, no GPU, provider or private data.

## Clock cross-check before product timing

Reproducers should retain both clocks. On the independent screen, the Linux wall,
monotonic and raw clocks advanced by 34.93, 39.91 and 36.84 seconds around the
same process. The original six paired blocks on each CPU justify measuring B only.
The optimistic replay omits too much to warrant a time-saving claim.

Before measuring B, bracket each timed call with `CLOCK_MONOTONIC_RAW` outside
the original `perf_counter_ns` interval. Preserve the original timer and all
samples. Apply the same acceptance thresholds to both clocks. If the clocks disagree
on any acceptance requirement, defer the claim unless both already reject the
candidate on a common gate. Include process time and wall and monotonic boundaries
per worker as diagnostics. Do not correct or exclude individual samples.
