# Resident memory during mixed fact recall

Use this diagnostic to decide whether [deferred fact projection](../2026-12-31-fact-projection/)
changes whole-process memory budgets. The original 45.81% result describes peak traced
Python allocation. Process memory also includes imports, native libraries, SQLite pages,
fixed state and allocator reuse. This comparison cannot change the earlier allocation result.

## Design

Engineers should run the original base `7fba46a7cb65dfb284112edf94a7161494351449` and
integrated `6293b51420f7e36554d40e276e5dc9274c2d8455` in clean detached checkouts.
The only production changes between them are in `memory/evidence.py` and `memory/module.py`.
Use the latter revision's [fact benchmark](../../../tests/benchmarks/fact_projection.py),
SHA-256 `1c50b25cf5ed6ddc6a08e73495c0faf6ccc615ed58206b652a866a0d302143dc`.

- Separately seed a temporary database on the original base for each size. Test 16 facts
  per project with seed 3413, 128 with 6197 and 1,024 with 9479. The largest deliberately
  reuses the previous confirmation corpus to compare two measurement methods. Use the
  same no-model gate, two owners and three projects, k=8, fixed clock and cutoffs.
- Run eight fresh alternating AB/BA process pairs per size. From a lightweight parent
  launch each reader with the appropriate checkout as working directory and import root.
  Use query-only reads and no allocation tracing. Collect garbage before each measured
  query. Warm up with the first named miss and first named broad query. Run all 24
  original queries in order. Check the complete responses, release each before the
  next query and require matching hashes across arms and repeats.
- One expected count differs from the original, larger fixture. At size 16 the named
  `atlas bonus` query has only seven eligible matches, even keys 2 through 14. The first
  two facts have inactive or conflicted support. Keep the actual request at k=8, verify
  those seven identities and use seven only for the old checker's count assertion.
  This correction was recorded before either arm was measured.
- Record Linux [VmHWM](https://docs.kernel.org/filesystems/proc.html) in KiB after gate
  creation and query preparation, after warmup and after all 24 reads, before printing
  or teardown. Use the final cumulative value as the endpoint. Include the cost of
  checks, imports and warmup. Avoid subtracting successive peaks. The kernel's resident
  accounting is approximate. The filesystem cache is shared. No process shows per-query
  peaks, private memory alone or the WSL virtual machine's footprint.
- Use Ubuntu 24.04 on WSL2, Python 3.12.3 with default allocator, hash seed 0,
  SQLite 3.45.1 and sqlite-vec 0.1.9. Pin one Ryzen AI Max+ 395 CPU per run, one
  thread. Allow 15 minutes, 512 MiB working memory, 80 MiB temporary disk, no models
  or inference fees. One measurement job runs at a time.

## Decision

Reviewers should require a practical difference larger than process noise. The primary
endpoint at 1,024 facts must save at least 4 MiB in the median paired difference and
at least 5% in the median paired fractional reduction. Require seven wins in eight
and a positive lower percentile bound from 10,000 resamples of whole pairs, seed 301.
Require neither smaller size to exceed 105% of the original median high-water mark.
Apply the same positive thresholds for any claim of a saving at a smaller size.

Report every size and stop a positive claim if any integrity check fails or the primary
gate fails. Independently repeat the complete panel before reporting an accepted effect.
