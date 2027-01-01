# Does restarting the search for each batch dominate local rebuilds?

For storage maintainers, this protocol tests one way to shorten offline re-embedding while
keeping every requested document and the final locked check. The [baseline][base] includes
the [erasure repair][repair]. Its [staging query][stage] reads the earliest 16 unstaged
events by rowid on every pass. With 8,192 missing rows and no writes, the lengths of the
prefixes ending at each batch sum to 2,101,248 rows before the last two checks.
This arithmetic motivates direct measurement. It does not measure elapsed time.

## Proposed change and alternatives

Reviewers should require a local cursor that is dispensable for correctness. Keep the
original first query, the staged-ID exclusion, the full search before leaving staging
and the write-locked check. Within a pass, [seek past][seek] the last rowid of the previous
batch while the snapshot remains comparable. Start over on change. Never store the cursor
between passes, hold a transaction across a model request or increase the batch size.

[SQLite rowids][ids] may change after a vacuum. An erasure can make earlier numbers available
to new records. Checking only the end of the scan can send document 17 before documents
1 through 16. The [order fixtures](sequence.md) reject that shortcut. The
[connection change counter][version] covers other connections. It misses writes by the same
connection, so a cursor needs a separate guard for those writes as well. Use a consistent
SQLite snapshot when checking. The control that resets the search every time is the
unmodified baseline. The two arms must differ only in page selection and tests.

## Frozen workloads

Reproducers can use [the driver](bench.py.txt) with assertions enabled. Generate closed
WAL databases with a 4,096-byte page size through the memory gate on A. Each operator builds
one set per panel and checks the manifest against the source and closed database hashes.
Both arms use fresh identical copies. No timing includes fixture preparation or copying.
Owners alternate between two IDs. Projects rotate over five names. Every third synthetic
shift record is in Russian and the rest are in English. The clock is fixed.

| Cell | Records | Existing vectors | Width | Operation |
| --- | ---: | --- | ---: | --- |
| all | N | All | 32 | Forced rebuild |
| backfill | N | None | 32 | First registration and complete backfill |
| small | 256 | All | 32 | Forced rebuild |
| sparse | N | Every row except each 32nd | 32 | Missing only |
| noop | N | All | 32 | Missing only, reusing the all input |
| wide | 1,024 | All | 1,024 | Forced rebuild |

Development uses N = 8,192 and increasing record numbers with seed 54173. Confirmation
uses 8,193, descending order and seed 80639, including on the fixed-size controls.
Use new text and IDs in confirmation. Keep it closed until both development operators
pass. The two panels share a generation rule. Neither represents a user population.

## Procedure and decision

Benchmark engineers measure local indexing work with deterministic hash vectors.
Use WSL2 Ubuntu on the same AMD Ryzen AI Max+ 395 host, Python 3.12.3, SQLite 3.45.1,
sqlite-vec 0.1.9 and Pydantic 2.14.4. Use one pinned logical CPU per operator, CPU 4
then CPU 9, with hash seed zero and one numerical thread. Reserve 256 MiB process RAM,
200 MiB temporary data and 15 minutes per operator per panel. Use private data, home
and configuration directories. No network, accelerator, model download or inference bill.
Do not run another timing study concurrently.

Take one separate diagnostic pass on each arm. Count SQLite progress callbacks every
virtual machine instruction during re-embedding. Attribute instructions to the last
traced staging SELECT, including the final check. Keep counts separate from timing.
This proxy omits work inside extension code. On its own it cannot establish a speedup.

On CPU 4 run A then B for the diagnostic pair with the cells in table order. Follow with
eight paired blocks numbered 0 through 7. Rotate the six cells left by the block number.
Run A first on even blocks and B first on odd blocks. On CPU 9 reverse the arms in every
pair, including the diagnostic. Start a fresh process per arm per pair. Keep all blocks.
Time the verified snapshot through database close from an open connection on fresh copies.
Report elapsed and process CPU time. Show the narrower re-embedding time separately.
Validate after reopening. Compare calls, progress, counts, scoped metadata, fingerprint,
packed vectors, integrity and generation. Stop on any mismatch.

- Require **at least 20%** median paired total saving for both clocks on each primary
  workload, all and backfill. Require seven of eight positive pairs and a positive
  95% lower bound for each. Twenty percent leaves room for variation in machine load.
  Seven wins guard against large but infrequent gains. Also require at least **50%**
  fewer staging instructions in both cells to support the proposed mechanism.
- Reject a control on either clock if both its median total slowdown exceeds 10%
  and its median paired increase exceeds 5 ms. This allows small absolute scheduling
  differences while protecting sparse, no-work, short and wide-vector runs.
- Score pairs as one minus B divided by A. Draw 10,000 samples of eight block indices
  with replacement using Python's `random.Random(50317).randrange(8)`. Reuse draws
  across outcomes. Take sorted median entries 250 and 9,750 counting from one.
  At eight observations nearest-rank p95 and p99 both equal the maximum. Interpret
  the intervals as repeatability on this host. Do not pool across operators or panels.

Reproduce both [52-schedule panels][panels], the 12 competing-model and six interruption
checks, the three opening probes and all five ordering controls. A changed result, error
range, call order or persistent state vetoes B. Preserve cancellation and drift handling,
the erasure retry limit and the locked final swap. An accepted result applies only to
this offline workload. The harness times neither the CLI process nor a remote model.

[base]: https://github.com/lazarevtill/Morgan/tree/83579f02bea8a92e231df99f4bde61dfb7363764
[repair]: https://github.com/lazarevtill/Morgan/pull/239
[stage]: https://github.com/lazarevtill/Morgan/blob/83579f02bea8a92e231df99f4bde61dfb7363764/morgan_brain/memory/reembed.py#L149-L165
[panels]: https://github.com/lazarevtill/Morgan/blob/b74deb4287281e05483ebe1662fe4ffe0830b70c/docs/measurements/2027-01-01-restage/README.md
[seek]: https://www.sqlite.org/rowvalue.html#scrolling_window_queries
[ids]: https://www.sqlite.org/rowidtable.html
[version]: https://www.sqlite.org/pragma.html#pragma_data_version
