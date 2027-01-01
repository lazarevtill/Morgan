# Loading many handbook files from a pinned Git commit

Team operators can use this study to estimate startup and reload savings
for repositories with many explicitly listed Markdown files. **Accept the
revised loader for review.** Loading 256 synthetic files used 271 Git
commands instead of 518. Across the two runs, the median paired time
reduction for each operation ranged from **45.59% to 46.38%**.
This measures building an offline index. It says nothing about answer quality
or the speed of a recall request.

| HYPOTHESIS | OWNER | BASELINE | CANDIDATE | DATASET | QUALITY DELTA | COST DELTA | SECURITY | INDEPENDENT REPRODUCTION | DECISION | EVIDENCE | NEXT STEP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Group all literal paths | Handbook loader | A | B | 64 files and directory controls | Changed first error | 44.88% less startup time on one CPU | Both refused | Independent reviewer found mismatch | REJECT | [Guard](rejected-guards.json) | Preserve directory order |
| Group ordinary paths only | Handbook loader | A | C | 64 then 256 files | Same ordered chunks, citations and checked rankings | 45.59–46.38% less time at 256 files | 24 requests and 4 reloads matched | Separate checkout on CPU 9 | ACCEPT | [CPU 4](held4.json), [CPU 9](held9.json) | Review before merging |

## Scope and decision

Reviewers can compare these three exact [product revisions][history].
[The design](protocol.md) and [the correction](revision.md) preceded
their respective runs. Each revision uses the same local Git executable.
The separate benchmark [driver](../../../tests/benchmarks/handbook_load.py)
remained at `8bc7bf730e9ea313efb180fc7566b45e76128aa4`.

| Revision | Commit | Metadata calls per source |
| --- | --- | --- |
| A | [`9226100f`][base] | One per file |
| B | [`813d3fde`][first] | One per group of up to 32 paths |
| C | [`2241f017`][current] | Same groups, single files for sources containing `.md/` |

The loader still validates paths and uses [literal Git listings][tree].
Only named files at one pinned commit in one source share a command. The
loader reads one blob per file in configuration order. It creates no new
cache, index, thread, model request, service, migration or setting. A five-second
metadata timeout now covers the group. Slow storage remains untested.

The [first timing](rejected4.json) passed, but Git can include an unlisted
sibling when both a directory and a child are selected. The original loader
reported the earlier invalid file. B reported a tree mismatch before reading
that file. Both refused. We stopped B before replication or confirmation.
A directory that is selectable as a file must itself end in `.md`. C therefore
conservatively uses single listings for the whole affected source.

```mermaid
flowchart TD
    A[Freeze workload and gates] --> B[Group tree listings]
    B --> D[Reject changed diagnostic]
    D --> C[Keep single reads for Markdown directories]
    C --> F[Compare 64 files twice]
    C --> G[Check order and failed reloads]
    F --> H[Confirm on 256 new files twice]
    G --> H
    H --> P[Separate runtime review]
```

## Timings across both panels

Engineers can use these times in milliseconds to check absolute savings.
Each row contains 24 paired samples. In every row C won all 24 pairs.
The saving is the median of the individual paired time reductions. The
95% intervals resample whole pairs 10,000 times. The p95 is the second
slowest sample. See the [control table](controls.md) for the other 24 cells.

| Panel and CPU | Operation | Median A → C | p95 A → C | Saving | 95% interval (%) |
| --- | --- | ---: | ---: | ---: | ---: |
| [dev4](dev4.json) | startup | 326.4 → 178.5 | 365.1 → 190.3 | 45.74% | 45.13 to 46.94 |
| [dev4](dev4.json) | unchanged | 326.4 → 176.0 | 367.8 → 196.3 | 46.41% | 45.12 to 47.40 |
| [dev4](dev4.json) | changed | 325.9 → 177.2 | 370.7 → 195.7 | 45.84% | 44.76 to 46.88 |
| [dev9](dev9.json) | startup | 328.5 → 180.0 | 348.3 → 201.4 | 44.76% | 44.09 to 44.98 |
| [dev9](dev9.json) | unchanged | 328.5 → 182.2 | 367.3 → 201.4 | 44.67% | 43.53 to 45.63 |
| [dev9](dev9.json) | changed | 329.5 → 179.0 | 359.8 → 199.0 | 44.82% | 43.93 to 46.17 |
| [held4](held4.json) | startup | 1304.2 → 707.0 | 1402.5 → 771.1 | 45.92% | 44.17 to 47.24 |
| [held4](held4.json) | unchanged | 1303.8 → 700.6 | 1422.5 → 765.1 | 46.38% | 44.99 to 47.67 |
| [held4](held4.json) | changed | 1304.3 → 713.8 | 1419.3 → 755.9 | 46.21% | 44.44 to 46.83 |
| [held9](held9.json) | startup | 1323.7 → 732.2 | 1439.0 → 781.2 | 45.59% | 44.04 to 46.53 |
| [held9](held9.json) | unchanged | 1323.1 → 727.1 | 1420.5 → 801.8 | 45.97% | 44.67 to 46.71 |
| [held9](held9.json) | changed | 1332.9 → 723.8 | 1443.4 → 789.2 | 45.85% | 43.50 to 47.45 |

Development used 64 files in one source (130 → 68 calls). Confirmation
used a new corpus with two spaces, three sources and 128, 65 and 63 files.
Each operation still ran six repository and pin checks, read 256 blobs
and indexed 4,096 sections. Nine listings replaced 256. Reusing an unchanged
index still requires Morgan to verify and read the pinned inputs.

## Integrity and limits

Maintainers can use the [guard receipts](guards.json) to audit permissions
and recovery independently of timing. A and C passed the same 19 refusal
cases, including six permutations of three competing errors. A valid 35-file
source with a nested Markdown directory needed 72 commands on each arm.
No unlisted sibling was read. Each run matched all expected replies from
24 in-process requests and four reload outcomes. The tests included a
reader, a revoked writer, an unrelated agent and two spaces.

A missing 33rd file kept the previous index and grants while enforcing
revocation. Repairing the list applied the new pin and grants. Reordering
the source changed its order as expected. Queries at two dates returned
different decision versions. A separate offline suite passed 31 tests on
A and 42 on C, including 11 added tests. The 11 also passed on Windows.
The team service itself remains POSIX-only.

The timing harness checks ordered payloads, section lines and five sample
rankings per space, plus separately traced blob sequences. The corpus includes
duplicates, multilingual text, nested files and an unlisted decoy.
It uses fake grants and an unused embedding stub. It never contacts a model.
The two runs used the same physical host and warm filesystem caches. The
findings do not cover cold disks, large blobs, concurrent reloads, other Git
versions, active embedding jobs or end-user requests. Neither persistence
formats nor the retrieval and authorization code changed.

## Reproduction and dependencies

Auditors can [recompute all gates](score.md) in seconds or [replay the
experiment](replay.md) from a clean checkout. For a shallow clone, make
the pinned revisions available first. With the upstream repository as
`origin`, fetching the tested revision with its parents also supplies
the rejected one and the original baseline.

```bash
git fetch --no-tags origin 2241f01704cf9f04e4c357c4d459ed3e0ee1ee23
```

The runtime change stands alone. See the [previous study][prior] for
a different handbook workload and the [earlier postings comparison][postings]
for the cost of retaining additional index structures.

[history]: https://github.com/lazarevtill/Morgan/compare/9226100f5596468749b3f58f12690eca59c704ae...2241f01704cf9f04e4c357c4d459ed3e0ee1ee23
[base]: https://github.com/lazarevtill/Morgan/commit/9226100f5596468749b3f58f12690eca59c704ae
[first]: https://github.com/lazarevtill/Morgan/commit/813d3fdecda735d7b221d1baf117015a09863c0e
[current]: https://github.com/lazarevtill/Morgan/commit/2241f01704cf9f04e4c357c4d459ed3e0ee1ee23
[tree]: https://git-scm.com/docs/git-ls-tree
[prior]: https://github.com/lazarevtill/Morgan/blob/b36086dc18627fd826346d3433afd7b2a2c63ae4/docs/measurements/2027-01-01-han-lookup/README.md
[postings]: ../2026-12-31-handbook-postings/README.md
