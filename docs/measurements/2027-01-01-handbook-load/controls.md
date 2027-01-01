# Small controls and memory use

Operators with a single file or many small sources can use these controls
to judge the overhead of grouping. The one-file source still needed four Git
commands and the sixteen one-file sources still needed 64. Neither benefited
from fewer listings. The [main comparison](README.md) addresses larger sources.

## Timing changes where call counts were identical

Reviewers can inspect the change in median time and nearest-rank p95 for
each set of 24 observations. Entries give C minus A in milliseconds and
the relative difference. Positive values mean the change took longer.
The greatest increase in p95 was 13.49 ms (8.28%) for the unchanged
16-source reload on CPU 4 in confirmation. The largest percentage increase
was 9.64% (1.24 ms) on one-file startup on CPU 9 in development. Every
cell stayed within [the original limits](protocol.md).

| Receipt | Sources | Operation | Median change | p95 change |
| --- | --- | --- | ---: | ---: |
| dev4 | one | startup | 0.75 (7.13%) | -0.31 (-2.55%) |
| dev4 | one | unchanged | 0.06 (0.69%) | -0.30 (-2.68%) |
| dev4 | one | changed | 0.22 (2.36%) | 0.65 (5.74%) |
| dev4 | sixteen | startup | 2.65 (1.74%) | 4.02 (2.45%) |
| dev4 | sixteen | unchanged | 2.97 (1.94%) | -3.41 (-1.93%) |
| dev4 | sixteen | changed | 1.66 (1.08%) | -2.26 (-1.30%) |
| dev9 | one | startup | -0.22 (-1.96%) | 1.24 (9.64%) |
| dev9 | one | unchanged | 0.25 (2.62%) | -0.02 (-0.14%) |
| dev9 | one | changed | 0.74 (7.97%) | 0.89 (8.08%) |
| dev9 | sixteen | startup | 3.15 (2.01%) | -2.64 (-1.52%) |
| dev9 | sixteen | unchanged | 1.22 (0.78%) | 0.55 (0.32%) |
| dev9 | sixteen | changed | -0.90 (-0.58%) | 2.58 (1.49%) |
| held4 | one | startup | -0.03 (-0.25%) | -0.11 (-0.84%) |
| held4 | one | unchanged | -0.39 (-3.98%) | -0.25 (-2.27%) |
| held4 | one | changed | -0.18 (-1.84%) | -0.10 (-0.88%) |
| held4 | sixteen | startup | 0.90 (0.58%) | -1.41 (-0.84%) |
| held4 | sixteen | unchanged | 2.36 (1.56%) | 13.49 (8.28%) |
| held4 | sixteen | changed | 0.83 (0.54%) | 0.53 (0.31%) |
| held9 | one | startup | 0.02 (0.19%) | 0.77 (5.87%) |
| held9 | one | unchanged | 0.00 (0.01%) | -0.44 (-3.83%) |
| held9 | one | changed | -0.08 (-0.83%) | -0.01 (-0.10%) |
| held9 | sixteen | startup | -0.69 (-0.44%) | -5.36 (-2.99%) |
| held9 | sixteen | unchanged | 0.03 (0.02%) | -12.61 (-7.03%) |
| held9 | sixteen | changed | -0.49 (-0.31%) | -2.24 (-1.29%) |

## Process memory and run costs

Reproducers can budget for both arms using the entire worker's peak resident
memory. This includes the controls and correctness checks and does not isolate
the index. Peak resident memory rose by at most 144 KiB across all four runs.
Elapsed time covers the driver and children. Peak temporary disk use was
not measured. No model downloads, inference calls or external data were needed.

| Receipt | Worker peak A → C (KiB) | Wall time (s) | Peak from GNU time (KiB) |
| --- | ---: | ---: | ---: |
| [dev4](dev4.json) | 62,116 → 62,144 | 78.95 | 62,520 |
| [dev9](dev9.json) | 62,004 → 62,148 | 79.92 | 62,328 |
| [held4](held4.json) | 74,968 → 74,912 | 186.11 | 75,240 |
| [held9](held9.json) | 74,832 → 74,856 | 192.38 | 75,128 |

The host was a Ryzen AI Max+ 395 with Linux on WSL2. Runs used CPython 3.12.3,
Git 2.43.0 and SQLite 3.45.1 on local Linux storage. Receipts record kernel,
package versions, script digests and fixture identifiers. CPU 9 ran from a
separate checkout and independently checked the scores and workload hashes.
