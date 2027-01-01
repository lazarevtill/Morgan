# Keep the existing revision clock

Storage maintainers can use this [development screen](protocol.md) to rule out two changes
to timestamp checks. **Reject D and I.** Both missed the 20% whole-recall target on both
CPUs. No production implementation, combined optimization or holdout run followed.

| HYPOTHESIS | OWNER | BASELINE | CANDIDATE | DATASET | QUALITY DELTA | COST DELTA | SECURITY | INDEPENDENT REPRODUCTION | DECISION | EVIDENCE | NEXT STEP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Avoid repeated statement preparation | Storage | A | D registers once per connection | Synthetic families, seed 28411 | Same ordered responses | 19.28% / 16.20% saved | Scoped fixtures matched | CPU 9 repeated failure | REJECT | [CPU 4](cpu4.json), [CPU 9](cpu9.json) | Keep existing registration |
| Compute exact microseconds directly | Storage | A and simpler B | I uses integer arithmetic | Same families | Same ordered responses | 17.13% / 18.85% saved vs A | Scoped fixtures matched | CPU 9 repeated failure | REJECT | [CPU 4](cpu4.json), [CPU 9](cpu9.json) | Retain interval division |

## What the controls isolate

Database engineers can compare each change with unchanged Morgan (A).
Replacing an existing function in [SQLite 3.45.1][sql]
expires prepared statements when no virtual machine is active and can otherwise return
`SQLITE_BUSY`. After warmup, 32 resolver constructions in a separate probe produced
32 registrations and 32 preparations of an unrelated SELECT for A, B and I. D produced
zero of each with default caching. Disabling caching restored all 32 preparations for D.
This isolates the cache effect. Whole calls still include ranking and eligibility.

B reuses the epoch and microsecond unit. [CPython 3.12.3][py] converts both intervals
to microseconds before floor division. I instead combines days, seconds and microseconds
as integers. Both keep parsing and UTC normalization. Only the SQL callback changes.

## Paired comparisons

Reviewers can check each CPU separately. Each size column gives keyword then hybrid
median paired savings on block totals. D uses 64 and 512 rows. I uses 512 and 4,096.
B against A is a descriptive calculation on I's sizes from the same raw blocks.

| CPU | Comparison | Mean | Wins / 8 | 95% interval | 64 | 512 | 4,096 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4 | D vs A | 19.28% | 8 | 14.00% to 24.49% | 23.73% / 24.66% | 17.41% / 11.31% | 1.04% / 1.95% |
| 4 | B vs A | 17.01% | 8 | 13.18% to 24.78% | 3.55% / 9.38% | 13.39% / 14.40% | 20.53% / 19.70% |
| 4 | I vs A | 17.13% | 7 | 10.30% to 22.06% | 1.70% / 10.17% | 16.74% / 8.53% | 21.81% / 21.44% |
| 4 | I vs B | -1.56% | 3 | -13.99% to 8.98% | 3.50% / -0.53% | 0.49% / -9.21% | 0.81% / 1.66% |
| 9 | D vs A | 16.20% | 8 | 8.83% to 17.72% | 19.70% / 23.34% | 15.87% / 5.89% | -7.36% / 2.42% |
| 9 | B vs A | 17.67% | 8 | 7.46% to 23.50% | 2.17% / 3.55% | 13.96% / 14.20% | 20.80% / 21.74% |
| 9 | I vs A | 18.85% | 8 | 7.10% to 24.57% | 3.30% / 6.84% | 15.39% / 15.55% | 21.26% / 23.20% |
| 9 | I vs B | 2.10% | 5 | -15.50% to 12.31% | -5.00% / 3.33% | 1.75% / 2.47% | 0.93% / 3.24% |

The threshold applies to the mean of four primary cell medians. Wins and intervals
use each block's mean across those cells. Intervals estimate the median of those means
by resampling eight whole blocks 10,000 times with seed 301, taking ranks 250 and 9,750.
Every primary cell median had to be positive, with seven winning blocks and a positive
lower bound. I also needed 5% against B. It missed all three aggregate requirements
against B on both CPUs and lost 9.21% on CPU 4 at 512 hybrid.

All six cells had a 10% limit on increases in median block total and median block p95,
checked again on the four lexical miss calls per block. Three p95 checks failed.

- CPU 4, I vs B, 512 hybrid rose 10.45% from 4.406 to 4.866 ms.
- CPU 9, D vs A, 4,096 keyword rose 15.67% from 13.596 to 15.727 ms.
- CPU 9, I vs A, 64 keyword misses rose 10.62% from 0.297 to 0.328 ms.

## Absolute cost and scope

Reproducers can use the [replay guide](replay.md) to inspect pooled nearest-rank
p50/p95/p99 in milliseconds. Each cell has 256 timed calls per arm and CPU. Eight
balanced blocks used fresh workers with eight warmups and two passes over 16 queries.
The timer covered only `MemoryGate.recall`. All outliers remain.

| CPU | Rows and mode | A | D | B | I |
| --- | --- | --- | --- | --- | --- |
| 4 | 64 keyword | 1.161/2.421/19.284 | 0.609/2.085/23.442 | 0.933/2.361/20.097 | 1.067/2.288/21.417 |
| 4 | 64 hybrid | 2.195/3.026/3.272 | 1.568/2.048/2.195 | 1.945/2.364/2.520 | 1.979/2.753/2.994 |
| 4 | 512 keyword | 2.252/2.894/3.004 | 1.833/2.414/2.512 | 1.887/2.459/2.621 | 2.002/3.566/4.150 |
| 4 | 512 hybrid | 4.498/5.419/5.815 | 3.998/4.797/5.296 | 3.780/4.539/4.712 | 3.921/5.645/6.510 |
| 4 | 4096 keyword | 11.622/15.574/19.042 | 11.469/14.644/15.438 | 9.164/11.171/11.783 | 9.077/14.384/17.664 |
| 4 | 4096 hybrid | 23.882/34.951/39.002 | 24.047/29.523/31.336 | 19.333/24.604/29.340 | 19.304/26.619/37.199 |
| 9 | 64 keyword | 1.025/2.071/16.825 | 0.735/2.109/17.730 | 1.030/2.377/17.400 | 1.105/2.123/21.941 |
| 9 | 64 hybrid | 2.201/2.803/2.976 | 1.630/2.119/2.211 | 2.012/2.442/2.672 | 2.008/2.598/3.449 |
| 9 | 512 keyword | 2.303/2.908/3.080 | 1.891/2.446/2.570 | 1.962/2.543/3.041 | 2.041/2.812/3.500 |
| 9 | 512 hybrid | 4.579/5.830/7.645 | 4.318/5.539/6.377 | 3.980/5.281/6.093 | 3.844/5.534/7.950 |
| 9 | 4096 keyword | 11.752/16.599/18.991 | 12.523/15.833/17.527 | 9.171/13.691/16.583 | 9.044/13.302/17.264 |
| 9 | 4096 hybrid | 24.948/31.047/34.530 | 24.473/31.061/33.209 | 19.253/24.107/36.681 | 18.980/22.666/33.011 |

The [driver](../../../tests/benchmarks/effective_cost.py) at
`6efe2f0fb419435fc370b29ffd0dc6c84e792979` tested Morgan
`9226100f5596468749b3f58f12690eca59c704ae` on one host with Python 3.12.3,
SQLite 3.45.1 and sqlite-vec 0.1.9. CPU 4 took 71.01 seconds at 62,868 KiB peak RSS.
CPU 9 took 70.80 seconds at 62,796 KiB. Hybrid used a local 16-dimensional fake embedder.
No inference or real-world quality comparison was involved.

See the [previous ledger][prior] for earlier work.

```mermaid
flowchart LR
  A[Family fixture] --> B[Four arms] --> C[Two CPUs] --> D[Stop before confirmation]
```

Each size included 32 extra rows from another project and 32 from another owner.
Query-only runs checked eligibility, forks, merges, future boundaries and quarantine.
Input, lineage and response hashes matched across CPUs. These tests do not establish
broader authorization or recovery guarantees. Investigate 64-row keyword tails separately.

[sql]: https://github.com/sqlite/sqlite/blob/version-3.45.1/src/main.c#L1869-L1883
[py]: https://github.com/python/cpython/blob/v3.12.3/Modules/_datetimemodule.c#L1934-L1947
[prior]: https://github.com/lazarevtill/Morgan/blob/8d782dd2e679ebc0b42da8c38c516456c38e1053/docs/measurements/2027-01-01-preview-cost/README.md
