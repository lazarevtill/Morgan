# Grouping query words passed the primary fact recall comparison

Memory maintainers can use these results to judge the cost of matching words in full
keyword-only recall. C saved **54.44% and 53.27%** against A on synthetic confirmation.
These results cover the [primary protocol](protocol.md) only. Both runs of the
[separate collision test](collisions.md) rejected C for a repeatable slowdown.

| Arm | Revision | How matching works |
| --- | --- | --- |
| A | `9226100f5596468749b3f58f12690eca59c704ae` | Sort word pairs by length |
| B | `3aaf3edba1bcd4ac177c04c5278ae2b7b6850ba7` | Check membership and compare prefixes directly |
| C | `1978f0c7b97fac6f51b9a10d61297c57d815d593` | Group query terms by four code points before exact and prefix checks |

## Paired time savings

Reviewers can compare all 12 blocks per run. Each entry gives median paired savings
on primary block totals, a 95% interval and wins. The number after the split identifies
the CPU. Both CPUs matched on ordered response digests for both panels within each split.

| Receipt | B against A | C against A | C against B |
| --- | ---: | ---: | ---: |
| [dev-4](dev-4.json) | 37.56% (31.77% to 39.07%) 12/12 | 52.32% (50.46% to 55.66%) 12/12 | 27.22% (20.68% to 30.72%) 12/12 |
| [dev-9](dev-9.json) | 42.74% (35.04% to 48.03%) 12/12 | 53.66% (50.07% to 58.47%) 12/12 | 21.31% (15.43% to 24.39%) 12/12 |
| [holdout-4](holdout-4.json) | 41.36% (40.30% to 41.82%) 12/12 | 54.44% (51.39% to 56.96%) 12/12 | 22.67% (18.09% to 26.86%) 12/12 |
| [holdout-9](holdout-9.json) | 42.48% (37.13% to 44.80%) 12/12 | 53.27% (51.78% to 54.80%) 12/12 | 20.44% (17.50% to 25.54%) 11/12 |

Both alternatives cleared the 20% requirement against A with positive medians on
each hash seed and at least ten wins. C cleared the additional 10% requirement against
B. Its only loss was confirmation block 12 on CPU 9, order CBA. C took 847.72 ms
against B's 801.47 ms. Each interval resamples 12 whole pairs 10,000 times with
seed 301 and takes ranks 250 and 9,750 of the sorted medians.

Development sampled 48 questions by hash from 965 on the previously inspected
944-edge FreebaseQA transformation. We froze C before confirmation on 1,024 synthetic
facts and 48 new queries covering misses, exact terms, inflections and shared prefixes.
Each split also ran 24 separate controls at 64 facts per owner and project.

## Latency and allocation limits

Performance engineers can check the 1.10 maximum ratio against A. Each row pools
576 primary and 288 control calls separately for nearest-rank p50/p95/p99 in ms.
Each worker warmed up four times per panel. Each hash seed (0 and 301) used all six
worker orders. The [runner](../../../tests/benchmarks/fact_words.py) timed top-eight
gate calls without setup, validation or tracing.

Peak is the median of 12 block medians of traced Python bytes, shown in KiB.
Each worker traced the first eight original probes separately per panel. Native
allocations fall outside that measure. Ratios compare medians of block p95s,
traced peaks and, for controls only, total time. The pooled p95 can differ from
the median block p95. All ratios passed. RSS is the largest worker value per arm.

| Run | Arm | Primary ms | Peak KiB | p95/peak ratios | Control ms | Peak KiB | p95/peak/total ratios | RSS KiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| dev-4 | A | 23.33/39.17/51.54 | 2275.22 | 1.0000/1.0000 | 2.62/4.27/4.95 | 174.03 | 1.0000/1.0000/1.0000 | 58096 |
| dev-4 | B | 15.07/23.78/35.19 | 2275.22 | 0.5591/1.0000 | 2.13/3.56/3.89 | 174.03 | 0.8777/1.0000/0.8911 | 58200 |
| dev-4 | C | 11.00/14.03/28.57 | 2276.18 | 0.3159/1.0004 | 2.14/3.60/4.04 | 174.36 | 0.8671/1.0019/0.9017 | 58040 |
| dev-9 | A | 26.29/46.37/67.18 | 2275.22 | 1.0000/1.0000 | 2.61/4.42/5.17 | 174.03 | 1.0000/1.0000/1.0000 | 58092 |
| dev-9 | B | 15.20/26.59/43.88 | 2275.22 | 0.5463/1.0000 | 2.51/4.84/7.81 | 174.03 | 0.9056/1.0000/0.8992 | 58144 |
| dev-9 | C | 11.92/16.85/35.62 | 2276.18 | 0.3582/1.0004 | 2.42/3.92/4.76 | 174.36 | 0.8836/1.0019/0.9175 | 58108 |
| holdout-4 | A | 25.84/38.76/49.78 | 2498.37 | 1.0000/1.0000 | 2.34/3.98/4.25 | 174.17 | 1.0000/1.0000/1.0000 | 58396 |
| holdout-4 | B | 15.52/22.50/32.42 | 2498.37 | 0.5160/1.0000 | 2.30/3.68/4.11 | 174.17 | 0.8750/1.0000/0.9231 | 58440 |
| holdout-4 | C | 11.80/16.13/27.51 | 2498.65 | 0.3386/1.0001 | 2.27/3.64/4.09 | 174.49 | 0.8457/1.0019/0.8865 | 58284 |
| holdout-9 | A | 25.67/39.15/49.46 | 2498.37 | 1.0000/1.0000 | 2.51/3.99/5.34 | 174.17 | 1.0000/1.0000/1.0000 | 58404 |
| holdout-9 | B | 15.42/20.66/33.46 | 2498.37 | 0.5092/1.0000 | 2.30/3.80/4.49 | 174.17 | 0.8784/1.0000/0.9260 | 58376 |
| holdout-9 | C | 12.30/20.53/28.68 | 2498.65 | 0.3837/1.0001 | 2.27/3.75/4.14 | 174.49 | 0.8805/1.0019/0.9239 | 58392 |

## Setup and scope

Operators can separate fixture construction from the whole run. Both columns for
database setup give seconds and file size in KiB. The last two columns include setup
and all workers on a Ryzen AI Max+ 395 running Linux under WSL2, Python 3.12.3,
SQLite 3.45.1 and sqlite-vec 0.1.9.

| Run | Primary s / KiB | Control s / KiB | Elapsed s | Maximum RSS KiB |
| --- | ---: | ---: | ---: | ---: |
| dev-4 | 0.907 / 612 | 0.583 / 380 | 73.72 | 58200 |
| dev-9 | 1.175 / 612 | 0.631 / 380 | 81.15 | 58144 |
| holdout-4 | 1.033 / 608 | 0.625 / 380 | 72.75 | 58440 |
| holdout-9 | 1.088 / 608 | 0.566 / 380 | 77.72 | 58404 |

The intervals describe timing variation on fixed workloads on one host. The runs
used no model and cannot establish answer quality or deployment-wide savings.
