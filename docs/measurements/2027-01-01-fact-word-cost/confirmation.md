# Early stopping in keyword fact recall

Memory maintainers can use these measurements to judge the cost of scoring facts after
the [dense-prefix veto](collisions.md) rejected the first grouped scorer. D passed the
[revision protocol](early-stop-protocol.md). On the two confirmation sets it saved
**49.80% to 53.67%** of primary recall time against A and **17.42% to 20.38%** against B.
Some small-scope queries had slower tails.

| Arm | Revision | Comparison |
| --- | --- | --- |
| A | `9226100f5596468749b3f58f12690eca59c704ae` | Sort each word pair by length |
| B | `3aaf3edba1bcd4ac177c04c5278ae2b7b6850ba7` | Direct membership and prefix checks |
| D | `6ed58628df38266c8f2ffb025b3a95746f2cedca` | Group by four initial code points, skip matched terms and stop at a complete match |

The [revised runner](early-runner.diff) puts D, the only eligible candidate, in slot C.
The [earlier timings](results.md) cover the original C.

## Paired time savings

Reviewers can compare all 12 paired blocks per run against the [original gates](protocol.md).
Each entry gives the median fraction saved on primary block totals, its 95% bootstrap
interval and wins. The suffix identifies the CPU. Each interval uses 10,000 resamples
of 12 whole pairs, seed 301 and ranks 250 and 9,750 of the sorted medians.

| Receipt | B against A | D against A | D against B |
| --- | --- | --- | --- |
| [dev-4](early-dev-4.json) | 40.62% (38.43% to 42.45%) 12/12 | 52.39% (50.81% to 55.87%) 12/12 | 20.99% (19.04% to 23.24%) 11/12 |
| [dev-9](early-dev-9.json) | 39.88% (38.21% to 45.22%) 12/12 | 50.32% (44.68% to 55.59%) 12/12 | 15.05% (5.77% to 23.13%) 12/12 |
| [synthetic-4](early-synthetic-4.json) | 39.86% (37.76% to 42.74%) 12/12 | 51.03% (47.12% to 54.21%) 12/12 | 17.42% (12.82% to 20.60%) 12/12 |
| [synthetic-9](early-synthetic-9.json) | 40.91% (37.32% to 42.38%) 12/12 | 53.67% (51.70% to 54.62%) 12/12 | 20.38% (18.40% to 23.20%) 12/12 |
| [fresh-4](early-fresh-4.json) | 38.88% (33.82% to 39.74%) 12/12 | 49.80% (48.39% to 54.83%) 12/12 | 19.92% (14.58% to 24.74%) 12/12 |
| [fresh-9](early-fresh-9.json) | 37.49% (34.79% to 38.82%) 12/12 | 50.20% (49.37% to 51.25%) 12/12 | 19.52% (18.44% to 23.45%) 12/12 |

D exceeded the 20% median requirement against A with positive medians per hash seed,
12 wins and positive lower bounds throughout. Against B the median had to reach 10%
with a positive lower bound. The dev-9 interval extended below 10%. D lost to B once,
in dev-4 block 7, order ABD, at 783.90 ms against 767.09 ms.

Development repeated 48 FreebaseQA questions over 944 facts. Both development runs
matched the earlier response digests before D was frozen. Synthetic confirmation used
48 queries and 1,024 generated facts with seed 19793. Fresh confirmation retained the
944 facts and took one question from each of 48 components absent from the timed
development questions. The [ranking study](https://github.com/lazarevtill/Morgan/pull/203)
had already used that question pool. Both confirmations reused the same 24 controls
with 64 facts per owner and project. All arms and CPUs agreed on ordered response
digests within each set and panel.

## Latency and memory

Performance engineers can check both the registered limits and slower individual tails.
Each hash seed (0 and 301) used all six orders of A, B and D.
Each worker warmed up four times per panel. Latencies are pooled nearest-rank p50/p95/p99
in milliseconds over 576 primary or 288 control calls per arm per run. Only top-eight
keyword gate calls were timed.

Peak is the median of the 12 block medians of traced Python allocations on the first
eight unshuffled probes per panel, measured separately. Native memory falls outside
tracing. RSS is the maximum worker value per arm. Ratios divide each arm's median
block p95, peak and control total by A's corresponding value. All were below 1.10.

| Run | Arm | Primary ms | Peak KiB | p95/peak ratios | Control ms | Peak KiB | p95/peak/total ratios | RSS KiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dev-4 | A | 25.16/45.60/57.51 | 2275.22 | 1.0000/1.0000 | 2.60/4.22/4.47 | 174.03 | 1.0000/1.0000/1.0000 | 58000 |
| dev-4 | B | 15.02/24.23/37.51 | 2275.22 | 0.5292/1.0000 | 2.39/3.99/5.64 | 174.03 | 0.8858/1.0000/0.9168 | 58196 |
| dev-4 | D | 11.68/19.59/35.82 | 2276.28 | 0.3034/1.0005 | 2.52/4.14/4.86 | 174.45 | 0.8731/1.0024/0.9289 | 58100 |
| dev-9 | A | 24.26/43.83/54.59 | 2275.22 | 1.0000/1.0000 | 2.64/4.29/4.89 | 174.03 | 1.0000/1.0000/1.0000 | 58080 |
| dev-9 | B | 14.60/22.26/34.59 | 2275.22 | 0.5287/1.0000 | 2.23/3.86/5.05 | 174.03 | 0.8890/1.0000/0.9348 | 58036 |
| dev-9 | D | 11.66/19.59/40.03 | 2276.28 | 0.3360/1.0005 | 2.50/4.25/5.84 | 174.45 | 0.9307/1.0024/0.9670 | 58044 |
| synthetic-4 | A | 25.79/39.86/50.89 | 2498.80 | 1.0000/1.0000 | 2.52/4.29/4.59 | 174.17 | 1.0000/1.0000/1.0000 | 58556 |
| synthetic-4 | B | 15.94/22.42/36.36 | 2498.80 | 0.5118/1.0000 | 2.20/3.56/3.92 | 174.17 | 0.8329/1.0000/0.8755 | 58500 |
| synthetic-4 | D | 12.77/18.70/33.93 | 2499.20 | 0.4040/1.0002 | 2.34/3.81/4.35 | 174.59 | 0.8695/1.0024/0.9001 | 58500 |
| synthetic-9 | A | 25.06/39.52/47.17 | 2498.80 | 1.0000/1.0000 | 2.42/4.01/4.43 | 174.17 | 1.0000/1.0000/1.0000 | 58372 |
| synthetic-9 | B | 15.34/20.92/34.25 | 2498.80 | 0.5102/1.0000 | 2.11/3.48/3.78 | 174.17 | 0.8710/1.0000/0.9313 | 58356 |
| synthetic-9 | D | 11.98/15.40/27.99 | 2499.20 | 0.3645/1.0002 | 2.09/3.53/3.95 | 174.59 | 0.8797/1.0024/0.9264 | 58372 |
| fresh-4 | A | 22.09/37.58/42.04 | 2275.15 | 1.0000/1.0000 | 2.46/4.00/4.38 | 174.17 | 1.0000/1.0000/1.0000 | 58100 |
| fresh-4 | B | 13.62/21.39/28.74 | 2275.15 | 0.5128/1.0000 | 2.05/3.55/3.91 | 174.17 | 0.8545/1.0000/0.8844 | 58024 |
| fresh-4 | D | 10.79/13.64/27.76 | 2276.11 | 0.3137/1.0004 | 2.21/3.70/4.16 | 174.59 | 0.8645/1.0024/0.9118 | 58204 |
| fresh-9 | A | 22.73/37.91/41.44 | 2275.15 | 1.0000/1.0000 | 2.45/4.10/4.44 | 174.17 | 1.0000/1.0000/1.0000 | 58004 |
| fresh-9 | B | 14.30/20.36/32.06 | 2275.15 | 0.5140/1.0000 | 2.41/3.99/4.90 | 174.17 | 0.9422/1.0000/0.9644 | 58204 |
| fresh-9 | D | 11.34/12.92/27.48 | 2276.11 | 0.3159/1.0004 | 2.23/3.77/4.53 | 174.59 | 0.9056/1.0024/0.9431 | 58156 |

D's pooled control p99 rose from 4.47 to 4.86 ms on dev-4, 4.89 to 5.84 ms on dev-9
and 4.44 to 4.53 ms on fresh-9. B also exceeded A on these three control p99s.
With 288 observations the third slowest call sets p99. The registered tail limit
applied to median block p95. D's median control total exceeded B's on four runs.

## Setup and limits

Operators can use these [replay instructions](replay.md) to separate database setup from
the whole run. The host was a Ryzen AI Max+ 395 running Linux under WSL2 with Python
3.12.3, SQLite 3.45.1 and sqlite-vec 0.1.9. Elapsed time and peak RSS cover the full run.

| Run | Primary s / KiB | Control s / KiB | Elapsed s | Maximum RSS KiB |
| --- | --- | --- | --- | --- |
| dev-4 | 1.033 / 612 | 0.527 / 380 | 79.52 | 58196 |
| dev-9 | 1.144 / 612 | 0.715 / 380 | 75.77 | 58080 |
| synthetic-4 | 0.889 / 608 | 0.502 / 380 | 77.89 | 58556 |
| synthetic-9 | 0.969 / 608 | 0.564 / 380 | 75.38 | 58372 |
| fresh-4 | 0.844 / 612 | 0.532 / 380 | 69.27 | 58204 |
| fresh-9 | 0.998 / 612 | 0.558 / 380 | 74.57 | 58204 |

The intervals quantify timing variation on fixed questions on one host. These runs used
no inference and establish neither answer quality nor deployment-wide savings.
