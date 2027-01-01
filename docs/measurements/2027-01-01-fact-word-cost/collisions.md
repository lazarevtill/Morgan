# Dense prefix collisions in fact recall

Core maintainers can use these two vetoes to see where grouping query words adds work.
**Reject C** despite its [primary results](results.md). On both CPUs the query `user`
took about 31% longer with 16 facts listing 128 identifiers each. **D clears this veto**
and remains eligible for the separate [primary gates](protocol.md).

The [collision protocol](collision-protocol.md) was added after primary testing began
and frozen before these timings. It allowed rejection only, with no fallback selection.
Baseline A (`9226100f5596468749b3f58f12690eca59c704ae`) stops at the first match for each
query word. C (`1978f0c7b97fac6f51b9a10d61297c57d815d593`) groups terms by four initial
code points and keeps checking a matched stem against more identifiers.
The [revision protocol](early-stop-protocol.md) allowed one change. D
(`6ed58628df38266c8f2ffb025b3a95746f2cedca`) skips matched terms within a fact and stops
once all terms match. The [revised driver](early-runner.diff) records D in slot C.

## How to read the timings

Reviewers can check the threshold against each arm's eight blocks of keyword-only gate calls.
Fresh workers alternated baseline and candidate order for hash seeds 0 and 301. Each case
had four warmups and 24 timed calls per worker, or 192 timed calls per arm and CPU.
C covered 15 cases (2,880 calls), D covered 16 (3,072). Each used its own paired baseline.
Ordered memory digests, reasons and abstentions agreed across workers and CPUs for every
case, including all 15 cases common to both experiments. Each recall had eight slots.

For each arm take the median of block means and separately the median of block p95s
(rank 23 of 24). Compare these medians using unrounded values. A veto requires the same
case and metric to exceed A by **both 10% and 0.1 ms per call on both CPUs**.

## Dense cases and controls

Performance reviewers can compare the 16-fact cases below to distinguish early exits from
searches that must continue. Each fact listed `user0000` through `user0127`. Stem means
`user`, mixed means `user profile` and exact asks for the full list. D adds `user userzzzz`
as a partial match. Its second term shares the prefix but never matches, so the scorer
must keep searching. All times are milliseconds per call. Positive changes mean slower.

| Arm | CPU | Query | Mean A to arm | Change ms | Change % | p95 A to arm | Change ms | Change % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C | 4 | stem | 0.9309 to 1.2175 | +0.2867 | +30.80% | 1.0136 to 1.2904 | +0.2769 | +27.31% |
| C | 4 | mixed | 1.4474 to 1.2085 | -0.2388 | -16.50% | 1.5106 to 1.2795 | -0.2310 | -15.29% |
| C | 4 | exact | 32.6236 to 20.8845 | -11.7391 | -35.98% | 33.4605 to 21.5436 | -11.9169 | -35.61% |
| C | 9 | stem | 0.9717 to 1.2701 | +0.2984 | +30.70% | 1.0697 to 1.3448 | +0.2751 | +25.72% |
| C | 9 | mixed | 1.4905 to 1.2655 | -0.2250 | -15.10% | 1.5680 to 1.3431 | -0.2249 | -14.34% |
| C | 9 | exact | 33.4147 to 21.9911 | -11.4236 | -34.19% | 34.5267 to 22.5473 | -11.9794 | -34.70% |
| D | 4 | stem | 0.9860 to 1.0008 | +0.0149 | +1.51% | 1.0596 to 1.0961 | +0.0365 | +3.44% |
| D | 4 | mixed | 1.5443 to 1.2277 | -0.3167 | -20.50% | 1.6293 to 1.3128 | -0.3165 | -19.43% |
| D | 4 | exact | 35.4225 to 16.2213 | -19.2012 | -54.21% | 37.5376 to 16.7726 | -20.7650 | -55.32% |
| D | 4 | partial | 1.5800 to 1.4296 | -0.1504 | -9.52% | 1.6555 to 1.5499 | -0.1055 | -6.37% |
| D | 9 | stem | 1.0052 to 0.9616 | -0.0436 | -4.34% | 1.1049 to 1.0519 | -0.0530 | -4.79% |
| D | 9 | mixed | 1.5904 to 1.1793 | -0.4111 | -25.85% | 1.6529 to 1.2595 | -0.3934 | -23.80% |
| D | 9 | exact | 36.7158 to 15.4295 | -21.2863 | -57.98% | 40.8621 to 16.2275 | -24.6346 | -60.29% |
| D | 9 | partial | 1.5469 to 1.3833 | -0.1636 | -10.57% | 1.6292 to 1.4740 | -0.1552 | -9.53% |

Only C's dense stem crossed both limits, for both metrics. No case crossed both limits on
just one CPU. Controls covered empty scopes and one fact with 1, 64 or 128 identifiers.
Four other increases crossed 10% alone.

- C on CPU 4 raised stem p95 with one 128-identifier fact by 10.56% (0.0378 ms).
- C on CPU 9 raised empty-scope p95 by 10.40% (0.0503 ms) for the full list and
  11.40% (0.0296 ms) for the stem.
- D on CPU 4 raised empty-scope stem mean by 14.89% (0.0303 ms). CPU 9 fell 17.26%.

## Receipts and limits

Reproducers can inspect all samples and resource costs for these fixed synthetic cases.
Both CPUs were on one host with Python 3.12.3, SQLite 3.45.1 and sqlite-vec 0.1.9.
These checks measure latency on repeated queries and establish no answer quality gain.

| Receipt | Wall seconds | Peak RSS KiB |
| --- | --- | --- |
| [C on CPU 4](collisions-4.json) | 21.85 | 51,312 |
| [C on CPU 9](collisions-9.json) | 22.63 | 51,192 |
| [D on CPU 4](early-collisions-4.json) | 19.95 | 51,312 |
| [D on CPU 9](early-collisions-9.json) | 19.86 | 51,264 |
