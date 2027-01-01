# One fewer evidence read for shallow team previews

Team SDK maintainers can use these results to judge when combining discovery with the
portable read saves time. On multilingual confirmation, B saved **31.00% to 31.94%** on
standard 5- and 17-record graphs. Across all 72 cases the savings were **11.00% and
9.54%**. Standard deep previews slowed by 3.08% and 3.28%. These results cover the
[in-process comparison](shallow-protocol.md) only.

A was `9226100f5596468749b3f58f12690eca59c704ae`. The [candidate](shallow.diff) was B
at `b40aa6306e4d73e8bb13d8f412bd98a634a54283`. Both kept the two bundle checks measured
in the [attribution study](attribution.md).

## Paired preview times

Reviewers can check each width against its own threshold. Each CPU used 12 alternating
AB and BA pairs of fresh workers. Each pair shared one shuffle of the cases. The saving
is the median of `1 - B_total / A_total` over the 12 pairs of block totals.
The 95% intervals use 10,000 resamples of 12 pairs with seed 301 and ranks 250 and 9,750.
The 5- and 17-record groups each cleared 20% with 12 wins and a positive lower bound
in every run. The minimum was ten wins.

The p95 change compares medians of block p95s. Positive means slower. The largest
increase was 4.63%. Among the four control groups the largest increase in median
block total was 3.56% on holdout-4 at 32 records. Both limits were 10%. Latencies
show pooled nearest-rank p50/p95/p99 in milliseconds. The suffix indicates the CPU.

| Run | Records | Saved | 95% interval | Wins / 12 | p95 change | A ms | B ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dev-4 | 1 | -0.49% | -1.61% to 4.88% | 5 | -4.15% | 4.72/5.85/6.58 | 4.69/5.39/5.91 |
| dev-4 | 5 | 32.02% | 30.09% to 34.43% | 12 | -34.05% | 7.66/8.88/9.84 | 5.16/5.83/6.75 |
| dev-4 | 17 | 32.43% | 30.20% to 33.72% | 12 | -35.82% | 9.58/10.82/12.40 | 6.42/7.46/8.73 |
| dev-4 | 32 | -1.45% | -4.04% to 3.15% | 4 | -1.93% | 14.22/17.04/19.52 | 14.08/16.65/19.05 |
| dev-4 | large17 | 1.83% | -0.27% to 3.38% | 7 | -3.30% | 9.80/11.81/13.13 | 9.58/11.00/12.88 |
| dev-4 | large32 | 2.44% | 1.09% to 3.33% | 10 | -9.12% | 14.50/16.79/20.75 | 14.25/15.99/16.63 |
| dev-4 | all | 12.17% | 9.36% to 14.32% | 12 | -1.74% | 9.69/15.41/17.59 | 6.63/15.09/16.85 |
| dev-9 | 1 | -1.47% | -7.38% to 4.55% | 5 | -0.11% | 4.68/5.31/6.17 | 4.77/5.47/6.10 |
| dev-9 | 5 | 32.99% | 28.50% to 35.21% | 12 | -35.87% | 7.63/8.58/9.84 | 5.18/5.88/6.47 |
| dev-9 | 17 | 32.51% | 27.66% to 34.65% | 12 | -30.86% | 9.52/10.58/12.10 | 6.50/7.35/9.02 |
| dev-9 | 32 | 0.24% | -8.45% to 4.15% | 7 | -0.02% | 14.28/15.92/17.42 | 14.31/16.34/19.15 |
| dev-9 | large17 | 0.98% | -5.46% to 7.87% | 7 | -3.98% | 9.83/11.49/13.24 | 9.74/10.83/12.73 |
| dev-9 | large32 | -0.29% | -6.88% to 4.49% | 5 | -2.72% | 14.51/15.99/16.16 | 14.38/16.95/21.82 |
| dev-9 | all | 12.39% | 5.36% to 15.83% | 11 | -0.94% | 9.66/15.15/16.15 | 6.73/15.42/17.74 |
| holdout-4 | 1 | -1.47% | -8.53% to 0.87% | 5 | +1.28% | 4.71/5.48/6.06 | 4.80/6.09/7.20 |
| holdout-4 | 5 | 31.56% | 28.04% to 34.83% | 12 | -28.46% | 7.80/9.59/12.61 | 5.39/6.30/7.06 |
| holdout-4 | 17 | 31.94% | 27.61% to 33.70% | 12 | -32.58% | 10.11/12.04/13.39 | 7.06/8.62/11.33 |
| holdout-4 | 32 | -3.08% | -7.05% to 1.62% | 4 | +2.11% | 15.18/18.10/22.79 | 15.68/19.62/22.43 |
| holdout-4 | large17 | -1.29% | -5.15% to 2.85% | 4 | +4.00% | 10.61/13.29/14.26 | 10.73/12.89/13.72 |
| holdout-4 | large32 | -1.02% | -7.02% to 1.08% | 3 | +3.11% | 15.60/18.22/19.54 | 16.00/19.08/25.65 |
| holdout-4 | all | 11.00% | 6.06% to 13.47% | 10 | +3.02% | 10.27/16.30/18.63 | 7.43/17.24/20.22 |
| holdout-9 | 1 | -0.80% | -5.93% to 1.50% | 5 | +2.41% | 4.67/5.68/6.42 | 4.77/5.73/6.27 |
| holdout-9 | 5 | 31.24% | 27.29% to 32.56% | 12 | -27.73% | 7.78/8.56/10.66 | 5.41/6.29/7.13 |
| holdout-9 | 17 | 31.00% | 26.38% to 33.20% | 12 | -28.09% | 10.10/11.16/12.84 | 7.05/8.16/9.14 |
| holdout-9 | 32 | -3.28% | -6.76% to 1.60% | 3 | +4.43% | 15.32/17.59/20.44 | 15.68/17.69/19.78 |
| holdout-9 | large17 | -2.21% | -5.77% to -0.44% | 3 | +2.37% | 10.63/11.78/13.30 | 10.66/12.53/14.93 |
| holdout-9 | large32 | -1.32% | -5.83% to 2.09% | 5 | +4.63% | 15.76/19.82/21.98 | 16.02/18.36/22.44 |
| holdout-9 | all | 9.54% | 6.54% to 12.44% | 11 | +3.73% | 10.29/16.27/19.71 | 7.35/16.79/18.18 |

Small groups have noisy tails. At 8 or 16 calls per block the block p95 is the
maximum. Pooled p99 is the slowest of 96 or second slowest of 192. For example, the
holdout-4 singleton pooled p95 rose from 5.48 to 6.09 ms while the median block p95
rose 1.28%. On the 32-record large-root control, p99 rose from 19.54 to 25.65 ms
in that run. The holdout-9 large17 interval fell entirely below zero. All samples remain.

## Eligibility and traffic

SDK developers can use these counts to distinguish a saved read from a repeated root.
Each block covered two synthetic spaces with 56 standard previews and 16 controls
with 9,000-character root bodies (large17 and large32). Each derived graph was queried
with and without a selected leaf. B read root plus direct sources together for derived
roots of at most 3,072 encoded UTF-8 bytes. All 32 standard shallow cases dropped from
three reads to two. The 16 standard deep cases still needed four reads including a
complete final snapshot. Singleton and large-root plans stayed unchanged.

Eligibility counts cases per block. Traffic totals cover 864 timed previews per arm
per CPU, A to B, excluding headers. Both CPUs agreed. Requests and request bytes
were identical across splits. Responses varied with the ASCII and multilingual bodies.

| Records | Eligible | Requests | Request bytes | Dev response bytes | Holdout response bytes |
| --- | --- | --- | --- | --- | --- |
| 1 | 0/8 | 192 to 192 | 18,432 to 18,432 | 225,504 to 225,504 | 372,744 to 372,744 |
| 5 | 16/16 | 576 to 384 | 150,720 to 92,928 | 2,184,720 to 1,361,544 | 3,518,640 to 2,157,648 |
| 17 | 16/16 | 576 to 384 | 487,104 to 261,120 | 7,519,344 to 4,207,056 | 12,431,088 to 6,803,016 |
| 32 | 16/16 | 768 to 768 | 909,312 to 928,704 | 13,969,008 to 14,216,208 | 23,504,880 to 23,911,776 |
| large17 | 0/8 | 288 to 288 | 243,552 to 243,552 | 5,450,640 to 5,450,640 | 8,988,624 to 8,988,624 |
| large32 | 0/8 | 384 to 384 | 454,656 to 454,656 | 8,726,400 to 8,726,400 | 14,337,552 to 14,337,552 |
| all | 48/72 | 2,784 to 2,400 | 2,263,776 to 1,999,392 | 38,075,616 to 34,187,352 | 63,153,528 to 56,571,360 |

The largest extra deep response cost per preview was 1,451 bytes on development
and 2,684 on confirmation. No increase exceeded 2.10%. A veto required growth
above both 4,096 bytes and 10%.

## Observation cutoff and controlled checks

Integrators should use the complete portable read to interpret what a preview records.
B can finish that read one request earlier on a shallow graph. A correction or grant
withdrawal after B's observation can precede A's third read. Every attempted read
still requires authorization. A successful preview confers no transfer or execution rights.

The [controlled reader](shallow-guard.py.txt) checked each planned call and reconstructed
successful results from the final read. Each arm returned 19 previews with both bundle
checks and four compact resolutions. Cases included withdrawal at each attempted read,
wrong space, changed namespace and roots, invalid or missing descendants, shared ancestors,
cycles, truncation, stale previews, conflicted and historical records and the 3,072/3,073
byte boundary.

| Trace | Cases | Successful | Denied | Refused | Reads | Portable reads |
| --- | --- | --- | --- | --- | --- | --- |
| [A](guard-A.json) | 94 | 23 | 17 | 54 | 266 | 66 |
| [B](guard-B.json) | 95 | 23 | 16 | 56 | 239 | 105 |

B has one fewer shallow withdrawal point and two extra deep probe refusals for a missing
or changed root. The traces therefore have different lengths and hashes. These scripted
checks supplement the timed authenticated service calls.

## Receipts and scope

Reproducers can use these receipts to separate resource costs from time inside the SDK.
The [runner](../../../tests/benchmarks/shallow_preview.py) at
`9dfa49f174b7ffbc9cbea8c1779cc2507bea0969` used four warmups per standard width,
then measured complete previews with a monotonic nanosecond clock. Service UTC
advanced from one anchor per reader using monotonic elapsed time. Outside the timer,
the runner checked requests, exact responses, observation windows, namespace, ordered
references, selected rows and digests. Database and space ledger hashes stayed unchanged
within each run. Both arms agreed on normalized answers within each run. Fixture hashes
matched by split across CPUs. Answer hashes differed because each run retained its
own deployment namespace and record timestamps in the comparison.

| Receipt | Seed | Elapsed s | Peak RSS KiB | Scratch bytes |
| --- | --- | --- | --- | --- |
| [dev-4](shallow-dev-4.json) | 12919 | 47.50 | 66,756 | 11,562,584 |
| [dev-9](shallow-dev-9.json) | 12919 | 37.15 | 66,744 | 11,562,584 |
| [holdout-4](shallow-holdout-4.json) | 13729 | 40.07 | 72,016 | 14,497,105 |
| [holdout-9](shallow-holdout-9.json) | 13729 | 42.64 | 72,028 | 14,497,105 |

Each run used one core on the same Ryzen AI Max+ 395 under Linux on WSL2, CPython
3.12.3 with hash seed zero, SQLite 3.45.1, sqlite-vec 0.1.9, HTTPX 0.29.0, Starlette
1.11.2 and Pydantic 2.14.4. Limits were 600 seconds, 512 MiB RAM and 100 MiB scratch
per run. The intervals describe repeated timings on fixed workloads. Network latency,
concurrent changes and other hosts fall outside this measurement.
