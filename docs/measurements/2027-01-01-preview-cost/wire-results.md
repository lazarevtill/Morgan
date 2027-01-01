# Shallow previews with a serialized record limit

SDK maintainers can check the cost of repeating a root during evidence discovery.
**Reject B** despite its [earlier timings](shallow-results.md). It failed the
[byte veto](wire-protocol.md). On confirmation C saved **31.80% to 32.18%** on
standard shallow graphs and **11.28% to 12.82%** overall.

## Why the envelope limit failed

Reviewers can inspect the [quote fixture](escaped.py.txt) to see how JSON escaping
changes the response size. A root with 1,300 literal quotes fit in a 2,804-byte artifact
envelope. Its complete record occupied 6,017 bytes. B repeated it on the second read,
adding **6,146 bytes (39.65%)** to the chain's responses. This exceeded both 4,096 bytes
and 10%. The shallow control had five records. Totals below count response bodies only.

| Receipt | Revision | Chain bytes | Shallow bytes | Shallow reads |
| --- | --- | --- | --- | --- |
| [A](escaped-A.json) | `9226100f5596468749b3f58f12690eca59c704ae` | 15,500 | 8,368 | 3 |
| [B](escaped-B.json) | `b40aa6306e4d73e8bb13d8f412bd98a634a54283` | 21,646 | 5,318 | 2 |
| [C](escaped-C.json) | `c1c0bf635b514211e4e38fe99eb3073dc8f95a26` | 15,500 | 5,318 | 2 |

The [revision](wire.diff) requires both an envelope at most 3,072 UTF-8 bytes and a
complete first-read record at most 3,840 bytes in compact UTF-8 JSON. That reserves
256 bytes for portable response fields and timestamp variation.

## Boundary cases and changing evidence

Integrators can check the byte limit with the [untimed service fixture][fixture].
Each split used 48 previews in one synthetic space. Each width (3, 5, 17 and 32) had
six roots, each previewed with and without a selected leaf. At every width the
3,072-byte envelope and 3,839- and 3,840-byte records qualified. A 3,073-byte envelope,
a 3,841-byte record and an escape-heavy record over 4,096 bytes did not. Development
used quotes and confirmation used backslashes with Japanese text and a newline.

| Receipt | CPU | Reads | Request bytes | Response bytes |
| --- | --- | --- | --- | --- |
| [dev-A](bytes-dev-A.json) | 8 | 168 | 102,720 | 1,423,440 |
| [dev-C](bytes-dev-C.json) | 8 | 156 | 95,064 | 1,379,656 |
| [holdout-A](bytes-holdout-A.json) | 8 | 168 | 102,720 | 1,423,360 |
| [holdout-C](bytes-holdout-C.json) | 8 | 156 | 95,064 | 1,379,576 |

Of 24 eligible cases per split, 12 shallow ones saved a read. Both verifiers ran on
each preview. Ordered output hashes matched after separate source and digest checks.
The maximum extra deep response cost was 3,969 bytes in both splits, under C's strict
4,096-byte limit for unchanged graphs. Even so, traffic grew by up to **35.60%**.

Separate writes after discovery turned the active direct source inactive on correction
and conflicted on a fork. Both arms kept root and leaf active, used the complete final
read's timestamp and states, marked the result noncurrent and refused stale previews.
On shallow graphs C can finish one read earlier and miss later changes.
The byte bound covers only fixed graphs and this transport.

## Paired timing results

Performance engineers can compare the six [registered groups](shallow-protocol.md) on
fresh seeds. **Slot B in the timing receipts contains C.** Each CPU ran six AC and
six CA pairs of fresh workers in alternation with a shared shuffle within each pair.
The harness warmed up four times per standard width. Only the full public preview was
timed. Eligibility came from the actual first response, checked after timing.

Saved is the median of `1 - C_total / A_total` across 12 pairs. Each primary group
(5 and 17) cleared 20%, won all 12 pairs against a ten-win minimum and had a positive
lower bound. Even split by order, those medians ranged from 24.36% to 40.50%.
The largest increase in median control block total was 6.18% on dev-4 large17.
The largest increase in median block p95 was 5.11% there. Both limits were 10%.

Block p95 change is C's median block p95 divided by A's, minus one. Positive means
slower. Both intervals resample 12 whole pairs 10,000 times with seed 301 and ranks
250 and 9,750. The p95 interval is exploratory and recomputes that ratio per draw.
Pooled p95 change and absolute pooled p50/p95/p99 in milliseconds use nearest ranks.

| Run | Records | Saved | 95% interval | Wins / 12 | Block p95 change | 95% interval | Pooled p95 change | A ms | C ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dev-4 | 1 | -4.04% | -10.71% to 8.64% | 3 | +0.23% | -18.1% to 13.7% | +4.94% | 4.98/6.64/8.81 | 5.15/6.97/9.21 |
| dev-4 | 5 | 30.47% | 24.19% to 39.57% | 12 | -28.45% | -44.8% to -18.0% | -30.93% | 8.08/10.64/12.55 | 5.65/7.35/11.11 |
| dev-4 | 17 | 30.07% | 24.36% to 39.21% | 12 | -31.30% | -39.7% to -19.3% | -33.87% | 10.12/13.58/14.20 | 7.04/8.98/11.60 |
| dev-4 | 32 | -5.07% | -10.91% to 9.21% | 4 | +3.43% | -11.0% to 29.0% | -0.47% | 14.71/19.83/21.90 | 15.42/19.74/30.70 |
| dev-4 | large17 | -5.00% | -10.17% to 5.99% | 5 | +5.11% | -12.4% to 22.4% | -5.15% | 10.21/14.13/14.87 | 10.57/13.41/16.64 |
| dev-4 | large32 | -4.10% | -13.04% to 6.94% | 5 | -0.77% | -12.7% to 19.3% | +5.45% | 15.31/20.59/22.20 | 15.67/21.71/24.16 |
| dev-4 | all | 9.92% | 1.71% to 18.97% | 11 | +4.22% | -15.5% to 18.3% | -1.70% | 10.32/18.69/20.71 | 8.00/18.37/21.71 |
| dev-9 | 1 | 4.61% | -4.04% to 19.19% | 6 | -13.66% | -42.5% to 32.5% | -15.03% | 5.16/8.24/9.15 | 4.78/7.00/9.92 |
| dev-9 | 5 | 37.29% | 30.43% to 46.12% | 12 | -40.79% | -61.3% to -22.0% | -46.89% | 8.46/13.63/14.76 | 5.30/7.24/9.86 |
| dev-9 | 17 | 34.75% | 30.09% to 44.83% | 12 | -47.25% | -58.9% to -26.2% | -44.17% | 10.51/16.37/17.52 | 6.68/9.14/11.36 |
| dev-9 | 32 | 8.92% | -2.20% to 16.17% | 7 | -21.06% | -35.5% to 13.7% | -11.21% | 15.92/22.87/28.51 | 14.59/20.31/25.47 |
| dev-9 | large17 | 7.65% | -4.98% to 22.02% | 8 | -16.13% | -36.2% to 15.6% | -16.20% | 10.87/16.40/18.37 | 10.05/13.74/14.64 |
| dev-9 | large32 | 7.07% | -3.79% to 16.35% | 8 | -21.28% | -36.5% to 11.8% | -12.30% | 15.50/23.17/26.42 | 14.61/20.32/25.01 |
| dev-9 | all | 18.60% | 10.27% to 27.67% | 11 | -13.87% | -29.8% to 13.6% | -9.29% | 11.19/20.03/24.26 | 7.93/18.17/21.21 |
| holdout-4 | 1 | 4.62% | -1.41% to 8.64% | 7 | -4.74% | -15.1% to 0.8% | +0.25% | 4.83/5.85/11.11 | 4.75/5.87/7.00 |
| holdout-4 | 5 | 32.17% | 30.50% to 33.68% | 12 | -32.37% | -35.3% to -29.0% | -29.36% | 7.93/8.66/8.93 | 5.41/6.12/7.13 |
| holdout-4 | 17 | 32.18% | 30.17% to 33.80% | 12 | -32.75% | -37.9% to -26.5% | -29.25% | 10.34/11.33/12.80 | 7.08/8.01/9.58 |
| holdout-4 | 32 | 1.02% | -3.01% to 3.18% | 7 | -3.32% | -12.9% to 9.3% | -1.36% | 15.57/17.60/19.71 | 15.69/17.36/20.61 |
| holdout-4 | large17 | 0.77% | -0.42% to 3.48% | 7 | -0.64% | -5.3% to 3.5% | -3.07% | 10.72/12.30/14.44 | 10.73/11.92/15.17 |
| holdout-4 | large32 | 2.02% | -0.90% to 4.70% | 8 | -1.98% | -7.9% to 4.6% | +5.58% | 16.06/17.83/19.37 | 15.98/18.83/19.83 |
| holdout-4 | all | 12.82% | 10.37% to 14.97% | 11 | -1.88% | -5.0% to 3.1% | -2.01% | 10.50/16.67/18.59 | 7.34/16.33/18.92 |
| holdout-9 | 1 | -0.30% | -6.07% to 2.46% | 6 | +2.28% | -10.9% to 26.9% | +10.07% | 4.81/5.60/7.32 | 4.87/6.17/7.29 |
| holdout-9 | 5 | 31.80% | 28.95% to 32.61% | 12 | -31.03% | -39.9% to -17.1% | -31.93% | 8.03/10.11/10.93 | 5.53/6.88/8.45 |
| holdout-9 | 17 | 31.97% | 27.75% to 33.42% | 12 | -36.92% | -43.1% to -9.8% | -29.88% | 10.44/12.82/13.88 | 7.16/8.99/10.84 |
| holdout-9 | 32 | -0.97% | -6.35% to 1.65% | 5 | +0.39% | -13.9% to 35.6% | +5.46% | 15.61/19.35/20.75 | 15.91/20.41/22.91 |
| holdout-9 | large17 | 0.51% | -5.05% to 2.23% | 7 | -2.30% | -5.3% to 23.8% | +11.97% | 10.89/12.58/14.74 | 10.82/14.08/16.71 |
| holdout-9 | large32 | -0.24% | -6.87% to 1.74% | 5 | +2.49% | -8.3% to 18.8% | +8.01% | 16.17/18.65/19.90 | 16.26/20.15/21.58 |
| holdout-9 | all | 11.28% | 7.42% to 12.73% | 10 | +1.67% | -6.8% to 19.0% | +7.57% | 10.67/17.36/19.48 | 7.67/18.67/20.74 |

The block p95 is the maximum of eight or sixteen calls in each group. On holdout-9,
pooled p95 rose **11.97%** on large17 and **10.07%** on singletons. Their block p95
changes were −2.30% and +2.28%. The intervals allow regressions beyond 10%. Pooled p99
is the slowest of 96 or second slowest of 192. On dev-4 at 32 records it rose from
21.90 to 30.70 ms. All samples remain in the receipts.

## Traffic and replay

Reproducers can [replay](replay.md) both fixtures at
`66078d8e4e0fd4a164ff4368937b9c1ac891dc7b`. Each block covered 72 cases across two
spaces. All 32 standard shallow previews dropped from three requests to two. The 16
standard deep previews still used four. Eight singleton captures and eight controls
per large width with 9,000-character roots kept their original plans.

Per CPU and split, 864 previews per arm went from 2,784 to 2,400 requests and from
2,263,776 to 1,999,392 request body bytes. Response bytes went from 38,039,976 to
34,231,128 on ASCII development and from 63,383,784 to 56,782,896 on multilingual
confirmation. Deep cases added at most 1,504 and 2,530 bytes respectively.

| Receipt | Seed | Elapsed s | Peak RSS KiB | Scratch bytes |
| --- | --- | --- | --- | --- |
| [dev-4](wire-dev-4.json) | 21187 | 38.39 | 66,856 | 11,576,764 |
| [dev-9](wire-dev-9.json) | 21187 | 39.29 | 66,824 | 11,576,764 |
| [holdout-4](wire-holdout-4.json) | 34123 | 39.54 | 72,092 | 14,511,148 |
| [holdout-9](wire-holdout-9.json) | 34123 | 43.15 | 72,084 | 14,511,148 |

Each run used one core on the same Ryzen AI Max+ 395 under WSL2 Linux with CPython
3.12.3, hash seed zero, SQLite 3.45.1, sqlite-vec 0.1.9, HTTPX 0.29.0, Starlette
1.11.2 and Pydantic 2.14.4. The driver checked storage hashes and normalized answers
within each run. Intervals reflect repeated in-process timings on fixed synthetic
graphs. Network latency and deployment workloads remain unmeasured here.

[fixture]: ../../../tests/benchmarks/preview_bytes.py
