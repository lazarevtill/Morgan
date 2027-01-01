# Reusing bounded text IDs slowed hybrid reads on keyword misses

Storage maintainers should retain the current eligibility path. Reusing IDs saved over
20% on the four equally weighted workloads, but the [protocol](bounded-protocol.md)
limited regressions on lexical misses to 10%. With 4,096 events, median totals for
eight such calls grew **11.52% on CPU 4 and 11.15% on CPU 9**. Both runs failed only
this criterion. The experiment stopped before supplementary controls or confirmation.

| Hypothesis | Owner | Baseline | Candidate | Dataset | Quality delta | Cost delta | Security | Independent reproduction | Decision | Evidence | Next step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Collect eligible text IDs once per request | Storage | A, `9226100f` | B, bounded JSON | Synthetic hybrid recall, seed 7319 | Same ordered results and abstentions | 21.16% mean saving, larger misses 11.52% slower | Scope and lineage matched | 20.36% saved, larger misses 11.15% slower | Reject | [CPU 4](bounded-4.json), [CPU 9](bounded-9.json) | Keep A |

## Why the miss guard matters

Engineers can compare work counts separately from latency. On each workload, A evaluated
eligibility for vector search on all 16 queries and repeated it for keyword search on
14. On the two absent terms, keyword search made no timestamp calls. B still built and
passed the ID array. An empty keyword result can coexist with vector matches.

Each row compares median block totals in milliseconds. The two misses stayed in the
primary workload and were also pooled across ID formats within each size. Punctuation
bypassed aggregation and was pooled separately across all workloads. Each pool held
eight calls per block. The percentages use ratios of medians.

| Requests | CPU 4, A → B | Increase | CPU 9, A → B | Increase |
| --- | ---: | ---: | ---: | ---: |
| Misses at 512 | 26.44 → 27.12 | 2.59% | 25.51 → 27.44 | 7.59% |
| Misses at 4,096 | 123.11 → 137.29 | 11.52% | 132.17 → 146.91 | 11.15% |
| Punctuation | 73.66 → 76.41 | 3.73% | 74.93 → 80.79 | 7.82% |

## Savings and transfer limits

Reviewers can compare median paired reductions in complete recall time with the JSON
bytes transferred per nonempty compiled query. Mixed IDs included multilingual text,
escapes and control characters. All four workloads passed the 10% limits on median
block totals and median block p95s.

| Scoped events | Format | Eligible IDs | JSON bytes | CPU 4 saved | CPU 9 saved |
| ---: | --- | ---: | ---: | ---: | ---: |
| 512 | UUID | 400–416 | 15,601–16,225 | 13.71% | 18.25% |
| 512 | Mixed | 400–416 | 5,177–5,767 | 17.05% | 15.58% |
| 4,096 | UUID | 3,200–3,328 | 124,801–129,793 | 25.21% | 27.11% |
| 4,096 | Mixed | 3,200–3,328 | 44,443–49,274 | 28.69% | 20.51% |

Both CPUs won eight of eight equally weighted pairs. The mean of the four cell medians
had paired 95% intervals of 18.47–27.34% and 16.52–23.42%, respectively. We resampled
eight block indices jointly across cells 10,000 times with seed 301. The rule required
a positive lower bound and a point estimate of at least 20%.

B limits the scope to 16,384 physical rows and each eligible text ID to 64 UTF-8 bytes
without NUL. Escaping can expand the internal array to 6,340,609 bytes. The benchmark's
SQL filter limits the transfer to Python to 1 MiB. B falls back to A for the entire
request on a failed bound. The timed fixtures stayed below every limit. Only the
[unit controls](../../../tests/unit/test_bounded_eligibility.py) exercised fallback.

## Replay and limits

Benchmark engineers can follow the [detached replay](README.md#replay-and-limits)
with revision `649ee101e63c620b72d4165aa04c23d11c2a6787`, module
`tests.benchmarks.bounded_eligibility` and output `"$work/bounded-$cpu.json"`.
Eight fresh worker pairs alternated AB and BA. Each worker ran eight warmups and two
passes of 17 calls per workload. Both receipts matched on input, eligibility, search
and answer hashes, including vector scores and revision annotations.

CPU 4 took 58.85 s and 64,544 KiB peak RSS. CPU 9 took 61.73 s and 64,192 KiB.
The [benchmark](../../../tests/benchmarks/bounded_eligibility.py) used fake vectors,
single-project reads and no floor. Real miss rates are unknown. Seed 10957 remains
unused and production code is unchanged.
