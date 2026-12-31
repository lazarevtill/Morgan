# Why the first two handbook changes failed

Service maintainers can use these results to weigh cheaper requests against the cost of
keeping a handbook in memory. The shortcut alone missed the [timing target](protocol.md).
The first postings index passed on both CPUs but failed the [allocation limit](vocabulary.md).
See the [study overview](./README.md) for reproduction and the follow-up.

| Hypothesis | Owner | Baseline | Candidate | Dataset | Quality delta | Cost delta | Security | Independent reproduction | Decision | Evidence | Next step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| J-B, skip empty lexical work | Handbook | A `f2d8857` | B `0976332` | Synthetic Git handbooks | Identical results | 4.71% saved in development | Scope and revocation checks passed | 1.33% saved | Reject | [Patch](guards.diff), [run](j-dev.json) | Retain as control |
| J-C, score matching sections through postings | Handbook | A and B | C `9827e9b` | Same handbooks and three vocabulary panels | Identical results | 34.20% saved against A on confirmation, up to 30.34 MiB more retained | Same checks passed | 38.05% saved, same allocation flags | Reject | [Patch](counts.diff), [run](j-held.json), [allocation](j-vocabulary.json) | Reduce storage per unique term |

## Authenticated requests

Reviewers can use these paired results to check the service gates. A scanned counters for
all sections. B skipped scoring on lexical misses and skipped identifier intersections
for ordinary queries. C stored a dictionary of section positions and counts per term.
The [runner][runner] compared all three in 12 rounds of fresh serial workers per panel.

Each worker sent 64 timed calls per space after eight warmups. Each row below represents
768 large-space and 768 small-space calls per arm. Timings include HTTPX in-process
transport, authentication, empty note lookup, ranking and response serialization.
The embedder stub timed out once per space. No request reached a real provider.

| Receipt | CPU | B vs A | C vs A | C vs B |
| --- | ---: | ---: | ---: | ---: |
| [Development](j-dev.json) | 4 | 4.71% [−1.35, 27.50], 9 | 32.29% [21.09, 43.15], 12 | 21.86% [15.34, 28.32], 12 |
| [Confirmation](j-held.json) | 4 | 8.94% [−3.43, 23.82], 9 | 34.20% [25.86, 42.19], 12 | 25.12% [22.72, 27.37], 12 |
| [Independent development](independent-j-dev.json) | 9 | 1.33% [−5.34, 15.46], 6 | 24.03% [17.84, 28.65], 12 | 20.00% [10.17, 29.44], 11 |
| [Independent confirmation](independent-j-held.json) | 9 | 9.51% [−3.76, 15.83], 9 | 38.05% [28.17, 44.62], 12 | 29.45% [21.88, 38.00], 12 |

Each entry gives median paired saving on large-space block totals, 95% interval in percent
and wins out of 12. Intervals resample whole rounds 10,000 times. Each comparison required
ten wins and a positive lower bound. Savings had to reach 20% against A and 10% against B.
B remained a control on confirmation. The two CPUs used the same host and inputs.

[runner]: https://github.com/lazarevtill/Morgan/blob/d7929ec0dc906f2a7b20e74a020ad75dd56ff876/tests/benchmarks/handbook_postings.py

## Workload sensitivity and parity

Operators can check whether long queries and complete misses explain the gain. Removing
both groups leaves 48 calls per block. Each row shows median large block times in ms
for all 64 calls, followed by two ways of comparing C with A.

| Panel | CPU | A | B | C | Saving from ratio of medians, 64 calls | Median paired saving, 48 calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Development | 4 | 397.25 | 318.51 | 259.34 | 34.72% | 26.69% |
| Confirmation | 4 | 443.90 | 367.73 | 279.99 | 36.92% | 27.04% |
| Development | 9 | 315.09 | 316.30 | 240.76 | 23.59% | 17.96% |
| Confirmation | 9 | 490.00 | 438.75 | 285.78 | 41.68% | 31.56% |

The decision uses the median of within-round reductions. Dividing the two 64-call
medians loses that pairing. On CPU 9 confirmation, the median block p50, p95 and p99
fell from 6.30, 17.25 and 23.35 ms to 3.49, 9.31 and 13.54 ms. All service guards
passed, including startup, cold response, isolated build plus query and small-space cost.

Across the 64 queries, lexical orders contained 62,486 matches in development (2,048
sections) and 93,682 on confirmation (3,072). The 128-section space had 4,432 and 4,419.
Each space returned 388 citations per block at eight slots. Complete orders, identifier
counts and response hashes agreed across arms and CPUs. Cross-space requests failed
before access and revoked requests failed after reload. The [separate fixtures](guard.py)
also cover inherited grants, semantic fallback, reranking and ties.

## Why the memory check changed the decision

Index maintainers can compare the [CPU 4](j-vocabulary.json) and
[CPU 9](independent-j-vocabulary.json) allocation traces. In the service mix, median
peak RSS after reload fell from 98.36 to 85.62 MiB on CPU 9 confirmation. The separate
catalogue check isolated the Python allocations of one and two live indexes over
2,048 sections. Each section had 48 terms. Increasing the share unique to one section
increased the number of dictionaries C kept.

| Unique terms per section | One index, A → C MiB | Change MiB | Two indexes, A → C MiB | Change MiB | Flagged |
| --- | ---: | ---: | ---: | ---: | --- |
| 0 | 8.70 → 3.71 | −4.99 | 17.38 → 7.42 | −9.97 | Neither |
| 24 | 11.65 → 16.74 | +5.09 | 23.30 → 33.48 | +10.18 | Two |
| 48 | 14.61 → 29.78 | +15.17 | 29.21 → 59.55 | +30.34 | Both |

Retained allocations agreed to the precision shown. Both runs exceeded 8 MiB and 10%
growth together in three comparisons. At 48 unique terms, C retained 2.04 times as much
as A. This rules out adopting C as the default. The study leaves real vocabulary frequency,
network latency, concurrent throughput and answer quality unmeasured.
