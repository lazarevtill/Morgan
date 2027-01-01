# Reusing eligibility across hybrid searches missed the speed requirement

Storage maintainers should keep the existing eligibility query. The bounded rowid
experiment saved **18.72% on CPU 4** and **21.21% on CPU 9**. The [protocol](reuse-protocol.md)
required at least 20% independently on each. CPU 4 missed only that threshold.
No production path changed and the confirmation seed stayed unused.

| Hypothesis | Owner | Baseline | Candidate | Dataset | Quality delta | Cost delta | Security | Independent reproduction | Decision | Evidence | Next step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Reuse eligible IDs within a request | Storage | A at `9226100f` | R, bounded rowids | Synthetic hybrid recall, seed 4199 | Same ordered results and abstentions | 18.72% saved | Scope, eligibility and floor checks matched | CPU 9 passed at 21.21% | Reject | [CPU 4](reuse-4.json), [CPU 9](reuse-9.json) | Retain A |

## Which work repeated

Reviewers can verify the reason for testing reuse in the untimed timestamp counts.
A evaluated eligibility once during vector search on every request. FTS repeated it on
14 of 16 queries per size. The two absent terms needed just the vector evaluation.
No request skipped both. At 512 events an extra punctuation query also needed one.
With an accepting floor the pattern held. A declining floor skipped FTS on all 17.
Entity searches triggered no timestamp calls. Both receipts match on fixture, query,
root and answer hashes and all diagnostics, including per-search IDs and vector scores.

## Savings and costs

Engineers can compare three alternatives on the same query-only snapshots. O leaves
vector search unchanged and gives later searches precomputed text IDs without charging
for collection. T includes collecting and reusing text IDs. R checks the scoped row
count, collects integer rowids and resolves them back to memory IDs within the request.

| CPU | Events | O saved | T saved | R saved | R/A total | R/A p95 | T bytes | R bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 64 | 8.63% | 12.51% | −4.76% | 0.948 | 1.012 | 742–772 | 143–149 |
| 4 | 512 | 27.09% | 27.28% | 17.06% | 0.880 | 0.889 | 6,313–6,567 | 1,515–1,577 |
| 4 | 4,096 | 35.54% | 35.91% | 20.37% | 0.765 | 0.756 | 53,531–55,674 | 15,133–15,741 |
| 9 | 64 | 1.51% | 2.59% | 3.39% | 0.919 | 0.987 | 742–772 | 143–149 |
| 9 | 512 | 23.43% | 18.45% | 13.78% | 0.840 | 0.821 | 6,313–6,567 | 1,515–1,577 |
| 9 | 4,096 | 39.41% | 31.21% | 28.65% | 0.713 | 0.709 | 53,531–55,674 | 15,133–15,741 |

Savings are median paired reductions. The 10% guards for R compare separate medians
of block totals and block p95s. All passed. O and T also stayed within those bounds.
The decision averages the 512 and 4,096 medians equally. O averaged 31.32% and
31.42%, clearing 30% overall and 20% per primary size. T averaged 31.59% and 24.83%.
O omits work and T lacks a general byte bound. The table gives JSON payload sizes.
R falls back above 16,384 rows. Oversized cases and concurrent writes remain untested.

R won eight of eight paired blocks per CPU. Averaging primary savings within each block
first gave medians of 18.10% and 20.86%. The paired 95% bootstrap intervals for these
medians were 11.79–23.74% and 12.35–26.68% respectively, using 10,000 draws and seed 301.

## Replay

Benchmark engineers can follow the [detached replay](README.md#replay-and-limits)
with revision `250fde03fdbe2be34f8a79066f1205e16830ecc4`, module
`tests.benchmarks.eligibility_reuse` and output `"$work/reuse-$cpu.json"`.
Eight blocks rotated and reversed four fresh workers. Each size and arm had 256 timed
recalls per CPU after eight warmups per worker and size. CPU 4 took 57.43 s and
62,720 KiB peak RSS. CPU 9 took 57.83 s and 62,692 KiB. Deterministic fake vectors
exclude external inference costs and cannot establish semantic quality.
