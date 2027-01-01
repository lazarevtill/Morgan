# Deeper fusion fell short of the strongest matched comparison

Retrieval maintainers should retain depth 16 for eight slots. On Indonesian MIRACL
development, taking 64 results per source improved reciprocal rank fusion (RRF) by
**0.01967 nDCG@8** at fixed `k=60`. Adding normalized scores at the same depth beat
the candidate by 0.00130. The [protocol](depth.md) required a positive language margin,
a gain of at least 0.020 over the strongest matched control and a positive lower bound.
All three conditions failed. We left Finnish and Japanese confirmation unused.

| Hypothesis | Owner | Baseline | Candidate | Dataset | Quality delta | Cost delta | Security | Independent reproduction | Decision | Evidence | Next step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Longer lists improve the first eight results | Retrieval | RRF 16 and matched controls | RRF 64 | 960 Indonesian topics | −0.00130 against score sum | Up to 128 input positions instead of 32 | Public lists only, no memory access | CPU 9 matched all 16 ranking hashes and counts | Reject | [Receipt](depth-dev.json) | Keep depth 16 |

## Ranking and uncertainty

Reviewers can compare dense-first fusion with equal-weight min–max score summation.
The Russian observation in the [constant study](README.md) motivated the test and
contributed no scores. All 960 Indonesian topics had positive judgments and both lists.

| Method | nDCG@8 | MRR@8 | Hit@8 | Recall@8 | All positives at eight |
| --- | ---: | ---: | ---: | ---: | ---: |
| Empty | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 |
| BM25 | 0.43169 | 0.52731 | 0.77604 | 0.49923 | 0.27813 |
| mDPR | 0.26217 | 0.34493 | 0.55000 | 0.31223 | 0.15625 |
| Alternate | 0.37044 | 0.43364 | 0.75208 | 0.47369 | 0.26250 |
| RRF 16 | 0.42310 | 0.51844 | 0.76771 | 0.49407 | 0.27813 |
| RRF 32 | 0.43440 | 0.53010 | 0.76667 | 0.50256 | 0.28229 |
| RRF 64 | 0.44277 | 0.53884 | 0.78542 | 0.51351 | 0.28333 |
| Score sum 16 | 0.41522 | 0.50087 | 0.76250 | 0.49267 | 0.27917 |
| Score sum 32 | 0.43239 | 0.52475 | 0.77083 | 0.50520 | 0.29271 |
| Score sum 64 | 0.44407 | 0.53579 | 0.78125 | 0.51679 | 0.29583 |

The paired 95% interval was **−0.01166 to +0.00788**. Each of 10,000 draws with seed 301
resampled 821 connected groups of questions and selected the strongest control again.
Against RRF 16, the candidate won 258 topics, tied 523 and lost 179. Putting BM25 first
gave +0.01078. Removing unjudged items without refilling gave +0.01721. Only four topics
had both lists fully judged. Their mean scores tied. The published hybrid used
a different budget and scored 0.42972. It was outside the matched comparison.

## Where the extra candidates went

Engineers can separate new IDs from extra votes for existing IDs. Counts below sum
topic and document pairs across queries. The ceiling assumes perfect selection of eight
from each union and averages recall across topics. There were 3,088 positive judgments.

| Depth | mDPR IDs | BM25 IDs | Short BM25 lists | Unique union | Positives covered | Recall@8 ceiling |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 15,360 | 15,323 | 5 | 28,195 | 2,087 | 0.71508 |
| 32 | 30,720 | 30,582 | 7 | 56,496 | 2,495 | 0.82776 |
| 64 | 61,440 | 61,066 | 8 | 113,402 | 2,746 | 0.90118 |

The ordered top eight changed on 825 topics. Of 2,358 promotions, 840 came from outside
the short union, including 59 positives. Another 1,518 gained a second vote, including
204 positives. Overall, 3,629 short-union IDs gained a second vote and 2,310 finished
in the top eight. Restricting the deeper ranking to the original union after fusion
scored 0.44467. This diagnostic was outside the matched decision.

Promotions displaced 167 positives. Another 1,604 promotions lacked judgments.
The deeper lists returned 1,389 positives, 1,311 explicit zeros and 4,980 unjudged
results. Scoring unjudged results as zero leaves uncertainty from incomplete labels.

## Replay costs and limits

Benchmark engineers can [repeat both comparisons](README.md#reproduce-the-development-receipts).
The [runner](../../../tests/benchmarks/fusion_depth.py)
ran at `ffaa634b25d7fa9cf9374ce52f637d0b7aa28fd0`. CPU 4 took 8.873 s with a sampled
peak of 74,125,312 bytes. CPU 9 took 8.64 s plus 7.01 s for an independent streaming
reconstruction, with a combined peak of 140,406,784 bytes. Both Windows runner outputs
had SHA-256 `14a1f23148c76aee7f0167440a0c10fa5c62a391fedd995638c62b7f7cc780a1`.
The receipt stores LF in place of the final CRLF. These offline times cannot establish
native recall latency, answer quality or isolation. No runtime change followed.
