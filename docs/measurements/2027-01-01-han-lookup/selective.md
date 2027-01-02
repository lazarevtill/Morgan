# Can majority overlap recover questions without filling empty results?

Retrieval engineers can use this **separate** study to test a signal from the
[development comparison](protocol.md). Pair BM25 retrieved a labeled passage
in 3,468 of 3,499 cases. It returned something for every question and all
64 synthetic absent names. This raises a different question about selective
retrieval. Exact matching remains rejected and its confirmation set stays closed.

## Decide feasibility before ranking

Benchmark authors must reuse only the 3,499 development questions, 1,004 body-only
passages and frozen component assignments. No headings or title labels are searchable.
The target is Morgan's lexical fallback with no semantic ranking and zero lexical hits.
Require a trimmed question ending in ASCII or full-width question mark. The rest must
be entirely Han characters under the [frozen definition](protocol.md), with
8–32 distinct adjacent pairs. Skip longer inputs whole. Without an extra index, rank
sections with at least half the query's distinct pairs by descending distinct overlap
and then existing order. This rule requires at least four matching pairs. No tuning.

Each question has two equal-weight situations. Its source is present, or its
whole component has been removed from the allowed index. Withholding measures
sensitivity to a missing source. Other passages may still answer the question.

First calculate a ceiling. A new correct hit requires an eligible query, a current
empty ranking and sufficient overlap in the annotated passage. Reject below 175
possible gains, even assuming perfect ordering. Each such question **or other
eligible miss** that also matches an outside passage necessarily adds a nonempty
result after component removal. A full-index empty lexical ranking stays empty
on the subset because the query is Han text without an identifier and all BM25
contributions are positive. Reject at 70 additional returns, over two percentage
points. Both cutoffs use all 3,499 questions. These counts alone can only reject.

## If the ceiling allows a test

Reviewers should stop at the first failure. Time a direct scan first on 4,096
sections of 1,200 characters, both with no shared pairs and with common pairs
in all sections. Retain the 10 ms additional p95 limit from the earlier protocol
to bound synchronous work. Freeze precise synthetic workload and timing order
before measuring. Only then compute full paired results.

Joint success requires both a labeled Hit@8 when present and an empty response
when withheld. Compare with empty retrieval, Morgan, pair counts or pair BM25
after misses, standalone pair BM25, the same trigger requiring two or all pairs,
and indexed BM25 with the same half-coverage rule. Rebuild statistics on each
allowed subset. Also report exact-passage removal separately and retain duplicates.
Require five points more joint success than the best simple nonindexed control
with a positive lower paired bound, parity within two points of the strongest
indexed control, ≥5 points more present Hit@8 than Morgan, no MRR@8 loss and
≤2 points more returns on component removal. Bootstrap 10,000 whole-component
samples with seed 301 and reselect the best control in each draw.

Preserve the previous 128 controls. Require zero added matches on 64 synthetic
questions meeting the trigger but sharing only two or three pairs with distractors.
Before adoption require independent confirmation on new licensed material outside
both DRCD files and the same service checks, memory and timing limits as before.
A missing target is a proxy for abstention, so any claim about answering unrelated
questions needs separately judged negatives.
