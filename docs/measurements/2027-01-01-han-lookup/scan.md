# Can a direct pair scan fit the lexical fallback budget?

Service maintainers can use this cost screen to decide whether the
[selective question rule](selective.md) merits a full quality comparison.
The [development bound](ceiling.json) found 1,207 possible gains and 52
definite extra returns. Of those, 34 matched both source and outside passages.
These are optimistic coverage counts, independent of rank or answer correctness.

## Workload and timing gates

Reproducers should time just the proposed extra work. Give the scan the
already deduplicated query pairs. An eligible matcher must still determine
the ordered section positions before temporal or decision filters. Do not
allocate postings or preprocess sections. For each pair, test membership in
the body or heading separately. A section can be dropped once its missed
pairs exceed half the query count. Rank qualifying sections by descending
distinct overlap, then input order.

Use 4,096 sections of 1,200 characters with empty headings. Per length
8, 16 and 32 distinct pairs, create eight disjoint questions of consecutive
Han characters starting at U+4E00 with a 64-code-point stride, followed
by a full-width question mark. In one corpus all pairs are absent. In another,
all sections include every question stem in a fixed suffix, separated by spaces.
Use deterministic Han filler disjoint from all question characters, varying
by section. Both cases force scanning at the maximum section limit.
Verify exact order and match count after each call.

Use Python 3.12.3 on CPU 4 then independently on CPU 9 with hash seed zero.
Warm once per cell, then time all eight questions per cell per round in
eight rounds alternating forward and reverse cell order. Save elapsed nanoseconds
per call. Veto if nearest-rank p95 across 64 scans exceeds 10 ms **in any
cell on either CPU**. Report medians and worst observations as well. Budget
512 MiB, 180 seconds per CPU. This is a synthetic cost screen of one simple
scan. A pass would still require the full ranking, service and independence
checks. A failure leaves the original confirmation panel sealed.
