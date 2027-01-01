# A second test with incomplete candidate coverage

Retrieval engineers can use this separate test to measure ranking when a relevant
passage is available, while retaining the cost of every failed candidate list.
The [first protocol](protocol.md) stopped before ranking because it required
at least one labeled positive per list. [The first screen](screen.json) records
that failed decision. A second implementation using a recursive SQLite query
reproduced the following assignments and counts independently. No arm ran.

| Split | All questions | Positive-bearing | Exposed | Exposed with a positive | Positive-bearing components | Exposed positive-bearing components |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Development | 506 | 418 | 99 | 52 | 332 | 49 |
| Confirmation | 741 | 579 | 181 | 91 | 489 | 83 |

Exposed means the original keyword compiler changed native token groups.
The selected lists lack a positive in 137/280 exposed questions and 113/967
controls. Label availability therefore differs substantially across groups.
One cannot use the 143 exposed positive-bearing cases to describe all 280.
The five original questions outside the MTEB release were all unexposed.
No exact question join was ambiguous.

## Fixed assignments and measures

Reviewers should keep the original files, two compiler revisions, candidate
projections, order, k, resource limits, split, exposure definition, intervals,
tie sensitivity and checks. Reuse the original components without reassignment.
The assignment SHA-256 must equal
`395c4a22304764e572ecabb9250598483a19a83749251ce7bcb16656aeb17b8f`.
Require both split digests and sizes to match the screen, and at least 100
positive-bearing components and 30 with exposed positive-bearing questions
per split. Keep the pilot's stop and chronology visible in Git.

Run every question. Test both of the following against the original gate.
For each measure report all its questions and separately the exposed subset.

1. Conditional binary nDCG@8, averaged on questions with at least one local
   positive. Use the original definition and all secondary ranking metrics.
2. Mean attainable utility@8 over the full panel. Credit the same nDCG when
   there is a positive, and zero for every arm where there is none. This
   is a policy for this fixed first stage. It discounts improvements and
   losses alike, so it cannot replace the conditional test.

Bootstrap components represented in each population, weighting individual
questions equally as in the original protocol. Sorting uses the least query ID
of each original component, even if that query is outside the population.
Report count, changed lists, empty returns and total returned passages in
zero-positive pools. Do not interpret a zero label as a human judgment of
irrelevance. The [MIRACL release][miracl] has just 13,100 original judgments
for 1,252 Russian questions. MTEB supplies 124,700 scores with new local IDs.
Neither correct abstention nor recall is defined here for those 250 questions.
Report only local label recovery. Never relabel a passage.

## Decision and chronology

Maintainers should preserve the first study's thresholds on **both** measures
to guard against dilution and selection. On each split require a lower paired
95% bound above -0.005 overall and -0.020 exposed on each measure. Keep all
original failure gates, including unchanged unexposed orders on every question.
A confirmation gain requires +0.010 overall and +0.050 exposed, positive lower
bounds, at least NFC, and no negative average delta when reversing exact ties,
on both measures. If only some targets pass, report their estimates and withhold
the gain claim. Require separate development reproduction before confirmation.
Stop if a disclosure, integrity, admission or control check fails.

This design uses known missing-label counts and a previously observed query
census. It cannot recover absent positives, estimate loss on unknown labels,
measure another retrieval stage or support a general claim about Russian.
No ranking, hit or scoring result informed the second protocol.

[miracl]: https://huggingface.co/datasets/miracl/miracl/blob/5be20db9509754dadad47689368639fcec739c00/README.md
