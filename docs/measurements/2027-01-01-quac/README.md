# Can word coverage tell a reader when to abstain?

Retrieval maintainers can use this result to decide whether to add a cutoff after lexical search.
**Reject the rule.** Weighting query words by local inverse document frequency (IDF) recovered
evidence for exactly as many questions as a simple BM25 cutoff. It correctly withheld evidence
one fewer time and returned 1,145 more words. These results triggered the stopping rule.
Morgan's runtime is unchanged and confirmation remains unscored.

| HYPOTHESIS | OWNER | BASELINE | CANDIDATE | DATASET | QUALITY DELTA | COST DELTA | SECURITY | INDEPENDENT REPRODUCTION | DECISION | EVIDENCE | NEXT STEP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Local IDF coverage improves abstention | Retrieval | Morgan without cutoff and best simple cutoff | Morgan with IDF cutoff | QuAC development, 3,679 questions | +3.32 pp specificity vs no cutoff, −0.07 pp utility vs BM25 cutoff | 2.63% fewer words vs no cutoff | Public inputs, one known section per search | CPU 9 matched CPU 4 bytes | REJECT | [Scores](dev.json) and [replay](replay.md) | Keep confirmation sealed |

## What counted as evidence

Evaluators can use the [protocol](protocol.md) and [manifest](manifest.json) to reconstruct the
task from the [QuAC validation release](https://quac.ai/) by Choi et al. We used the download's
CC BY-SA 4.0 terms. Only aggregate results and hashes accompany the code. Dialogues sharing
normalized article titles or section text stayed together, including indirect overlaps.
Development covered 361 components, 498 dialogues and 3,679 questions. The other 360 components
contain 502 dialogues and 3,675 questions. The split checks cover exact normalized matches only.

Each query used the current and immediately preceding question when available. The reader knew
the section. It saw no titles, answers, future turns or dialogue labels. We removed the terminal
`CANNOTANSWER` marker and divided the text into 2,516 nonoverlapping windows of up to 100 words.
Every development section exceeded two windows, leaving no short-section comparison.

A positive hit required complete coverage of one supplied answer span. A single window could
cover 2,878 of 2,927 positives. The remaining 49 needed adjacent windows. Two windows could
cover all positives. No reference offsets failed validation. A strict majority of
`CANNOTANSWER` votes among the supplied references marked 752 negatives. Only an empty return
succeeded on those questions. The prefiltered sets of two to five references contained zero
mixed answerability labels or ties. That leaves no disputed subset to evaluate and tells us
neither whether the spans agree nor whether all original annotators agreed.

## Development comparisons

Engineers can compare recovery and specificity at the same two-window limit in the table.
The hit columns count positives covered by the first window alone or the union of up to two.
Specificity counts correct abstentions among negatives. Utility averages recovery and
specificity. Returns count nonempty responses. Words count whitespace-delimited runs.

| Reader and rule | Hits at one | Hits within two | Specificity | Utility | Returns | Windows | Words |
| --- | --- | --- | --- | --- | --- | --- | --- |
| No retrieval | 0 | 0 (0.00%) | 752 (100.00%) | 50.00% | 0 | 0 | 0 |
| First two | 1,470 | 2,135 (72.94%) | 0 (0.00%) | 36.47% | 3,679 | 7,358 | 735,800 |
| Morgan, no cutoff | 1,516 | 2,253 (76.97%) | 1 (0.13%) | 38.55% | 3,672 | 7,307 | 700,981 |
| Morgan, turn | 1,498 | 2,223 (75.95%) | 18 (2.39%) | 39.17% | 3,609 | 7,183 | 689,049 |
| Morgan, BM25 cutoff | 1,487 | 2,204 (75.30%) | 27 (3.59%) | 39.44% | 3,567 | 7,097 | 681,417 |
| Morgan, coverage | 1,479 | 2,197 (75.06%) | 20 (2.66%) | 38.86% | 3,573 | 7,128 | 684,048 |
| Morgan, IDF coverage | 1,491 | 2,204 (75.30%) | 26 (3.46%) | 39.38% | 3,572 | 7,110 | 682,562 |
| SQLite, no cutoff | 1,451 | 2,240 (76.53%) | 1 (0.13%) | 38.33% | 3,672 | 7,307 | 697,236 |
| SQLite, turn | 1,432 | 2,210 (75.50%) | 18 (2.39%) | 38.95% | 3,609 | 7,183 | 685,480 |
| SQLite, BM25 cutoff | 1,419 | 2,184 (74.62%) | 23 (3.06%) | 38.84% | 3,568 | 7,099 | 677,963 |
| SQLite, coverage | 1,414 | 2,185 (74.65%) | 20 (2.66%) | 38.65% | 3,573 | 7,128 | 680,296 |
| SQLite, IDF coverage | 1,425 | 2,191 (74.85%) | 27 (3.59%) | 39.22% | 3,571 | 7,108 | 678,631 |

Morgan used handbook lexical ordering with blank metadata and checked reconstructed BM25
scores against its ranking before exact-key precedence. SQLite used a separate in-memory FTS5
index per section, quoted OR terms and negated BM25 rank. Each engine kept or withheld the
entire result based on turn number, top score or the fraction of distinct query words found.
The IDF variant gave rarer words more weight and included unseen words in the denominator.
Both coverage rules use the same case-folded words. SQLite can match accented text even when
the word comparison misses it. Morgan uses the BM25 score of its first returned window after
any exact-key priority. The first-hit column reflects a decision made with both windows.

Each cutoff maximized development utility within a two-point recovery loss against its own
uncut ranking. Returning nothing scores 50% utility but loses every positive, so it cannot
qualify. Morgan IDF (cutoff ≈0.04283) returned evidence on 726 negatives. Of its 3,572
nonempty results, 2,204 (61.70%) covered a reference.

## Why the screen stopped

Reviewers can check all three thresholds against the unrounded [decision fields](dev.json).
Morgan without a cutoff had the stronger raw recovery. IDF lost 49 hits against it
(−1.67 percentage points, within two). The 25 additional correct abstentions gained 3.32
points against a required ten. Utility trailed the strongest simple control, Morgan with a
BM25 cutoff, by 0.07 points against a required five-point lead. It exceeded SQLite with
IDF by only 0.16 points.

The IDF rule withheld correctly on 4/35 first-turn and 22/717 later negatives. Using only
the current question changed Morgan IDF recovery to 2,091/2,927 and specificity to 42/752.
With the same current-only input SQLite IDF recovered 2,080/2,927 and abstained on 42/752.
These diagnostics did not replace the planned query. The study measured retrieved text only.
Answer quality, source selection, authorization, latency and model cost remain untested.

After development, an [exploratory bootstrap](paired.py.txt) resampled 361 components
10,000 times with seed 301, keeping fitted cutoffs fixed and reselecting the strongest of
eight simple rivals in each draw. The [conditional 95% interval](paired.json) for utility
gain was −0.69 to +0.33 percentage points. It omits uncertainty from tuning on these
same questions. Performance on unseen questions remains unknown.

The [driver](../../../tests/benchmarks/quac.py) at `75969bcbdddda5f39445913bfb008b604379f1f7`
uses Morgan from `9226100f5596468749b3f58f12690eca59c704ae`. An independent checkout
on CPU 9 matched the manifest and development results byte for byte on the same host as CPU 4.
Independent recalculation also confirmed the decision formulas.
