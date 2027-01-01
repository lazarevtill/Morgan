# Selecting evidence for a dated question on a known page

Keep the simpler year-count control for future experiments. For retrieval
engineers, the extra distance calculation made the result worse on this
development panel. The candidate found both periods in 61 of 191 pairs.
Counting years across the page found 75. Counting years on the **same**
Morgan hybrid shortlist found 66. The official test file remains unopened.
This study changes no Morgan behavior.

## What qualifies as a paired hit

Reviewers can use the [protocol](protocol.md) and [manifest](manifest.json)
to distinguish the task from ordinary question answering. We used Chen et
al.'s [TimeQA human-paraphrased training data][paper]. We know which page
to search. Each retrieval order can deliver two uncut paragraphs within
2,400 UTF-8 bytes. The ranker receives only the question and paragraphs.

In the primary panel, only two four-digit years differ between the questions
in a pair. Their annotated answers and supporting paragraphs are disjoint.
For **each** question the first paragraph must be one of its supports and
all annotated support must be returned. The same paragraph in first place
on both sides cannot pass. There are 136 distinct questions across 37 pages.
A question can participate in many pairs.

We average successes within a page and then weight pages equally. The
candidate scored 20.01% versus 28.36% for year count in source order, a
difference of **−8.35 points**. The paired 95% bootstrap interval was −17.88
to −3.50 points. Each of 10,000 resamples selected its own strongest rival.
Only one page improved, six worsened and 30 tied against the observed winner.
The target was +5 points, a positive lower bound and wins on 60% of pages.

## Results at a common evidence budget

Context builders can use this table to see how a strong result on individual
questions can coexist with poor discrimination between periods. Pair counts
use 191 pairs. Wrong counts first hits in the other period's annotated set,
out of 382 pair endpoints. Repeated questions count each time. The remaining
quality columns use all 982 questions with nonempty labels, including five
that cannot fit. MRR and nDCG stop at two. Tokens include all 1,171 questions.

| Order | Pairs | Page mean | Wrong | Hit at 1 | All support | Recall | MRR | nDCG | Tokens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `empty` | 0 | 0.00% | 0 | 0 | 0 | 0.000 | 0.000 | 0.000 | 0 |
| `first` | 0 | 0.00% | 8 | 12 | 121 | 0.127 | 0.071 | 0.085 | 103,812 |
| `masked` | 0 | 0.00% | 15 | 150 | 244 | 0.253 | 0.205 | 0.216 | 205,560 |
| `sqlite` | 3 | 6.31% | 14 | 297 | 457 | 0.473 | 0.392 | 0.410 | 206,976 |
| `lexical` | 0 | 0.00% | 12 | 292 | 458 | 0.473 | 0.389 | 0.409 | 220,323 |
| `cosine` | 0 | 0.00% | 10 | 122 | 228 | 0.237 | 0.183 | 0.195 | 133,739 |
| `dense` | 0 | 0.00% | 10 | 122 | 228 | 0.237 | 0.183 | 0.195 | 133,739 |
| `hybrid` | 0 | 0.00% | 15 | 217 | 368 | 0.381 | 0.304 | 0.322 | 188,187 |
| `rrf` | 0 | 0.00% | 14 | 208 | 362 | 0.374 | 0.296 | 0.315 | 179,571 |
| `year` | 75 | 28.36% | 13 | 518 | 656 | 0.679 | 0.609 | 0.623 | 182,834 |
| `year_sqlite` | 66 | 24.60% | 9 | 535 | 667 | 0.691 | 0.624 | 0.637 | 210,888 |
| `year_lexical` | 69 | 25.41% | 8 | 541 | 667 | 0.690 | 0.627 | 0.638 | 216,565 |
| `year_rrf` | 65 | 25.80% | 13 | 516 | 668 | 0.692 | 0.615 | 0.631 | 206,055 |
| `year_hybrid` | 66 | 23.87% | 13 | 517 | 675 | 0.698 | 0.618 | 0.635 | 210,763 |
| `near_sqlite` | 63 | 19.20% | 19 | 518 | 650 | 0.672 | 0.605 | 0.618 | 211,009 |
| `near_lexical` | 63 | 19.20% | 18 | 521 | 648 | 0.670 | 0.605 | 0.618 | 214,182 |
| `near_rrf` | 61 | 20.01% | 19 | 509 | 647 | 0.670 | 0.600 | 0.614 | 205,477 |
| `near_hybrid` | 61 | 20.01% | 18 | 508 | 649 | 0.670 | 0.598 | 0.613 | 208,708 |

`first` follows source order. `masked` omits query years in SQLite BM25.
`lexical` and `hybrid` use Morgan's handbook rankers. `dense` is uncut MiniLM
cosine. `cosine` uses the native cutoff. `rrf` combines SQLite and uncut cosine.
The bare `year` order prioritizes distinct matching query years across the
whole page, retaining source order on ties. `year_*` applies that rule to
the first 20 positions in each base ranking. `near_*` additionally breaks
positive ties by distance to a query word. The candidate is `near_hybrid`.

The strongest pair control has a wider pool than the candidate. Restricting
both to the same hybrid pool still favors year count by 26 complete questions
(38 lost and 12 gained with proximity). The candidate missed the broad
coverage limit by losing 2.65 points against the full-panel leader. It returned
five more wrong-period first results than the paired leader. Only the token
gate passed, at 2,180 fewer tokens than `year_sqlite`.

The unmodified hybrid returned the same two positions in the same order
on 109 pairs. It did recover all annotated support for 25 of the 136 paired
questions individually. Masking the years made SQLite's two outputs identical
on all 191 pairs. This control illustrates why retaining date information
matters here. The results cannot establish that a particular date is true
or that a generated answer would be correct.

## Reproduction, cost and limitations

Engineers can [repeat the study](replay.md) from [the frozen driver][driver].
Two operators used separate Windows checkouts on one AMD Ryzen AI MAX+ 395.
The ordered results, grouping, encoder counters, all scores and six gates
agreed across the [first](run-4.json) and [independent](run-9.json) runs.
A third run of the replay guide matched. It used the local dependencies
through `PYTHONPATH` and the Python 3.12 launcher.

| CPU | Elapsed | CPU time | Peak working set | Combined query p50 / p95 / p99 |
| --- | --- | --- | --- | --- |
| 4 | 58.91 s | 58.13 s | 253,734,912 B | 1.738 / 3.295 / 4.872 ms |
| 9 | 58.85 s | 58.00 s | 245,694,464 B | 1.692 / 3.169 / 4.418 ms |

Query time includes one shared encoding, all orders and packing. It excludes
index construction and parity calls. No per-arm latency advantage follows.
Each run used 1,126 paragraph batches and 1,171 single-question batches
locally with no provider charge. The 128-token encoder limit affected 1,649
of 15,655 paragraph positions and zero questions. The returned text was
never cut to that limit. An independent check tested packing on 500 synthetic
cases. No paired question exceeded the evidence budget.

All nonempty strategies returned results on all 189 empty answer markers.
There is no demonstrated abstention benefit. We used blank metadata and the
provided paragraph boundaries. Of these, 171 exceed the normal handbook chunk
size. Matching a year in prose carries no revision or access semantics. This
public page-local experiment cannot establish space isolation, recovery,
enterprise usefulness or superiority to another memory product. No answers,
user history, embeddings or raw Wikipedia content are included in this report.

The [ledger](wave.md) records the decision and the remaining questions. The
[authors' release][terms] identifies BSD-3-Clause for their dataset and code.
See the [input links and hashes](protocol.md) for reproducibility.

[paper]: https://arxiv.org/abs/2108.06314
[terms]: https://raw.githubusercontent.com/wenhuchen/Time-Sensitive-QA/38b05989070c1168b2bef3d5a2656afeeba763dc/README.md
[driver]: https://github.com/lazarevtill/Morgan/tree/8aee84bd8f344012ff8a09bd09722261c4825aa2
