# Can a known Chinese name find a handbook passage?

Handbook engineers can use this study to test a narrow failure of whitespace-free
search. A term such as 发布流程 can be part of a longer word as seen by Morgan's
lexical tokenizer. Test exact lookup separately from ordinary paragraph retrieval.
The current [handbook service][service] requires a configured embedding model.
This study concerns its fallback when a semantic ranking is unavailable.

## Freeze the data before ranking

Benchmark authors should verify the original [Delta Reading Comprehension
Dataset][data], compiled from Wikipedia by Delta Electronics and released under
[CC BY-SA 3.0][license]. Use only the two pinned UTF-8 JSON files. Report
aggregate measurements and content hashes. Do not redistribute the passages.

| File at `b944790de5af02c5fbb7cd9cb1473d27d169eebf` | Bytes | SHA-256 |
| --- | ---: | --- |
| DRCD_dev.json | 2,184,379 | `e236df03861ba241bd7b29628cd48b3b8e339c60137e041a4358b5320ed61928` |
| DRCD_test.json | 2,125,600 | `d9de0b4d247a8391ac8daee6c02c2c8272b75562a1e2377b50ae04ecc09a7438` |

[The authors][paper] describe human-authored Traditional Chinese questions over
encyclopedia paragraphs. The pinned files contain 3,524 and 3,493 questions.
All 2,000 paragraphs fit the 1,200-character section limit. The two files have
255 identical titles in common. Use new partitions of their union for this
retrieval experiment. Do not present this as an official DRCD answer score.

## Separate topics

Reproducers should join all articles connected by any identical normalized
title, question or contiguous 64-character passage span. Only for detecting
overlap, apply Unicode NFKC, casefold, then retain letters and numbers.
Use all 506 distinct raw titles once each. Retain all questions with their
original annotation, including repeated wording. Identify each article or
passage with its source file stem and released ID, separated by a slash.

Sort connected components by descending number of passages. For ties use ascending
SHA-256 of UTF-8 `morgan-drcd-301/` plus the smallest article identity.
Place each whole component on the side that minimizes the sum over titles,
passages and questions of the squared difference in counts between panels
divided by the squared corpus total of that unit. Prefer development on a tie.
Freeze the assignment hash, overlap counts and component sizes before ranking.
Require ≥200 titles, ≥800 passages, ≥2,500 questions and ≥100 components in each
panel. No balancing after inspection of outcomes.

Order chunks by ascending SHA-256 of UTF-8 `morgan-drcd-order/` plus passage
identity. Use one paragraph per chunk without path, headings or label metadata
in the searchable string. Use distinct neutral source IDs for citations. A separate
title-as-heading positive control measures the advantage of explicit metadata.
Keep development and confirmation indexes separate.

## Matched retrieval

Reviewers should keep two questions separate. Can a page name locate one of
its original sections when the name is buried in prose? Can a full question
locate its annotated passage? Neither task measures a generated answer.
Use all title queries against any passage from that title. Score every
original question against its annotated paragraph. A repeated question can
have multiple source labels, so also report union-of-labels sensitivity.

Use eight slots, stable input order on ties and the complete candidate set for
every arm. Use `HandbookIndex.search` at `9226100f5596468749b3f58f12690eca59c704ae`,
`seconds=0`, no reranker and a fake embedder that fails if invoked. Compare
empty retrieval, the original keyword ranking and the following controls.

1. E, proposed fallback. Only with no lexical hits and semantic ranking
   unavailable, accept a stripped query consisting entirely of two or more
   characters in U+3400–4DBF or U+4E00–9FFF. Rank sections containing this
   literal substring by descending non-overlapping occurrence count.
   No folding, segmentation, normalization or crossing section boundaries.
2. U, unrestricted. Same rule without the script or length condition for
   nonempty queries. This can retrieve more names, including partial IDs.
3. P, count distinct overlapping Han character pairs shared with the query.
   Within each run use adjacent pairs only. Require positive overlap.
   Score both standalone and only as fallback after an empty keyword ranking.
4. S, SQLite FTS5 BM25 over the same space-separated pairs in each passage.
   Use OR over unique quoted pairs with stable ties. Compare both standalone
   and after an empty keyword ranking. [Prior Chinese retrieval work][pairs]
   motivates this simple rival. Give the original Unicode61 FTS5 tokenizer
   with Morgan's quoted terms the same budget as another standalone control.

Before scoring questions, bound E's potential improvement by counting all
triggerable questions whose labeled passage contains the full permitted
query. If below five points, reject E as a general question strategy before
timing it. Still report the applicability check and the full control scores.

## Decisions

Maintainers should adopt a name-lookup change only if it earns review on
**all raw titles**. Require ≥5 percentage points more Hit@8 than Morgan and
a positive lower 95% bound. Require Hit@8 and MRR@8 at most two points below
the best simple arm, including U and standalone S, on the whole panel.
This compares the narrow correction with a useful general alternative.
The original question group may lose at most two points on either metric.
A question gain requires its own five points and positive lower bound.

Report paired wins and losses, Hit@1, nDCG@8, Recall@8, MRR@8, all-source
coverage and empty returns. For name lookup any one matching article passage
suffices, even when measuring passage recall separately. Resample whole
connected components with replacement 10,000 times with Python random seed
301 and percentiles 2.5 and 97.5, choosing the best comparator anew in each
draw. Reversing the order and indexing the title as a heading are sensitivity
checks. Keep original rankings, labels and all exclusions accounted for.
A zero-gain or failed comparison cannot unlock confirmation.

Require zero added results on 64 synthetic absent Han names with overlapping
fragments and 64 out-of-scope controls spanning partial identifiers, mixed
scripts, punctuation and single characters. Verify exact positive citations,
successful lexical and hybrid paths including empty semantic lists, space grants,
reload, revocation and historical decisions before any release. Native measurement
requires eight paired blocks and independent repeats on both panels, at most 10%
higher untouched p95 and retained memory, ≤8 MiB added retained memory and
≤10 ms added p95 even on 4,096 sections. Freeze a native protocol before timing.

Only develop the offline comparison initially. Stop after development failure,
retain the raw negative result and leave confirmation unscored. Budget 512 MiB
and 10 minutes per scoring process. No external model, private data, paid
inference, new dependency, schema, service or deployment change.

[data]: https://github.com/DRCKnowledgeTeam/DRCD/tree/b944790de5af02c5fbb7cd9cb1473d27d169eebf
[license]: https://creativecommons.org/licenses/by-sa/3.0/
[paper]: https://arxiv.org/pdf/1806.00920#page=3
[service]: https://github.com/lazarevtill/Morgan/blob/9226100f5596468749b3f58f12690eca59c704ae/morgan_brain/surfaces/team_models.py#L75-L105
[pairs]: https://aclanthology.org/www.mt-archive.info/NTCIR-2002-Moulinier.pdf
