# Chinese name lookup in handbook search

Handbook maintainers can use this study to assess the exact Han fallback (E).
**Reject E.** It found 65 more titles than Morgan but trailed the best control by
**28.85 points** on title Hit@8. It found no additional passages for 3,499 questions.
Confirmation remained unscored. No production code changed.

| HYPOTHESIS | OWNER | BASELINE | CANDIDATE | DATASET | QUALITY DELTA | COST DELTA | SECURITY | INDEPENDENT REPRODUCTION | DECISION | EVIDENCE | NEXT STEP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Exact Han lookup can compete with simple alternatives | Handbook research | Morgan A and best control S | E after a lexical miss | DRCD development | Title Hit@8 +25.69 pp vs A, −28.85 pp vs S | Per-arm cost unmeasured | Offline citation checks only | CPU 9 matched CPU 4 and independent rescoring agreed | REJECT | [Receipt](dev.json) | Use explicit headings for known names |

## Nine retrieval methods

Search engineers can compare two tasks over 1,004 paragraphs without headings or paths.
Titles accept any paragraph from the page. Questions require the annotated paragraph.
Hit@8 counts queries with a match, MRR@8 rewards earlier hits and Empty counts queries
with no results. [Full scores](dev.json) include recall, nDCG and all-label coverage.

| Method | Title Hit@8 | MRR@8 | Empty | Question Hit@8 | MRR@8 | Empty |
| --- | --- | --- | --- | --- | --- | --- |
| empty | 0 (0.00%) | 0.0000 | 253 | 0 (0.00%) | 0.0000 | 3499 |
| A | 55 (21.74%) | 0.2115 | 194 | 558 (15.95%) | 0.1517 | 2918 |
| E | 120 (47.43%) | 0.4634 | 125 | 558 (15.95%) | 0.1517 | 2918 |
| U | 124 (49.01%) | 0.4792 | 121 | 558 (15.95%) | 0.1517 | 2918 |
| P | 186 (73.52%) | 0.6448 | 54 | 3375 (96.46%) | 0.9019 | 0 |
| AP | 186 (73.52%) | 0.6603 | 53 | 3367 (96.23%) | 0.8979 | 0 |
| S | 193 (76.28%) | 0.7335 | 54 | 3468 (99.11%) | 0.9417 | 0 |
| AS | 190 (75.10%) | 0.7184 | 53 | 3446 (98.49%) | 0.9337 | 0 |
| F | 55 (21.74%) | 0.2115 | 194 | 558 (15.95%) | 0.1517 | 2918 |

A uses Morgan's lexical handbook search with zero embedding budget. F uses SQLite
FTS5 with Unicode61. After an empty A result, E counts literal matches for queries
made entirely of at least two [Han characters](protocol.md). U drops both restrictions.
P counts distinct shared adjacent Han pairs. S uses BM25 over those pairs. AP and AS
use P and S only after an empty A result. The empty control returns nothing.

## Decision and uncertainty

Reviewers can check why E passed the [five-point gain test](protocol.md) yet failed
the 0.02 margin against the best control on both metrics. Of 253 titles, 237 qualified
and 187 triggered E. It gained 65 hits and lost none against A. Only two questions
triggered E. Neither appeared in its labeled passage, so the maximum possible gain
was zero. E preserved question scores with no wins or losses.

Each difference below subtracts the comparator from E. The paired bootstrap sampled
252 whole topic groups with replacement 10,000 times using seed 301. The best control
was selected again in each draw for each metric. S led both tasks on the full panel.

| Task | Comparator | Hit@8 pp | 95% interval | MRR@8 | 95% interval |
| --- | --- | --- | --- | --- | --- |
| Title | A | 25.69 | 20.55 to 31.23 | 0.2520 | 0.2010 to 0.3065 |
| Title | best | -28.85 | -34.52 to -23.32 | -0.2701 | -0.3244 to -0.2167 |
| Passage | A | 0.00 | 0.00 to 0.00 | 0.0000 | 0.0000 to 0.0000 |
| Passage | best | -83.17 | -85.77 to -80.19 | -0.7900 | -0.8150 to -0.7623 |

Reversing input order preserved E's hit counts. Accepting any label for repeated questions
left all Hit@8 scores unchanged. This custom retrieval task cannot establish answer quality.

## Practical use and boundaries

Handbook authors can use the exact name as a section heading when readers search by name.
Giving each paragraph its page title as a heading made the query explicit by design.
A then found all 253 titles, with 252 first hits at rank one. Question hits stayed at 558.

In [synthetic checks](../../../tests/unit/test_han_ranking.py), E added no results for
64 absent names sharing fragments or 64 excluded queries covering identifiers, mixed
scripts, punctuation and single characters. P and S matched every absent name.
U matched all 64 excluded queries. Future pair studies should measure abstention.

```mermaid
flowchart LR
  D[Topic split] --> A[Offline search] --> R[Compare nine arms] --> X[Stop before confirmation]
```

The [service][service] requires embeddings. Live grants and revocation remain untested here.

## Evidence and provenance

Reproducers can follow the [replay guide](replay.md) and [previous ledger][prior].
Delta Electronics compiled [DRCD][data] from Wikipedia under [CC BY-SA 3.0][license].
We repartitioned both files to keep shared normalized titles, questions and 64-character
spans together. Confirmation reserved 251 groups, 253 titles, 996 passages and 3,518 questions.

The [driver](../../../tests/benchmarks/han_lookup.py) at
`0ed5449992ba2677327a96a400a17caf66a00e27` used Morgan
`9226100f5596468749b3f58f12690eca59c704ae`, Python 3.12.3 and SQLite 3.45.1.
On one Ryzen AI Max+ 395 under WSL2 the full comparison took 22.54 s on CPU 4
(205,312 KiB peak RSS) and 20.59 s on CPU 9 (205,288 KiB). Both runs produced
the same development receipt with SHA-256
`7591d56f79a99bc0df6f5b0e0ca7af6de0bf400f46c8dec4d08f61d7c40229db`.

[data]: https://github.com/DRCKnowledgeTeam/DRCD/tree/b944790de5af02c5fbb7cd9cb1473d27d169eebf
[license]: https://creativecommons.org/licenses/by-sa/3.0/
[service]: https://github.com/lazarevtill/Morgan/blob/9226100f5596468749b3f58f12690eca59c704ae/morgan_brain/surfaces/team_models.py#L75-L105
[prior]: https://github.com/lazarevtill/Morgan/blob/e79bf78e0f9a78577ffb4a5cb51dd79fd8d21ced/docs/measurements/2027-01-01-recall-clock/README.md
