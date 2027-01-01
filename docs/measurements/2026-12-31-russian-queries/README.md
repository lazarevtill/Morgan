# Russian passage ranking with original spellings

Search maintainers can use this comparison to check the effect of
[keeping combining accents within words][pr]. On 579 confirmation questions
with at least one labeled positive, Morgan recovered a positive among eight
results **298 times instead of 255**. It gained 45 hits and lost two.
Direct SQLite tokenization returned exactly the revised lists. The gain
is relative to Morgan's previous query compiler on these pools.
We did not test answer generation.

## Population and decision

Reviewers should keep both decisions visible. The [first protocol](protocol.md)
required each of the 1,247 MTEB questions to have a positive in its 100 passages.
The [screen](screen.json) failed on 250 questions before any ranking.
The [separate test](conditional.md) fixed two measures before opening rankings.
The conditional score covers questions with a local positive. Full-panel
utility gives the other questions zero for every arm and retains their denominator.

The inputs are the [MTEB contributors' MIRACLReranking][mteb] Russian
development files, CC BY-SA 4.0, based on [Zhang et al., MIRACL][paper].
The exact question join to the original [topics][topics] left five outside
MTEB. All five were unexposed. Exposure means the old compiler split words
differently from SQLite. All 280 exposed questions were already NFC.
They include 137 lists with no positive. Among 967 controls, 113 had none.
Interpreting all zeros as judged negatives would overstate what is known.

| Hypothesis | Owner | Baseline | Candidate | Dataset | Quality delta | Cost delta | Security | Independent reproduction | Decision | Evidence | Next step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| RU, positive in every pool | Retrieval | 1,247 required | 997 available | MTEB Russian | Unscored | 124,700 labels checked | Preflight only | Independent grouping matched | DEFER | [Screen](screen.json) | Keep all pools visible |
| RU2, keep accents inside words | Retrieval | `98c4939` | `66de321` | 741 confirmation questions | +6.10 points conditional nDCG@8, +4.76 points utility | 100 passages per question, 8 slots, no inference | Source, scope and control checks matched | Both rankings and scores identical | ACCEPT for this workload | [Confirmation](holdout.json) | Check first-stage coverage |

## Paired estimates

Engineers can check [development](dev.json) and [confirmation](holdout.json)
separately. Each number below uses one row per question. The 95% intervals
resample whole groups linked by repeated questions or shared positive passages.
The splits still shared 1,968 bodies labeled zero everywhere. The compiler and
exposure class were known before testing. This is a split of public development
data with a previously inspected spelling distribution.

| Measure | Panel | Questions / groups | Original → revised | Change in points (95% interval) | Wins / ties / losses |
| --- | --- | ---: | ---: | ---: | ---: |
| nDCG@8 | Development | 418 / 332 | .1871 → .2394 | +5.23 (3.41–7.30) | 36 / 379 / 3 |
| nDCG@8 | Development exposed | 52 / 49 | .1372 → .5576 | +42.04 (31.13–53.21) | 36 / 13 / 3 |
| Utility | Development | 506 / 403 | .1546 → .1978 | +4.32 (2.78–6.06) | 36 / 467 / 3 |
| Utility | Development exposed | 99 / 93 | .0721 → .2929 | +22.08 (15.15–29.83) | 36 / 60 / 3 |
| nDCG@8 | Confirmation | 579 / 489 | .1873 → .2482 | +6.10 (4.34–8.03) | 58 / 517 / 4 |
| nDCG@8 | Confirmation exposed | 91 / 83 | .1532 → .5412 | +38.79 (30.43–47.35) | 58 / 29 / 4 |
| Utility | Confirmation | 741 / 633 | .1463 → .1940 | +4.76 (3.37–6.30) | 58 / 679 / 4 |
| Utility | Confirmation exposed | 181 / 167 | .0770 → .2721 | +19.50 (14.36–24.88) | 58 / 119 / 4 |

The whole-query NFC control matched the original. Native-token OR matched the
revision. An empty context scored zero. Reversing exact ties left the average
deltas unchanged. All 967 unexposed orders stayed fixed.

| Positive-bearing lists | Questions | Hit@1 | Hit@8 | Recall@8 | MRR@8 | All positives in eight |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Development | 418 | 56 → 74 | 179 → 209 | .268 → .337 | .206 → .257 | 66 → 93 |
| Development exposed | 52 | 4 → 22 | 11 → 41 | .196 → .747 | .121 → .529 | 9 → 36 |
| Confirmation | 579 | 69 → 97 | 255 → 298 | .283 → .358 | .203 → .262 | 102 → 143 |
| Confirmation exposed | 91 | 8 → 36 | 25 → 68 | .230 → .704 | .140 → .511 | 19 → 60 |

Hit and complete-evidence columns count questions. Recall averages the fraction
of local positives returned per question. Among the 88 development and 162
confirmation lists with no positives, 46 and 84 rankings changed. Passage
counts went from 675 to 704 and 1,257 to 1,293. Empty counts fell from one
and two to zero. We cannot determine whether those additional hits helped.

## Losses and alternative explanations

Reviewers can trace the losses by local query ID. A supplemental direct SQL
replay kept all 100 candidates, checked the first eight against both receipts,
then located the same positive IDs below the cutoff by removing the limit.
Only one development question lost every hit. In confirmation, both lost hits
still matched, but more passages ranked ahead of them.

| Query ID | Panel | What happened to previously retrieved positives |
| --- | --- | --- |
| dev_query449 | Development | 4 → 9, leaving no hit |
| dev_query536 | Development | 2 → 3, 4 → 1, 5 → 14, 7 → 15 |
| dev_query1019 | Development | 1 and 6 unchanged, 2 → 3, 4 → 7 |
| dev_query71 | Confirmation | 3 → 13, 6 → 1. Better nDCG, lower complete recall |
| dev_query274 | Confirmation | 3 → 5 |
| dev_query533 | Confirmation | 6 → 16, leaving no hit |
| dev_query748 | Confirmation | 7 → 32, leaving no hit |
| dev_query1170 | Confirmation | 1 → 4, 3 → 1, 7 unchanged, 8 → 6 |

## Candidate availability in published runs

Retrieval engineers can use the separate [coverage protocol](coverage.md)
and [aggregates](coverage.json) to examine how much an initial search can
leave for a reranker. These are **archived first-stage rankings** from
[the MIRACL reranking dataset][runs], using original passage IDs and human
judgments. They are separate from the per-question MTEB pools above.
None of these three methods used Morgan.

| Original top 100 | Any positive / 1,252 | Exposed / 280 | Mean fraction of known positives | Exposed mean | Explicit positives | Explicit zeros | Unjudged |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 1,002 | 143 | 66.14% | 34.39% | 2,485 | 4,932 | 117,783 |
| mDPR | 1,129 | 234 | 79.72% | 75.44% | 2,851 | 6,715 | 115,634 |
| Hybrid | 1,169 | 242 | 87.38% | 78.53% | 3,184 | 7,687 | 114,329 |

All 1,252 questions had an original positive. Every run returned 100 distinct
passages per question. All three found a positive for each of the five extra
questions. Within the exposed set, 100 questions had a positive only in the
hybrid list when compared with BM25, and one only in BM25. On all questions
the paired counts were 185 and 18. The published BM25 list had 2,436
positive rows for the 1,247 shared questions. This matches the MTEB count
but cannot prove document identity. No original passage ID is present in
the MTEB files. The high fraction of unjudged passages limits comparisons.
An independent heap-based computation reproduced all nine groups.

## Reproduction and limits

Reviewers can [run the study](replay.md) with less than 100 MiB of public
data. Separate runs on CPU 4 and CPU 9 of one host matched all
[ranking and score hashes](replay.json).
The [original scorer][score] checked equal list lengths under reversed ties.
Review found this allowed changed membership below eight hits. The stricter
check passed all 25 original and two revised short lists. Rescoring with it
reproduced both original score files byte for byte.
The observed coverage run took 12.8 and 12.5 seconds on the two CPUs.
No secret, personal history, model call or network service entered retrieval.

The question lists have local relevance labels and query-specific inverse
document frequencies. The findings do not measure full-corpus retrieval,
answer correctness, deployed latency or effects on other languages.

[pr]: https://github.com/lazarevtill/Morgan/pull/195
[mteb]: https://huggingface.co/datasets/mteb/MIRACLReranking/tree/ab6f54eff185a84bc1f6ab96b56bc7df87433228
[paper]: https://aclanthology.org/2023.tacl-1.63/
[topics]: https://huggingface.co/datasets/miracl/miracl/resolve/5be20db9509754dadad47689368639fcec739c00/miracl-v1.0-ru/topics/topics.miracl-v1.0-ru-dev.tsv
[runs]: https://huggingface.co/datasets/miracl/mmteb-miracl-reranking/tree/6d1962c527217f8927fca80f890f14f36b2802af/data
[score]: https://github.com/lazarevtill/Morgan/blob/e263a14f4fd1e45abfd863aaca7d6141c8d323bc/tests/benchmarks/miracl_score.py
