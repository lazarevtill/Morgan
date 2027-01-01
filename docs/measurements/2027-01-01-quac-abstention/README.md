# When to withhold both QuAC passages

Handbook and client maintainers can use this study to decide whether to add a rule that
withholds retrieved text. **Reject both rules on development.** Even with labels to choose
the cutoff, Morgan's score margin correctly withheld text on only 24 of 752 unanswerable
turns. A client checking for new question terms reached 207 but lost 513 complete evidence
hits. The [protocol](protocol.md) stopped both proposals before confirmation. See the
[decision log](wave.md) for the trade-offs and next steps.

## What the reader knew

Evaluators can compare these measurements with the [previous hybrid study][prior] using
the same questions, evidence budget and rankings. We used the [QuAC validation release][data]
by [Choi et al.][quac] under the [download site's CC BY-SA 4.0 terms][terms]. Development
comprised 361 linked article or section groups, 498 dialogues and 3,679 turns. The other
3,675 questions stayed unembedded, unranked and unscored.

The reader already knew the section. It searched with the current and preceding questions
where available, without titles, past answers or future turns. Each rule kept the original
result of up to two 100-word windows or returned nothing. A positive hit required complete
coverage of one reference span. Only an empty result counted as a correct abstention on a
negative turn. A passage without a labelled answer can still provide useful background.
As in [selective question answering][selection], a reader's confidence is a separate issue.
We measured neither generated answers nor their accuracy.

## Why each rule failed

Reviewers can use the [selection code](frontier.py.txt) to check the four requirements.
A rule needed at least 2,298 hits overall and 1,923 on follow-ups. It also needed 77
correct abstentions and 38 more than the strongest simpler rule satisfying both hit limits
with comparable access to information.

The [margin][margin] compares the best cosine score with the mean of
scores ranked fourth and below. It uses their difference before the cosine cutoff. We tested
it without entity overrides. Only 1,672 turns had at least five scores. The other 2,007
kept their original results. A simpler cutoff after turn ten reached 18 correct abstentions.
The margin gained six over that control. Adding the first-to-third score gap to the peak
cosine reached just 11, seven below the control.

We swept cutoffs on labelled development turns, kept ties together and maximized correct
abstentions subject to both recovery limits. The best observed margin cutoff (about 0.08368)
is an optimistic development result. A live caller lacks both the underlying score list and
the labels used to choose that cutoff. No threshold was validated for deployment.

On follow-ups the [new-term rule](signals.py.txt) withheld results when
they contained a prior term and the question introduced new terms that were all absent.
It suppressed 862 responses and still returned text for 545 negatives. All 513 lost hits were
on follow-ups. Other text rules also missed the recovery limits on both rankings. Ungated
Morgan hybrid was the best eligible comparison at this access level, with one correct abstention.

## Paired changes

Benchmark engineers can compare each rule against ungated Morgan hybrid below. The changes
in recovery and specificity are percentage points with descriptive 95% intervals. We drew
10,000 paired samples of whole groups with seed 301, keeping selected cutoffs fixed. These
intervals omit uncertainty from selecting thresholds on the same turns.

| Hybrid rule | Hit change | Recovery | Correct abstention change | Specificity | Fewer tokens |
| --- | ---: | --- | ---: | --- | ---: |
| Margin | −47 | −1.61 (−2.17 to −1.10) | +23 | +3.06 (+1.80 to +4.45) | 24,751 |
| Peak plus gap | −47 | −1.61 (−2.10 to −1.16) | +10 | +1.33 (+0.53 to +2.28) | 17,662 |
| Turn cutoff | −33 | −1.13 (−1.62 to −0.67) | +17 | +2.26 (+1.28 to +3.32) | 15,720 |
| New terms | −513 | −17.53 (−18.83 to −16.23) | +206 | +27.39 (+24.60 to +30.23) | 214,969 |

| Rule | Initial hits / 463 | Later hits / 2,464 | Hits requiring both windows / 49 | Correct abstentions first / 35 | Later / 717 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ungated hybrid | 373 | 1,972 | 16 | 0 | 1 |
| Margin | 363 | 1,935 | 16 | 0 | 24 |
| Peak plus gap | 361 | 1,937 | 15 | 0 | 11 |
| Turn cutoff | 373 | 1,939 | 16 | 0 | 18 |
| New terms | 373 | 1,459 | 12 | 0 | 207 |

The 49 positives requiring adjacent windows are included in the first and later counts.

## All 22 strategies

Retrieval engineers can compare quality and the amount of returned text under each rule.
Hit counts and mean reciprocal rank at two use 2,927 positives. Correct abstentions use
752 negatives. Conventional fusion combines SQLite BM25 and uncut cosine by reciprocal rank.
Words and untruncated MiniLM content tokens cover all returned passages across all turns.
Token counts exclude padding and special tokens. Each row after Morgan hybrid applies a
rule to the named reader. “Fusion” refers to conventional fusion.

| Strategy | Hit@1 | Hit@2 | MRR@2 | Correct abstentions | Words | Tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Empty | 0 | 0 | 0.000 | 752 | 0 | 0 |
| First two windows | 1,470 | 2,135 | 0.616 | 0 | 735,800 | 960,528 |
| Morgan lexical | 1,516 | 2,253 | 0.644 | 1 | 700,981 | 911,748 |
| SQLite BM25 | 1,451 | 2,240 | 0.631 | 1 | 697,236 | 906,665 |
| Uncut cosine | 1,527 | 2,343 | 0.661 | 0 | 689,828 | 898,787 |
| Cosine above 0.2 | 1,424 | 2,118 | 0.605 | 49 | 610,988 | 795,421 |
| Conventional fusion | 1,597 | 2,356 | 0.675 | 0 | 705,112 | 916,706 |
| Morgan hybrid | 1,612 | 2,345 | 0.676 | 1 | 702,231 | 913,477 |
| Hybrid, margin | 1,577 | 2,298 | 0.662 | 24 | 683,324 | 888,726 |
| Hybrid, peak plus gap | 1,582 | 2,298 | 0.663 | 11 | 688,548 | 895,815 |
| Hybrid, turn cutoff | 1,590 | 2,312 | 0.667 | 18 | 690,412 | 897,757 |
| Hybrid, peak cosine | 1,588 | 2,305 | 0.665 | 11 | 691,370 | 899,527 |
| Hybrid, first minus second | 1,594 | 2,312 | 0.667 | 13 | 691,591 | 899,573 |
| Hybrid, first minus third | 1,583 | 2,307 | 0.665 | 15 | 687,261 | 894,120 |
| Hybrid, BM25 cutoff | 1,585 | 2,298 | 0.663 | 15 | 689,091 | 896,242 |
| Fusion, peak cosine | 1,562 | 2,301 | 0.660 | 12 | 689,329 | 896,225 |
| Hybrid, current terms | 1,226 | 1,730 | 0.505 | 269 | 496,330 | 645,439 |
| Hybrid, combined terms | 1,466 | 2,104 | 0.610 | 120 | 616,383 | 801,479 |
| Hybrid, new terms | 1,272 | 1,832 | 0.530 | 207 | 537,004 | 698,508 |
| Fusion, current terms | 1,217 | 1,753 | 0.507 | 261 | 502,261 | 652,539 |
| Fusion, combined terms | 1,463 | 2,127 | 0.613 | 117 | 622,539 | 808,990 |
| Fusion, new terms | 1,251 | 1,838 | 0.528 | 205 | 539,103 | 700,512 |

## Reproduction and limits

Reproducers can use the [replay guide](replay.md) and [checksums](files.sha256) to compare
[CPU 4](run-4.json) with the independent [CPU 9](run-9.json) run. All fields outside resource
measurements matched, including the prior ordering digest. The [driver](run.py.txt) used the
same Morgan package as `d046439ec52519357627ae08ec51989b933b0056`.

The local [MiniLM encoder][model] truncated 1,250 of 2,516 windows at 128 tokens and no
queries. No rule required extra encoding. Loading, ranking and analysis together took 22.71
and 23.55 seconds on one host, with peak working sets of 273,088,512 and 268,513,280 bytes.
These runs give no estimate of service latency, provider cost or performance on unseen sections.

[prior]: https://github.com/lazarevtill/Morgan/blob/09a12e72a20a19061796f3f58d7e002c9272d73b/docs/measurements/2027-01-01-quac-hybrid/README.md
[data]: https://s3.amazonaws.com/my89public/quac/val_v0.2.json
[terms]: https://quac.ai/
[quac]: https://aclanthology.org/D18-1241/
[selection]: https://aclanthology.org/2020.acl-main.503/
[margin]: https://github.com/lazarevtill/Morgan/blob/d046439ec52519357627ae08ec51989b933b0056/morgan_brain/memory/recall/floor.py
[model]: https://huggingface.co/sentence-transformers/paraphrase-MiniLM-L3-v2/tree/4ca70771034acceecb2e72475f72050fcdde4ddc
