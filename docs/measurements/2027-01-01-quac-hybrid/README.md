# Does a prior position help a hybrid reader?

Retrieval maintainers should **reject both rules** on this development screen.
Morgan hybrid recovered complete evidence for 92 more questions than its
lexical reader. It had 11 fewer hits than SQLite fused with the same dense
vectors. Neither use of a prior prediction justified changing the product.
See the [decision ledger](wave.md), [protocol](protocol.md), [replay](replay.md)
and [combined PR checks](integration.md).

## What the reader could see

Evaluators can reuse [QuAC][dataset] by [Choi et al.][paper] under its CC BY-SA
4.0 download terms. We reused the [earlier split][prior] and development
questions. The 3,675 confirmation questions remain unranked and unscored.
Each reader knew which Wikipedia section to search. It saw the preceding
question when available, then the current one. It received no answers or
article titles. This tests passage selection after source identification.
It says nothing about generated answers or finding the right section.

The 498 development dialogues contained 3,679 questions. For 2,927 positives
the selected windows had to cover a whole reference span. Of these, 49 needed
adjacent windows. On 752 negatives, only returning nothing counted as correct.
Both Morgan hybrid and its two variants returned evidence for **751 of 752**
negatives. An application cannot treat a hit here as proof of answerability.

## Equal two-window budgets

Readers comparing methods can inspect all 33 rows in the [primary](run-4.json)
and [independent](run-9.json) receipts. A hit at one counts toward hits at
two. MRR gives one point for complete support at one and half a point for
support completed at two, averaged across positives. The last two columns
total the text returned on all turns. Tokens use the MiniLM tokenizer
without special tokens, padding or truncation.

| Method | Hits at one | Hits at two | MRR | Correct abstentions | Words | Tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| No retrieval | 0 | 0 (0.00%) | 0.000 | 752 | 0 | 0 |
| First two | 1,470 | 2,135 (72.94%) | 0.616 | 0 | 735,800 | 960,528 |
| SQLite BM25 | 1,451 | 2,240 (76.53%) | 0.631 | 1 | 697,236 | 906,665 |
| Morgan lexical | 1,516 | 2,253 (76.97%) | 0.644 | 1 | 700,981 | 911,748 |
| Uncut cosine | 1,527 | 2,343 (80.05%) | 0.661 | 0 | 689,828 | 898,787 |
| Cosine above 0.2 | 1,424 | 2,118 (72.36%) | 0.605 | 49 | 610,988 | 795,421 |
| SQLite + uncut cosine | 1,597 | 2,356 (80.49%) | 0.675 | 0 | 705,112 | 916,706 |
| Morgan hybrid | 1,612 | 2,345 (80.12%) | 0.676 | 1 | 702,231 | 913,477 |
| A. Prior position | 1,612 | 2,326 (79.47%) | 0.673 | 1 | 707,722 | 921,952 |
| B. Agreement with prior | 1,612 | 2,181 (74.51%) | 0.648 | 1 | 606,093 | 788,401 |
| Matched thinning | 1,612 | 2,134 (72.91%) | 0.640 | 1 | 606,080 | 788,445 |

We used 10,000 paired draws of 361 whole components. Against Morgan lexical,
hybrid gained 3.14 percentage points (95% interval +1.69 to +4.55). Against
uncut cosine it gained 0.07 points (−1.40 to +1.49). Against conventional
fusion the change was −0.38 points (−1.30 to +0.53). This last comparison
changes the lexical ranker and cosine cutoff together. It does not isolate
one mechanism. The current-question-only diagnostic gave 2,248 Morgan
hybrid hits and 2,326 conventional fusion hits.

## Why the rules failed

Engineers considering history can compare these two outcomes separately.
Neither rule changed the first result or the set of empty responses.

- **A** promoted the third window when it was nearer than the second to
  the preceding question's standalone hybrid prediction. It changed 1,085
  selections, gaining 116 hits and losing 135 versus raw hybrid. It recovered
  373 of 463 first turns, 1,953 of 2,464 later turns and 16 of 49 boundary
  cases. Versus the best control it lost 30 hits (−1.02 points, paired
  interval −2.50 to −0.30 after reselecting the control per draw). The
  target was 88 additional hits. A generous oracle allowed either choice
  whenever a prior anchor and three hits existed, including ties and more
  distant thirds. It reached 2,625 hits.
- **B** dropped 994 second windows when both retrieval methods and the
  previous hybrid prediction agreed with the current first hit. It saved
  96,138 words, 13.69% (12.83 to 14.56%) against a 20% target. It lost 164
  hits against hybrid and 175 against conventional fusion. The allowed loss
  was 58. It beat deterministic thinning by 47 hits while returning 13 more
  words. Thinning used the total budget across all turns. Agreement alone and
  repeating the previous hit alone recovered 2,077 and 1,937 hits. Neither
  met the quality floor. An oracle could save 276,423 words by suppressing
  every second window that added no complete hit.

## Resource use and limits

Operators should count the extra anchor cost. A contextual-only hybrid run
would encode 3,679 queries. A caller using the standalone prediction can
reuse the first turn and omit each dialogue's final standalone prediction.
The experiment encoded all 3,679 current queries and 3,181 two-turn queries
to retain the diagnostic. Another 498 batches encoded 2,516 windows. The
128-token limit truncated 1,250 windows and zero queries. Returning text
still cost the full window. No provider received data or charged for inference.

The two executions ran on different CPUs of one host. Ranking and policy
selection took 20.06 and 22.25 seconds across all methods. Peak working sets
were 271,572,992 and 271,802,368 bytes. These totals include parity checks.
They do not measure service latency or savings from deploying a single arm.
The public encoder may have seen related Wikipedia text in training. The
receipts cover repeated computation on one fixed development set.

[dataset]: https://quac.ai/
[paper]: https://aclanthology.org/D18-1241/
[prior]: https://github.com/lazarevtill/Morgan/blob/7bbd8baeba981bba29a6e83131974484177e0fb1/docs/measurements/2027-01-01-quac/README.md
