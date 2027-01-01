# A quarter of the preceding turn's score fell short

Retrieval maintainers can use this development result to decide whether to pursue a
fixed weight for the previous turn. **Reject the quarter-weight rule.** It found a cited
turn in the top eight on 81.09% of questions after averaging participants equally.
Equal weighting reached 85.93%. The gap was **−4.84 percentage points** with a paired
95% interval of **−11.16 to −1.54**. The [protocol](protocol.md) stopped the study
before ranking any of the nine confirmation participants. No runtime code changed.

| HYPOTHESIS | OWNER | BASELINE | CANDIDATE | DATASET | QUALITY DELTA | COST DELTA | SECURITY | INDEPENDENT REPRODUCTION | DECISION | EVIDENCE | NEXT STEP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Adding 25% of the prior turn's score improves reply retrieval | Retrieval research | Best of ten controls | `quarter` | LUFY dev, 8 participants, 230 scored questions | Hit@8 −4.84 pp vs sum, MRR@8 −0.0448 vs concat | 6 fewer mean target bytes vs sum, shared scoring time | Isolated histories and session cutoffs | Same host, all 11 ranking hashes matched | REJECT | [CPU 4](dev-4.json), [CPU 9](dev-9.json) | Check simple pairing on a second corpus |

## Questions and evidence

Reproducers can trace the denominator to the English [LUFY release][data] by Ryuichi
Sumida, Koji Inoue and Tatsuya Kawahara, licensed under [CC BY 4.0][license].
The [paper][paper] reports 510 questions. The pinned release has 497, including seven
without labels. We removed 68 system prompts, deduplicated one reference and used
session numbers as inclusive cutoffs. We kept missing dates unknown. Of 568 distinct
question and turn pairs, 557 were available. The [protocol](protocol.md) pins file
hashes and the participant split. The full inventory preceded ranking.

Development covered 1,715 spoken turns including 857 user turns across 32 sessions.
Of 232 questions, two lacked labels and counted only toward inventory. The remaining
230 had 256 distinct references. We scored 247 same-session and six earlier references
and excluded three later references. Removing the one question with both available
and future labels left 229 questions and 245 pairs. The gap remained negative at
−4.41 points (95% interval −11.16 to −0.63), now against concatenation.

## All eleven rankings

Benchmark reviewers can compare retrieval under a common limit of eight distinct targets
and 8,192 UTF-8 body bytes per question. Each participant's index grew session by session.
Only the question supplied query text. The returned evidence counted only target turns.
The preceding turn could affect the score only within its own session.

The Hits column counts questions with a top-eight match out of 230. Other columns give
equal weight to each participant. Recall measures the fraction of available labeled turns
found. All@8 requires retrieving every available label. nDCG uses binary relevance.

| Arm | Hits | Hit@1 | Hit@8 | MRR@8 | Recall@8 | nDCG@8 | All@8 | IDs | Bytes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `empty` | 0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.00 | 0.0 |
| `recent` | 33 | 0.0338 | 0.1432 | 0.0564 | 0.1330 | 0.0709 | 0.1295 | 8.00 | 971.2 |
| `recent_user` | 58 | 0.0338 | 0.2570 | 0.0899 | 0.2474 | 0.1238 | 0.2433 | 8.00 | 744.6 |
| `gate` | 155 | 0.3132 | 0.6766 | 0.4260 | 0.6740 | 0.4825 | 0.6687 | 8.00 | 1110.6 |
| `fts` | 155 | 0.3132 | 0.6766 | 0.4260 | 0.6740 | 0.4825 | 0.6687 | 8.00 | 1110.6 |
| `filter` | 174 | 0.4278 | 0.7610 | 0.5479 | 0.7536 | 0.5961 | 0.7476 | 7.31 | 902.3 |
| `user` | 169 | 0.4189 | 0.7405 | 0.5292 | 0.7321 | 0.5754 | 0.7221 | 7.31 | 901.9 |
| `previous` | 131 | 0.2440 | 0.5558 | 0.3418 | 0.5413 | 0.3862 | 0.5338 | 8.00 | 888.3 |
| `sum` | 199 | 0.4841 | 0.8593 | 0.6082 | 0.8506 | 0.6646 | 0.8420 | 8.00 | 961.4 |
| `concat` | 198 | 0.5344 | 0.8550 | 0.6413 | 0.8510 | 0.6892 | 0.8431 | 8.00 | 907.1 |
| `quarter` | 187 | 0.4742 | 0.8109 | 0.5965 | 0.8063 | 0.6460 | 0.7990 | 8.00 | 955.4 |

The first three controls returned nothing or took the newest spoken or user turns.
Morgan's keyword-only gate and standalone FTS5 returned the same ordered IDs for all
230 questions. Every label referred to a user turn, a known advantage for methods that
restrict targets by role. The filter kept user targets before truncation on the
all-turn index. The user index searched only user text.

The last four methods ranked user replies by the previous turn alone, the equal sum,
a separate index joining both texts with a newline, or the reply score plus one quarter
of the previous score. Relative to the filter, the candidate gained 17 labeled turns
and lost two. Within the top eight, 26 rose and ten fell. The other 198 kept the same
rank or remained outside the list. The candidate beat the equal sum for zero of eight
participants on Hit@8.

## Decision thresholds and limits

Research reviewers can check why gains over filtering did not qualify the candidate.
The rule needed a five-point Hit@8 advantage over the strongest control and a positive
lower bound. The bootstrap resampled eight paired participant histories 10,000 times
with seed 301, reselecting the strongest comparator in each draw and taking ranks
250 and 9,750. The MRR@8 loss against concatenation also exceeded the 0.02 limit.

Eight participants give limited precision. The two runs reproduce one development
result. The annotations support retrieval scoring only. They cannot establish answer
quality, the necessity of every citation or correct abstention. Dense search, fusion
and external memory systems were outside scope. A separate study could test equal
weighting and concatenation on a corpus citing both roles with explicit turn order.
Morgan lacks a durable predecessor relation. Leave the confirmation split unused.

## Reproduction and cost

Engineers can use the [replay guide](replay.md) to reproduce the two runs with the
[driver](../../../tests/benchmarks/conversation_turns.py) at
`6c2809393b9f4318eea6bb9046418337a833d2cb` and Morgan
`9226100f5596468749b3f58f12690eca59c704ae`. Both runs used CPython 3.12.3,
SQLite 3.45.1 and hash seed zero on a Ryzen AI Max+ 395 under WSL2. CPU 4 took 1.60 s
at 58,452 KiB peak RSS and CPU 9 took 1.98 s at 58,292 KiB. No models ran.

Build and total lookup times give CPU 4 then CPU 9 in milliseconds. Each index had
230 lookups per run. Final sizes sum each participant's in-memory database pages.
The gate validates and returns memories. FTS lookup produces scores before ranking.
Several arms share those scores, so these timings cannot isolate the candidate's cost.

| Index | KiB | Build ms | Lookup ms | CPU 4 p50/p95/p99 ms | CPU 9 p50/p95/p99 ms |
| --- | --- | --- | --- | --- | --- |
| `gate` | 3392 | 622.72 / 731.24 | 380.50 / 424.89 | 1.587/2.126/2.243 | 1.815/2.440/2.842 |
| `fts` | 816 | 8.86 / 9.83 | 42.40 / 45.90 | 0.160/0.365/0.430 | 0.175/0.397/0.506 |
| `user` | 448 | 4.51 / 4.94 | 20.49 / 22.64 | 0.074/0.199/0.234 | 0.081/0.215/0.282 |
| `concat` | 788 | 6.94 / 7.81 | 30.01 / 33.10 | 0.108/0.258/0.300 | 0.119/0.299/0.366 |

[data]: https://huggingface.co/datasets/RuiSumida/LUFY/tree/1b3fcb1682eae1f034ecdce03e183ebd3f34d179
[license]: https://creativecommons.org/licenses/by/4.0/
[paper]: https://aclanthology.org/2025.dnd-16.6.pdf#page=13
