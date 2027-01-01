# Does the previous speaker turn help retrieve a reply?

Memory engineers can use this offline study to decide whether adjacency deserves work in
Morgan. A short user reply may omit a word in the preceding question. Give a reply a
quarter of the preceding turn's lexical score. Compare with retrieving recent turns,
searching only user text and giving both turns equal weight. Freeze this rule once.
Morgan has no durable predecessor relation. Session metadata, insertion order and revision
links cannot supply one. No change to memory storage or active ranking follows from this test.

## Release and labels

Reproducers need the English [LUFY release][data] from Ryuichi Sumida, Koji Inoue and
Tatsuya Kawahara, under [CC BY 4.0][license]. The [study][paper] describes
participant-written questions after each conversation, shared first-day history across
chatbots and manual de-identification. This is an analysis of the public release. Do not
publish text, answers, participant identifiers, or per-question traces.

| File at `1b3fcb1682eae1f034ecdce03e183ebd3f34d179` | Bytes | SHA-256 |
| --- | ---: | --- |
| README.md | 3,027 | `7e803bf7a33dd1eaf561a658da38cde40f6607d2f12bb58620dc14e54b717d04` |
| turns.jsonl | 1,197,656 | `7c3b387c4b4022a035f988ee2e2178cb4e7f699663bf9b438c00d008aba04618` |
| qa.jsonl | 116,178 | `23855f2db9a6ed65894bfd508a6988b95dce990e633c0792fa7feaf4d0600ed4` |

Our pre-score inventory found 17 participants, one assistant name and four numbered
conversations per participant. Exclude the 68 opening system prompts. The other 4,186
turns alternate assistant and user. Each session is contiguous, with an explicit session
number in each spoken ID and increasing, gapless turn numbers. Known dates increase.
The date of one first session is missing for 23 rows and 11 questions. Do not impute it.

The paper reports 510 questions. The release provides 497 distinct questions. Seven
lack labels. Deduplicate one repeated reference. All 568 distinct question and evidence
pairs resolve to one user turn within that participant. Of these, 540 are in the named
session, 17 earlier and 11 later. Treat the session number as the inclusive cutoff.
Five questions refer to later turns as well as available ones. Count only the 557
available pairs. Report a sensitivity check removing those five questions entirely.
Each of the 490 labeled questions has accessible evidence. Keep the seven unlabeled
queries for counts only. Missing annotations cannot establish correct abstention.

## Freeze the comparison

Benchmark engineers should separate participants before any ranking. Sort by ascending
SHA-256 of compact JSON `[301,user_name]` encoded as UTF-8 without ASCII escapes. Use
eight participants for development and nine for confirmation. Stop on an unmatched ID,
ambiguous order, missing denominator, unavailable label set or unexpected input. Use
only local files. No code from the dataset, model calls or participant data in logs.

Create a fresh, isolated index per participant and session prefix or grow each index
in session order. No future text can contribute even to term statistics. Use all spoken
turns through the named session. Index only original content, in order. Use the original
question, never its answer, evidence IDs or author metadata, as the query. At most eight
distinct IDs may be returned. Count original target UTF-8 bytes, with a common 8,192-byte
body ceiling. Even eight copies of the longest spoken turn (674 bytes) fit. A matching
predecessor earns no separate credit and is never silently included.

Use CPython 3.12.3 and SQLite 3.45.1, hash seed zero, Morgan
`9226100f5596468749b3f58f12690eca59c704ae` with backend `none`, no facts or floor. Use
[the production tokenizer and query compiler][fts] in all FTS5 indexes. Define
`s(i) = max(0, -bm25)` for a match and zero otherwise. Break ties by earliest
insertion. Return only positive scores for search. Keep chronological controls separate.

1. Return nothing, the eight most recent spoken turns, or the eight most recent user
   turns, newest first.
2. Run actual `MemoryGate.recall` and independent standalone FTS5 on all spoken
   turns. Require identical ordered IDs on every query, including empty queries.
3. Filter to user targets **before** truncation on the all-turn index. Also build a
   separate user-only index. This is a strong, label-informed prior. The aggregate
   pre-score inventory revealed that every annotated reference was a user turn.
4. On the all-turn index, rank user targets by predecessor score alone or by the
   unweighted sum of both scores. Also compare a user-target index concatenating
   preceding and target text with one newline between them.
5. The single candidate ranks user targets by `s(i) + 0.25 * s(i-1)` on the all-turn
   index. No predecessor contributes across an excluded turn or session boundary.

Use off-panel synthetic cases for session and participant boundaries, empty matches,
ties, repeated terms and budget. Record cost separately for construction, index size
and lookup where attributable. Shared scoring work precludes an independent speed claim.
No dense retrieval, fusion or external memory system is compared. The estimand is the
value of an explicit turn relation at fixed lexical settings.

## Decision

Reviewers should reject a rule that fails to improve the chance of finding any cited
turn for a typical participant. Compute Hit@8 per participant over labeled questions,
then average equally across participants. Compare with the largest mean among **all**
controls, including the label-informed ones. Five percentage points represents one
more successful retrieval per twenty questions. Require this margin on both splits.

- Resample participants with replacement 10,000 times using Python
  `random.Random(301).choices`, one full paired panel per draw in split order.
  Recompute the strongest comparator within each draw. Use sorted ranks 250 and 9,750.
  Require a strictly positive lower bound on the difference.
- Require no more than 0.02 absolute loss against the highest macro MRR@8 on each
  split. On confirmation also require wins for at least seven of nine participants
  versus the strongest overall Hit@8 control, against each in case of a tie.
- Report Hit@1, MRR@8, labeled-turn Recall@8, binary nDCG@8, coverage of every
  available labeled turn, returned IDs and bytes, and promotion or loss of labeled
  turns versus the user filter. Treat multiple citations as a set. No claim that all
  are necessary for an answer. No answer generation, citation accuracy or grounding score.

Stop before confirmation on development failure. Publish only aggregate results and
hashes. A positive outcome merits a second corpus. Eight or nine clusters provide
limited uncertainty estimates, even with resampling. No tuning on the other split.

Budget per run is one CPU, 512 MiB RAM, 100 MiB scratch and ten minutes. No download
beyond the pinned release, no model, provider, account, GPU or deployment.

[data]: https://huggingface.co/datasets/RuiSumida/LUFY/tree/1b3fcb1682eae1f034ecdce03e183ebd3f34d179
[license]: https://creativecommons.org/licenses/by/4.0/
[paper]: https://aclanthology.org/2025.dnd-16.6.pdf#page=13
[fts]: https://github.com/lazarevtill/Morgan/blob/9226100f5596468749b3f58f12690eca59c704ae/morgan_brain/memory/store/fts.py
