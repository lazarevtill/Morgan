# Does a smaller RRF constant help on short lists?

Retrieval maintainers can use this test to decide whether to spend a later
experiment on changing episodic fusion. At `ec464feac62fe2a5da4d44515b10fd3ec7a05a9e`
[Morgan](../../../morgan_brain/memory/module.py) supplies at most 16 vector
and 16 keyword IDs to [RRF](../../../morgan_brain/memory/recall/fusion.py) for eight
slots. At the default constant 60, two sixteenth places beat an unmatched
first place. Transferring the [handbook](../../../morgan_brain/team_handbook.py)
constant 10 reverses this pair. Test only that transfer. The [handbook
measurements][prior] used different lists and had mixed results.

[Cormack et al.][rrf] selected 60 empirically. [Bruch et al.][cc] found
sensitivity to the constant and strong score combinations. [Recent work][depth]
explains the sensitivity to truncation. None establishes the right value here.

## Material and admission

Benchmark engineers should use the original [MIRACL][paper] dev sets, the
[official topics and binary judgments][labels] and the three [archived
runs][runs]. Both repositories specify Apache 2.0. Use [the byte counts
and SHA-256 values](inputs.json) before parsing. Fetch no scripts.
Pass one folder per language with topics.tsv, labels.tsv, bm25.gz, mdpr.gz
and hybrid.gz, preserving original bytes. Publish aggregates and digests only.

Russian is development. Its [published top-100 availability][availability]
is known, including a hybrid advantage. No new fusion ranking was inspected.
Finnish then Japanese form one confirmation test only if development passes
twice. Their topic files were used to count spelling patterns. Their run
hashes and labels were pinned before this experiment. No model fitting,
threshold search, language substitution, or rerun on a new split is allowed.

Keep every topic. Count missing and short lists explicitly and give absent
entries no credit. Stop on a missing topic key in the judgments, no positive,
duplicate topic ID, malformed input, unknown topic, conflicting label, nonfinite
score or duplicate ranked ID. Count and collapse identical duplicate judgments.
Use original IDs throughout. Connect questions sharing a positive ID or a
question after NFC, case folding and whitespace collapse, transitively within
language. Require at least 700 topics and 400 components per language for
a paired comparison. Keep text, passages and decompressed runs out of Git.

## Arms and scoring

Reviewers can compare all arms using eight unique positions with no padding.
Read six-column gzip rankings by descending numeric score with file order
breaking ties, as in the [archive reader][reader]. The score is column five.
Take the first 16 per source for every matched comparison.

1. Empty context, BM25 alone and mDPR alone.
2. Alternate mDPR and BM25 at each rank, discarding repetitions.
3. Sum the two min–max normalized scores with equal weight. Normalize within
   each prefix. Missing documents and flat prefixes contribute zero. Break
   ties by first appearance in mDPR followed by previously unseen BM25 IDs.
4. Call Morgan's RRF with dense first and constants 60 and 10. Preserve
   its stable ordering. These are the incumbent and candidate.
5. Repeat both constants with keyword first at depth 16, then separately
   dense first at depth 64. Report positive coverage ceilings of both unions.
   The published hybrid is descriptive only. Its input depth differs.

Use binary nDCG@8 with discount 1/log2(rank+1) at one-based ranks and ideal
based on all original positives, capped at eight. Give unjudged entries zero
gain. Report mean reciprocal rank, hits at one and eight, mean fraction and
all-positive recall at eight, and counts of positives, zeros and unjudged
results. For the two constants give paired nDCG wins, ties and losses,
changed lists and unjudged additions. Check nDCG after removing unjudged
entries from the eight without refilling, and on the common fully judged
subset when present. Flag reversals.

## Decision and cost

The benchmark owner should compare mean candidate nDCG with the maximum mean
of BM25, mDPR, alternating, score sum and incumbent. Aggregate by topic within
language, then give languages equal weight. For the paired interval sample
whole components with replacement as many times as there are components,
including all their rows. Sort components by smallest topic ID as strings.
Use one Python Random(301) per panel, randrange, 10,000 draws with languages
in the order above within each draw. Recompute the strongest comparator
every draw and use sorted differences at indices 249 and 9749.

Require at least +.020 and a strictly positive lower bound on development
and confirmation. Two points at unchanged depth justify a native follow-up.
Require a positive margin in each language, at most .010 loss to incumbent
on each of hit@8 and recall@8, and no reversal against incumbent with either
keyword-first ties or condensed lists. A shortfall stops the study. Passing
would motivate a Morgan experiment. It cannot justify a default change on
external runs alone. Pooling biases and unknown relevance still apply.

Use Python 3.12.10 on Windows, hash seed zero, Ryzen AI Max+ 395, CPU 4 then
independent CPU 9. Allow 300 seconds and 512 MiB per language per process,
under 90 MB additional compressed data and 2 MiB of receipts. No models,
generation, external APIs for inference, runtime changes or personal data.
Do not infer latency, token cost or answer quality from list replay.

[rrf]: https://cormack.uwaterloo.ca/cormacksigir09-rrf.pdf
[cc]: https://arxiv.org/abs/2210.11934
[depth]: https://arxiv.org/abs/2608.07152
[prior]: ../2026-12-22-handbook-retrieval-tuning.md
[paper]: https://aclanthology.org/2023.tacl-1.63/
[labels]: https://huggingface.co/datasets/miracl/miracl/tree/5be20db9509754dadad47689368639fcec739c00
[runs]: https://huggingface.co/datasets/miracl/mmteb-miracl-reranking/tree/6d1962c527217f8927fca80f890f14f36b2802af/data
[reader]: https://huggingface.co/datasets/miracl/mmteb-miracl-reranking/blob/6d1962c527217f8927fca80f890f14f36b2802af/mmteb-miracl-reranking.py#L75-L92
[availability]: https://github.com/lazarevtill/Morgan/pull/197
