# Can a prior prediction improve the second passage?

Retrieval engineers can use these two development tests to decide whether to
invest in a caller-managed history feature. [Choi et al.][quac] show why
questions in a dialogue may depend on earlier turns. [QuReTeC][q] and
[ConvDR][d] study learned conversational retrieval. Here we test two cheaper
rules using the preceding question and a predicted position. Neither rule
uses a previous answer. This is a new exploratory screen on previously
measured development data. No result here by itself justifies a runtime change.

## Data and access

Evaluators should use the [frozen split and labels][split] and [input
manifest][manifest] at Morgan `7bbd8baeba981bba29a6e83131974484177e0fb1`.
Its memory package is identical to `9226100f5596468749b3f58f12690eca59c704ae`.
Use the [public QuAC validation JSON][data] under the [download terms][terms]
(CC BY-SA 4.0). Check file and assignment hashes. Use only development,
361 linked article or text components, 498 dialogues and 3,679 questions.
Keep the other 3,675 turns unranked, unembedded and unscored. Do not retune
the rejected IDF cutoff. A passing rule needs a new preregistration and
independent transfer evidence before adoption.

Read the same known section per dialogue. Strip only the terminal marker.
Use nonoverlapping windows of 100 whitespace-delimited runs with the original
offsets and whitespace. Deliver up to two distinct whole windows, 200 words
at most. Construct each query as previous question, one space, then current
question. Use current alone on turn one and as a separate diagnostic on all
turns. Pass no titles, reference answers, future turns, IDs or labels to a
ranker. Finish prediction before scoring. Keep advice from the previous
turn local to this one dialogue. Compute its anchor from that question
**alone**, to prevent information from two turns back. Reset on every new
dialogue or missing hit. Refuse unexpected inputs, fallbacks and cross-section
results. Use no personal data, persistence, services, network inference or
remote code. Publish hashes and aggregates only.

## Matched controls

Implementers should build each ranker once per section. Keep at most the
first three window positions after ranking the complete list. Preserve
source order on score ties. Include empty retrieval and the first two
windows in source order.

1. Use Morgan's actual handbook lexical ranking with blank metadata and
   distinct synthetic line numbers. Compare SQLite FTS5 with unicode61,
   quoted distinct OR terms as in the prior screen and BM25 ascending.
2. Compare dense cosine alone, both uncut and with Morgan's strict 0.2
   lower cutoff. Use the same vectors for every arm.
3. Use the native hybrid with `_LexicalIndex.rank`, `_normal`, `_ranks` and
   `HandbookIndex._rank`, including exact-key priority, reciprocal rank
   constant 10 and the same cutoff. Require ordered parity with
   `prepare` and hybrid `search(limit=3)` on at least first and last turns
   of every section using the same vectors. Compare conventional fusion of
   SQLite and uncut cosine with equal reciprocal weights and constant 10.
   Require the previous contextual lexical results, 2,253 Morgan hits and
   2,240 SQLite hits, before interpreting any differences.

Use the [Apache-2.0 MiniLM model][model] at
`4ca70771034acceecb2e72475f72050fcdde4ddc` with no prefix. Check both
files by size and SHA-256 before loading. Read only model data locally.
Reuse the [reference pooling functions][pool] without starting a server.
Batch up to 16 `Chunk.searchable` inputs from one section. Encode questions
one at a time. Reuse the identical first-turn result. Count truncation at
128 tokens including special tokens and excluding padding. Normalize 384
masked-mean components. The small quantized encoder may have encountered
related Wikipedia text during training. No claim of disjoint pretraining.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `onnx/model_quint8_avx2.onnx` | 17490869 | `7b411e18f5974428b388be5667cf76d57c2a52968e1d6b0153a30a8ccfb34204` |
| `tokenizer.json` | 466248 | `a9576e4dadfe7f78f071a1c00ba6902cc83ec6ed7e9b590ee974950bd4d54393` |

## A. Replace the second window

Maintainers should require a gain large enough to justify the extra history
and lookup. Keep hybrid rank one. Replace rank two with rank three only
when it is strictly nearer by absolute window distance to the prior hybrid
anchor. Preserve order on ties, a missing anchor or fewer than three hits.
Compare all two-window raw controls, the same rule on lexical, SQLite and
conventional fusion using their own anchors, and two hybrid alternatives
that choose the earlier position or the nearer position to current rank one.
For a ceiling, let an oracle keep rank one and choose the better of two and
three wherever the candidate can consider both. Only the oracle sees labels.

Require at least **three percentage points** more complete positive hits than
the strongest control (88 additional positives), unchanged top one and
negative return decisions versus raw hybrid, and a positive paired lower
bound. The effect must beat even a simpler rank swap after paying for a prior
prediction. Report changes, gains, losses, first turns, follow-ups and spans
requiring adjacent windows. Stop after development on any miss, including an
insufficient oracle ceiling.

## B. Suppress the second window

Context builders should check a separate policy on unmodified hybrid
results. Return only rank one when lexical, cutoff cosine, current hybrid
and previous hybrid all put that window first. Otherwise preserve the two
results. Never suppress the first hit. Compare fixed one and two windows
for each raw engine, lexical and cosine agreement alone with current hybrid,
previous agreement alone, and a label-free control thinning the same hybrid
lists. For thinning, sort eligible rows by SHA-256 of UTF-8 question ID,
suppress second windows in that order and stop as soon as at least the
candidate's total words have been saved. Report the overshoot. Count how
many words an oracle could save by dropping every unnecessary second window
without losing any positive hit.

Require **20% fewer returned words** than hybrid two, at most two points
less positive recovery than the best raw two-window engine, at least 5% fewer
words than the cheapest simpler arm within that quality tolerance and more
positive hits than thinning. Compare thinning separately because it uses the
observed aggregate budget. Require positive paired lower bounds on the cost
advantage over eligible simpler arms. The 20% target represents useful
context savings. The smaller 5% margin prevents choosing a more complicated
solution for negligible extra savings. Stop after development if trigger
volume or any other gate fails. This rule cannot repair false returns.

## Scoring and execution limits

Reviewers should keep all 2,927 positives and 752 negatives. Count a positive
hit only when the union covers one complete valid reference span. Retain
disagreements and unusable references. A strict majority of human
`CANNOTANSWER` votes is a negative. Only an empty return correctly abstains.
Report recovery at one and two, reciprocal rank of first complete support
(1, 0.5 or 0), windows, words, UTF-8 bytes and untruncated MiniLM content
tokens without padding or special tokens. These are retrieval counts.
Alternative spans and jointly necessary windows lack independent graded
judgments for nDCG. No answer, generation cost or citation claim follows.

Compare contextual arms for decisions. Keep current-only results descriptive.
Resample whole components with replacement 10,000 times, seed 301 using
NumPy default_rng, recomputing the strongest rival within each draw.
Report paired percentile 95% intervals, with a positive 2.5th percentile
required for each of the two possible advances. Include descriptive
intervals for raw hybrid versus lexical and conventional fusion. No tuning,
further confirmation or deployment for failed rules.

Use Windows x64, Ryzen AI MAX+ 395, one pinned logical CPU per run (4 then
9), Python 3.12.10, SQLite 3.49.1, ONNX Runtime 1.17.3 CPU only, NumPy
1.26.4 and tokenizers 0.22.2. Set hash seed zero, one thread and tokenizer
parallelism off. Allow 512 MiB RAM and 10 minutes per execution, 18 MB of
weights and tokenizer, 9 MB of public data and 32 MiB extra per run. Count
encoder calls and elapsed time, observe peak working set and report repeated
runs on the same machine. Run the pinned implementation independently and
require matching score and ranking digests. The benchmark has no persistent
index and does not estimate service latency or multi-user throughput.

[quac]: https://aclanthology.org/D18-1241/
[q]: https://arxiv.org/abs/2005.11723
[d]: https://arxiv.org/abs/2105.04166
[split]: https://github.com/lazarevtill/Morgan/blob/7bbd8baeba981bba29a6e83131974484177e0fb1/docs/measurements/2027-01-01-quac/protocol.md
[manifest]: https://github.com/lazarevtill/Morgan/blob/7bbd8baeba981bba29a6e83131974484177e0fb1/docs/measurements/2027-01-01-quac/manifest.json
[data]: https://s3.amazonaws.com/my89public/quac/val_v0.2.json
[terms]: https://quac.ai/
[model]: https://huggingface.co/sentence-transformers/paraphrase-MiniLM-L3-v2/tree/4ca70771034acceecb2e72475f72050fcdde4ddc
[pool]: https://github.com/lazarevtill/Morgan/blob/7bbd8baeba981bba29a6e83131974484177e0fb1/examples/team-memory/onnx_eval_server.py
