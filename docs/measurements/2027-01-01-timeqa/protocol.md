# Can the distance between a year and a query word select the right evidence?

Retrieval engineers can use this preregistration to test one cheap client-side
ordering rule. A question can have the same wording for two different periods.
The hypothesis is that a matching year near another query word identifies the
right passage more often than counting year mentions or using semantic similarity.
Treat this as evidence selection on one known page. Dates in prose confer no
validity, disclosure or execution authority.

## Inputs and independence

Reproducers should use [Chen et al.][paper], their [human-paraphrased data][data]
at `38b05989070c1168b2bef3d5a2656afeeba763dc` and the authors' [license][terms]
(BSD-3-Clause for data and code). Only static JSON enters the harness. Keep
Wikipedia text, questions, answers and vectors out of published results.
Use the complete training file as development. Freeze its 4,064,336 bytes at
SHA-256 `99eec0514569ecbdea087ae3751a1e7d5ae0e45fcf82f9b4e9226f30967939b5`.
Reserve `human_annotated_test.json` (3,542,514 bytes, Git blob
`022b5bd480add30065c6c89a589e6810557fb3ba`) until all development gates pass.

Preflight covered schema examples, several question pairs, offsets and cohort
sizes. There are 320 property records from 318 articles, 15,655 paragraph
positions and 1,171 questions. Every nonempty answer span equals the indicated
half-open slice of its paragraph. There are 982 questions with such spans.
A further 189 have only an empty marker at paragraph and offsets zero. Count
returns on them separately. Do not treat paragraph zero as their answer.

No normalized article titles overlapped the 721 distinct titles in the prior
[QuAC validation file][quac]. Compare titles only, after removing the wiki path,
percent decoding, NFKC normalization, replacing underscores with spaces,
case folding and joining Unicode word runs with one space. QuAC SHA-256 is
`09e622916280ba04c9352acb1bc5bbe80f11a2598f6f34e934c51d9e6570f378`.
Use the same word normalization on bodies and questions. Link records with
the same normalized title, whole body or nonempty question. Keep every question,
including duplicate wording. Resample linked pages together.

If development passes, freeze a separate confirmation manifest before inference.
Exclude test components sharing any normalized title, body, nonempty question
or full supporting paragraph with development and any QuAC title. Publish all
counts, including removed components. Defer if fewer than 25 independent
components with eligible pairs remain. A confirmation pass is necessary before
considering product work, together with transfer to actual handbook chunks.

## Fixed retrieval and budgets

Engineers should use the [Morgan package][base] at `d046439e`. Rank original
paragraphs within each property record, including repeated pages, without
titles, link, property, labels, prior turns or answer text supplied separately.
The only inputs to the ranker are the original paragraph strings and questions.
Use one blank-metadata handbook chunk per paragraph with a stable one-based line
number. This isolates ordering. There are 171 paragraph positions longer than
the normal 1,200-character limit. No real service receives these chunks.

Return at most two distinct whole passages from the first 20 positions per order.
Scan in rank order, skipping any passage that would exceed **2,400 UTF-8 bytes**
of combined source text. This allows two ordinary 1,200-byte paragraphs. No
titles, separators, citation wrappers or prompt overhead enter the budget.
Record delivered bytes, words and untruncated WordPiece tokens. Never truncate
source text at an encoder boundary. Report the ceiling for fitting all annotated
paragraphs, including questions with more than two supports.

Compare empty retrieval, first paragraphs in source order, SQLite FTS5 BM25
(quoted distinct OR terms from Morgan's word pattern, rank then ordinal), Morgan
handbook lexical, uncut dense cosine, cutoff cosine, equal reciprocal rank
fusion of SQLite and uncut cosine, and Morgan hybrid. Preserve the native
strict 0.2 cutoff, identifier priority, source-order ties and RRF constant 10.
Use full orders before capping. Require lexical and hybrid parity with
`HandbookIndex.search(limit=20)` on first and last queries per record. Reject
fallbacks, duplicate positions and invalid ordinals. Also rank SQLite with
four-digit years replaced by spaces in the question.

Use the [Apache-2.0 MiniLM encoder][model] at
`4ca70771034acceecb2e72475f72050fcdde4ddc` without a prefix. Verify both
files. Use Morgan's [local functions][pool] without a server. Batch at most
16 `Chunk.searchable` inputs from one record. Encode each question alone.
Use CPU-only masked mean, normalized 384 dimensions, 128 tokens including
special tokens. Report truncation. Pretraining may include Wikipedia.

| File | Bytes | SHA-256 |
| --- | --- | --- |
| [AVX2 ONNX][weights] | 17490869 | `7b411e18f5974428b388be5667cf76d57c2a52968e1d6b0153a30a8ccfb34204` |
| [Tokenizer][tok] | 466248 | `a9576e4dadfe7f78f071a1c00ba6902cc83ec6ed7e9b590ee974950bd4d54393` |

## Year controls and candidate

Reviewers can isolate the effect of proximity from simple year matching.
Use case-folded Unicode word runs (`\w+`) as tokens. A year token is exactly
four ASCII digits. The query content words are nonnumeric tokens of length at
least three except `the and who what when where which was were has had have
did does for from between with that this his her its their during how`.

1. Count distinct query years present per paragraph. Compare year count with
   source ordinal as a tiebreaker over the whole page. Also apply a stable
   descending year count sort to the top 20 of SQLite, Morgan lexical, RRF
   and Morgan hybrid separately.
2. For each matched year measure the smallest absolute difference between a
   position of that year and a position of any query content word in the
   paragraph. For ties on positive year count prefer the smaller sum over
   those years. Use infinity if the paragraph contains no query content word.
   Keep base order on remaining ties and within the zero count group.
3. The sole candidate is this second rule applied to the **top 20 of Morgan
   hybrid**. Run the same rule on the other three orders as portability
   controls. Only reorder existing results. Never widen scope or copy an
   answer into a query.

## Scoring and stopping

Evaluation leads should separate passage recovery from generated answers.
Within each property record take every unordered pair of distinct case-folded
questions that become identical after replacing both four-digit years with
underscores. Use exactly two occurrences of `(?<!\d)\d{4}(?!\d)` in each,
without altering other characters. Require nonempty annotations, disjoint
case-folded answer sets and disjoint support paragraph sets of size one or two.
Use the original indices even if the wording repeats elsewhere.

A pair passes when **both** questions recover every annotated paragraph and
each first returned paragraph belongs to its own support. This is a conservative
measure of complete annotated coverage. A single occurrence may sometimes
suffice to answer. Average pair successes within each component, then average
components equally. Report the raw 191 development pairs on 37 pages with
136 distinct page-question strings. Also report first results in the other
question's support, identical orders after packing, per-question recall,
complete coverage, reciprocal rank, binary nDCG at two, missed support and
returns on empty markers. Keep all 982 positives in the full-panel scores.
Break down by query year count, pair inclusion and infeasible evidence.

Compare the candidate with the strongest competing order, including the
portable proximity controls. For ties choose the lexically first arm name.
Require all of the following on development and again on disjoint confirmation.

- Gain at least five percentage points of component-average pair success.
  Recompute the strongest competitor on each of 10,000 paired bootstrap
  resamples of whole pair-bearing components using NumPy default RNG seed 301.
  Require the 2.5th percentile above zero and report the 97.5th. With few
  pages a result can depend on one subject. Require a strict win on at least
  60% of components over the strongest observed competitor.
- No increase in the count of wrong-period first results versus that
  competitor. No loss over two percentage points in complete coverage across
  all positives compared with the best full-panel arm. Require total returned
  tokens over all questions within 110% of the year-count SQLite order.
- The independent run must reproduce the ordered evidence and scores. Stop
  for any unexpected scope, corpus or lineage difference. Keep failures.
  A failed gate leaves the test split closed. No default or service changes.

Five points would justify investigating an extra passage scan, and the loss
and cost caps rule out helping only the selected contrasts at broad expense.
These are engineering thresholds. This small study cannot establish general
temporal reasoning, permission safety across unrelated spaces or a causal
effect on answer quality.

## Run limits

Operators should use one pinned CPU per run, 768 MiB RAM, 60 MiB of additional
scratch per operator, 15 minutes per run and only already provisioned model
files. Record CPU time, total elapsed time, peak resident memory, encoding
batches and per-question ranking p50, p95 and p99. Repeat independently on
CPUs 4 and 9 of one Windows host. No GPU, remote inference, model download,
chat prompt, live database, credential, private data or provider cost.

[base]: https://github.com/lazarevtill/Morgan/tree/d046439ec52519357627ae08ec51989b933b0056
[paper]: https://arxiv.org/abs/2108.06314
[data]: https://raw.githubusercontent.com/wenhuchen/Time-Sensitive-QA/38b05989070c1168b2bef3d5a2656afeeba763dc/dataset/human_annotated_train.json
[terms]: https://raw.githubusercontent.com/wenhuchen/Time-Sensitive-QA/38b05989070c1168b2bef3d5a2656afeeba763dc/README.md
[quac]: https://s3.amazonaws.com/my89public/quac/val_v0.2.json
[model]: https://huggingface.co/sentence-transformers/paraphrase-MiniLM-L3-v2/tree/4ca70771034acceecb2e72475f72050fcdde4ddc
[weights]: https://huggingface.co/sentence-transformers/paraphrase-MiniLM-L3-v2/resolve/4ca70771034acceecb2e72475f72050fcdde4ddc/onnx/model_quint8_avx2.onnx
[tok]: https://huggingface.co/sentence-transformers/paraphrase-MiniLM-L3-v2/resolve/4ca70771034acceecb2e72475f72050fcdde4ddc/tokenizer.json
[pool]: ../../../examples/team-memory/onnx_eval_server.py
