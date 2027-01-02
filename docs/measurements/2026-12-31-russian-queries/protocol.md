# Does preserving accents help rank judged Russian passages?

Search maintainers can check the claim behind [#195][pr] on original spellings.
The [MIRACL][paper] census in that PR observed 280 corrected SQLite token groups
in 1,252 Russian questions. All 280 already used NFC. That inspection used no
relevance labels. The compiler is now frozen. This study measures whether the
intended grouping also ranks the right passages higher.

## Material and scope

Benchmark engineers should use the [MTEB][mteb] [MIRACLReranking release][pool]
(`ab6f54eff185a84bc1f6ab96b56bc7df87433228`, CC BY-SA 4.0). Keep only its
four Russian development Parquet files from `ru-*/dev-00000-of-00001.parquet`.
The source is MIRACL, Zhang et al., 2023, with preparation by MTEB contributors.
Use the original [Apache-2.0 topics][topics] solely to reconcile question coverage.
Keep all data outside Git. Publish aggregate measurements and opaque identifiers.

| Local file | SHA-256 |
| --- | --- |
| ru-corpus.parquet | `80c59e8dddbb8614bbb52ec9fe948de57bf762a6e9520970bb66b5d0d8581b1e` |
| ru-qrels.parquet | `3644cc0f2565777ed94ce9d044d3fd94cca065ffccc46437b8b45c21c187a408` |
| ru-queries.parquet | `b2db8886d0f40671c9e72aac59e2e72c14069c1b83be378dc9c18b8e12bbd647` |
| ru-top_ranked.parquet | `a6aa5c63c9ee9c20c8183272f0322308e135161b2046c32792c24a4dd642610e` |
| ru.tsv | `91a7c3b6d21f79a12b5330f0a62811962f9370a0bf539cba8b3fecaa095f0616` |

There are 1,247 MTEB queries and 124,700 rows each in its candidate corpus
and judgments. They have local IDs. Exact-text joins to the 1,252 original
queries are descriptive only. Report unmatched or ambiguous questions, offsets
from the 280 affected questions, and duplicate or conflicting labels. Do not
transfer original passage judgments. Do not assume the supplied candidate order
is a retriever result. This panel tests lexical ranking inside fixed lists.
It cannot establish full-corpus recall, answer quality or production benefit.

## Admission and split before scoring

Reviewers should stop if hashes, schemas, counts, binary labels, unique IDs,
100 distinct candidates per query or agreement among lists, judgments and
passages fail. Keep duplicate text and repeated judgments on distinct IDs.
Use original strings unchanged and project a nonempty title followed by a newline
and the body, otherwise the body. Do not index IDs, ranks or judgments. Check
each query and projection for admission with Morgan's credential check before
storage. Stop on refusal or empty input. No passage text in logs or results.

Connect queries with equal canonical question text, and those sharing a body
that has a positive judgment anywhere. Canonicalize only for grouping with
NFC, case folding and whitespace collapse. Use sorted component query IDs
joined by newlines with prefix `195\n`. Assign to development if the SHA-256
digest as a big-endian integer modulo 100 is below 40. Reserve the rest.
Report sizes, negative-only shared bodies and a digest of assignments.
This separates shared positive text. It cannot separate every related topic.
Predefine exposure as a difference between the original quoted operand groups
and native token-by-token OR on the unchanged question. Count each ID once.
Require at least 100 components and 30 exposed components per split, and
at least one positive per query. Defer on insufficient coverage.

## Matched ranked lists

Implementers should run one external driver from two clean checkouts,
`98c49391e0e689aca86d11352760b2f4be01a54f` (original) and
`66de321c323dd30af51729913d34ce789207af34` (candidate). Hold code and
inputs fixed after preflight. Insert all 100 passages for one question into
a new in-memory database through MemoryGate. Give each a fixed owner, project,
UTC time, tool-observed source and local ID. Sort by the SHA-256 digest of
`195\n` plus candidate ID. This avoids using the supplied order to break ties.
Use a fixed clock, no embedder, no facts and keyword-only recall at k=8.
Check returned identities, content, scope, and source. Close each database.
Do not pad missing results with nonmatches.

For controls, use empty context, original Morgan on the whole NFC-normalized
question, and SQLite FTS5 BM25 on separately quoted native tokens. Use the
same projected content, insertion order, tokenizer and depth. Extract terms
in order through fts5vocab(instance) with unicode61 remove_diacritics 2. For
exposure, compare tuples of native terms per original Python `\w+` operand
to the singleton groups in that native list. Check a direct lookup using the
active compiler against each actual gate ranking. As a tie sensitivity check
also rank each compiled expression with rowid descending within exact ties.
Do not infer retrieval quality from the order supplied by the dataset.

## Decision rules

Reviewers should judge mean binary nDCG@8 over all questions and over the
exposed subset. Discount rank r from one by 1/log2(r+1). Divide by the ideal
for up to eight local positives. Also report hit@1 and @8, recall@8 as the
fraction of positives, MRR@8, all-positive coverage@8, empty lists, changed
orders, wins, ties, losses and lost or gained hits. Report unchanged controls
and sensitivity to tie order. Use paired candidate minus original differences.
For each population resample its components with replacement 10,000 times
using Python Random(301), drawing the same count with randrange in sorted
component order. Weight questions equally within each resampled panel.
Take sorted indices 249 and 9749 as the interval. Report each split separately.

Require the lower bound to exceed -0.005 overall and -0.020 among exposed
questions on each split. Exposure is roughly one fifth, so an overall limit
alone could hide concentrated losses. Require identical unexposed orders and
no wrong identity, source, scope or control mismatch. Stop on development
failure. Advance only after a second process reproduces assignments, lists and
decisions on development. Diagnose lost hits even if the aggregate passes.
Call a gain only on confirmation with at least +0.010 overall and +0.050
exposed, positive lower bounds in both, no reversal under the tie control
and performance at least equal to NFC on both populations. Otherwise report
only noninferiority or an inconclusive result. The exposed subset motivated
this study, so it is evidence about a known class of queries.

Use Windows on a Ryzen AI Max+ 395 with CPython 3.12.10, SQLite 3.49.1,
Unicode 15.0, sqlite-vec 0.1.9, PyArrow 24.0.0 and hash seed zero. Run each
process on one logical CPU, 4 then 9. Limit each arm to 30 minutes, 512 MiB
RAM and 20 MiB output. Record runtimes as costs only. No models, network
services, owner data or external code loaders. Defer on budget exhaustion.

[pr]: https://github.com/lazarevtill/Morgan/pull/195
[paper]: https://aclanthology.org/2023.tacl-1.63/
[mteb]: https://github.com/embeddings-benchmark/mteb
[pool]: https://huggingface.co/datasets/mteb/MIRACLReranking/tree/ab6f54eff185a84bc1f6ab96b56bc7df87433228
[topics]: https://huggingface.co/datasets/miracl/miracl/resolve/5be20db9509754dadad47689368639fcec739c00/miracl-v1.0-ru/topics/topics.miracl-v1.0-ru-dev.tsv
