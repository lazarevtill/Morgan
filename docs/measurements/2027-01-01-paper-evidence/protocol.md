# Do terms missing from a paper's abstract help recover evidence?

For retrieval engineers, this known-paper task measures whether a caller can improve
paragraph selection with a single weighted keyword request. The writer of a
[QASPER question][paper] saw the title and abstract. Terms absent from those fields
could be useful clues to an answer elsewhere. The same terms might instead be generic.
A positive result could justify an optional client recipe. An equivalent result from
SQLite alone cannot establish an advantage of the memory engine.

## Frozen inputs and scope

For operators, use [main][main] and the [admission rules](admission.md). Use every one
of the [653 retained questions](admission.json) from 187 validation papers. Preserve
all 8,598 paragraphs in their original order. The two readers agreed on the document
and reference digests before this design. No ranks were measured. No prompts or
generative models are involved. The test split stays closed unless development passes.

A known paper occupies one isolated in-memory database and one project, cleared before
the next paper. Store paragraphs through `MemoryGate` with import provenance,
`tool_observed` and a stable synthetic owner. Use fixed clocks and source order.
Cache the same document vectors for the life of one paper. Use current Morgan with no
floor or prefix, no facts or historical rows. Keep the title and abstract local to the
caller. Never send them or a prior question to the encoder. Use the paragraph text alone
for indexing except where a heading control explicitly includes more context.

Predict for all 653 questions before joining any labels. Each ranker receives an
ordered list of heading and text pairs, title, abstract and current question. No answer,
eligibility flag, original annotation, source ID as query text or future question may
influence ranking. Validate that every returned record has the expected identity,
owner, project and unmodified content. Stop on errors, cross-document hits, duplicate
IDs or unexpected fallback. Save only aggregates and ordered hashes.

## Rankers

For maintainers comparing simpler alternatives, retain the first 20 hits for packing.
If an arm needs fewer inputs, leave the others unused. Match depth and budget, count
extra ranking work and separate encoding time. Do not tune weights or pick a replacement
candidate after seeing outcomes.

1. Include empty output, source order and SQLite FTS5 BM25 over just the body. Use
   Morgan's quoted [OR expression][fts], unicode61 with remove_diacritics 2, ascending
   rank then insertion order. A distinct two-column FTS index uses heading and body
   weights of 1 and 1, then 2 and 1, on the original question.
2. Use the unmodified question through `MemoryGate` at top 20 with keyword-only
   search. Compare top 20 in order with standalone body FTS5. Also check parity
   on every transformed expression below. Report any difference and stop before scoring.
3. For each transformation start with the distinct terms from [content_words][words]
   in sorted order. Join terms with single spaces. Use raw when no content terms
   remain. Compare plain content words, removing words in the title alone, removing
   words in either title or abstract, and a rarity control that repeats each term
   present in at most a quarter of the paper's paragraphs. Use the same tokenizer
   on all fields. A subtraction that empties the query falls back to plain content.
4. **Primary candidate.** Use all content words once, then append each content word
   absent from both title and abstract once more, in sorted order. Submit this text
   to keyword-only gate recall. Compare with all controls, including the hard
   subtractions. The standalone SQL rendering of this very same recipe is a parity
   check. Count changes to the query text, ranked positions and delivered evidence.
5. Compare cosine ranking, equal reciprocal rank fusion of body BM25 and cosine
   (top 40 from each, constant 60, vector list first), and unmodified hybrid Morgan
   using the original question and actual sqlite-vec. Use cosine over the same
   unrounded embeddings for the external controls, with source order on exact ties.
   Count any differences between fused control and Morgan. Float32 storage and tie
   handling may differ. No graph expansion or reranking service is involved.

## Encoder and machine

Reproducers need the [local MiniLM configuration][prior] and its two file hashes.
Use the Apache 2.0 [MiniLM][mini] revision `4ca70771034acceecb2e72475f72050fcdde4ddc`
and its quantized AVX2 ONNX model. Use Morgan's [local functions][pool] for truncation at
128 tokens including special tokens and masked mean pooling. Batch up to 16 documents
in file order within a paper. Encode each original question separately. Count inputs
truncated before padding. Load only verified data files. No download or service at run
time. For package token counts use the same tokenizer with no truncation, padding or
special tokens. These counts are an encoder-specific proxy for text volume.

Use Windows x64 on a Ryzen AI MAX+ 395, Python 3.12.10, SQLite 3.49.1, sqlite-vec
0.1.9, PyArrow 24.0.0, Pydantic 2.14.4, NumPy 1.26.4, tokenizers 0.22.2 and
ONNX Runtime 1.17.3. Pin one logical CPU, one numerical thread and hash seed zero.
Allow 1.5 GiB process working set, 80 MiB scratch and 15 minutes per run. Use CPU 4,
then independently repeat on CPU 9 of the same host. Require identical ordered output
digests and report any timing differences separately. Record ingestion, encoding and
per-question retrieval times as observations only. No latency or accuracy claims about
live inference. No external system was run with a different corpus or model budget.

## Evidence and decision

For evaluators, pack each arm's first 20 hits in order, skipping a paragraph if it
would exceed the limit. Deliver at most five whole paragraphs in **4,096 bytes** of
compact UTF-8 JSON. Use an array of `[zero_based_paragraph_number,original_text]` pairs
under the current paper. Include brackets, commas, quoting and escaping. Empty output
is `[]`. No fragment can count as a citation.

Use all 517 positive questions across 181 papers for quality, including the 102 whose
every eligible reference requires multiple paragraphs. For each question compute
complete coverage of at least one reference. For recall, reciprocal rank, binary nDCG
at five and paragraph F1, take the best score for each metric over intact references.
A missing position earns zero. Use the shorter of five and the reference size for ideal
DCG. Report complete coverage for the multi-paragraph group and its complement.
Count only questions with at least one entire feasible reference in an oracle total.
Keep the other positives in all denominators. For cost count all 653 questions. The
136 without a mapped positive may have missing or visual evidence. Do not treat them
as negatives for abstention. No generated answers are scored.

Require the primary candidate to beat the strongest control on complete coverage by
**at least five percentage points**. That requires at least 26 extra complete sets
on validation to justify requiring the caller to obtain the title and abstract.
Require a positive 95% lower bound for the paired difference, no more than two
points of mean recall loss, no more than two points of complete coverage loss in
either group, and at most 10% extra mean delivered tokens versus the same rival.
Break ties for strongest control by lower mean delivered tokens, then name.
Bootstrap the 181 contributing papers with replacement, retaining every positive
question per draw. Use 10,000 draws from NumPy PCG64 seed 91073, select the best
control again in each draw and report the 2.5th and 97.5th percentiles of differences.
Require all gates on development and a new confirmation run. No other ranking arm
can be promoted here.

[paper]: https://aclanthology.org/2021.naacl-main.365.pdf
[main]: https://github.com/lazarevtill/Morgan/tree/d046439ec52519357627ae08ec51989b933b0056
[fts]: ../../../morgan_brain/memory/store/fts.py
[words]: ../../../morgan_brain/memory/knowledge/extract.py
[prior]: https://github.com/lazarevtill/Morgan/blob/09a12e72a20a19061796f3f58d7e002c9272d73b/docs/measurements/2027-01-01-quac-hybrid/protocol.md
[mini]: https://huggingface.co/sentence-transformers/paraphrase-MiniLM-L3-v2/tree/4ca70771034acceecb2e72475f72050fcdde4ddc
[pool]: ../../../examples/team-memory/onnx_eval_server.py
