# Does a second search for the page recover more complete evidence?

Retrieval engineers can use this protocol to test a caller-side recipe for a pooled
handbook. [Doc2Dial][paper] links replies to spans of one source. A short follow-up
question can name the right passage without repeating the page topic.
[Prior research][shared] separates document retrieval from passage retrieval on
a different task. Here the second search can only reorder the first 20 passages.
It might suppress the correct passage when the conversation changes topic.

## Frozen task and limits

Reproducers should use [the admitted data](admission.md) and [manifest](admission.json)
without reassigning pages. Use just the 74 development components, 891 chunks and
3,538 replies first. Require a pass and independent reproduction to open confirmation
with 74 different components, 858 chunks and 3,454 replies. The [previous validation
comparison][prev] supplied the page. The new panels use only disjoint training pages.
Every required set fits the delivery budget. All eligible replies count once.

Use the [main package][base] on one CPU. Supply only the corpus and one query pair at a
time. C is the current user text. H joins the last three available user texts,
including C. Never include an agent reply, query number, page key, source ID hint,
reference, repetition flag, label or a previous result. Rankers receive only the
opaque paths used for citation. Never use page adjacency. Fix corpus order for ties,
so the comparison is conditional on these distractors and this source order.
Allow no cross-request learning or query cache. Score only after retrieving.

Rank the top 20, retain up to **three whole chunks** in rank order and skip any chunk
that would exceed **3,600 bytes** in the compact UTF-8 JSON list of original payloads.
Count brackets, punctuation and all source fields. Save no question text or individual
results. A citation must match its entire original payload including path, commit and
line numbers. Stop on any mismatch, duplicate returned index, admission failure, changed
digest, missing result, or silent hybrid fallback.

## Candidate and controls

For readers assessing the added page index, all two-list methods use one-based ranks.
Each hit contributes `1 / (10 + rank)`. An absent rank contributes zero. Break ties
by original chunk position. The candidate **page** reorders only Morgan's lexical top
20 for C by adding the rank contribution of the containing page for H to the original
rank contribution. Preserve priority by descending number of distinct exact identifiers
from C before comparing scores. Bare identifiers must still name a matching chunk.

Use [HandbookIndex.search][book] for Morgan lexical and hybrid, verifying mode and
citation fields. The heading and path are included once as defined by `Chunk.searchable`
in all passage indexes. The whole-page index concatenates just the chunks' text in
source order with newlines. Use a separate in-memory SQLite FTS5 index for each of
passages and pages. Use unicode61 with remove_diacritics 2, the existing [quoted OR
compiler][compiler], ascending BM25 then rowid and all matching pages. Never look up
a page from a label.

Start with the following inexpensive arms. An absolute ceiling uses the fraction of
requests whose complete required set occurs in Morgan's lexical top 20 for C. Keep
every missed case. If even this group-mean ceiling is below the strongest available
control plus five percentage points, stop and report the bound before dense work.

| Method | Rule |
| --- | --- |
| empty, source | Nothing, or the first 20 passages in corpus order |
| lex, lex_h | Morgan lexical with C or H |
| sql, sql_h | SQLite passage BM25 with C or H |
| page | Candidate as specified above |
| sql_page | Reorder the SQLite C top 20 using the identical H page ranks and C identifier rule |
| chunk | Reorder Morgan C top 20 using Morgan H top 20 passage ranks instead of pages |
| page_c | As page but use C for both lists |
| page_h | As page but use H for both lists and identifier priority |

If the ceiling permits, add all six controls below. Do not stop early on a favorable
result. Share exactly the same vectors across corresponding methods.

| Method | Rule |
| --- | --- |
| hybrid, hybrid_h | Current Morgan hybrid, including the 0.2 cosine floor, with C or H |
| dense, dense_h | Full cosine rank without a floor, with C or H |
| rrf, rrf_h | Fuse all matching SQLite passage ranks with all cosine ranks, with C or H |

The conventional fusion control applies the same identifier priority for its query.
Use unit vectors and descending cosine, breaking ties by source order. No model for
the page index. For dense runs reuse the [verified local adapter][encoder] and
[model release][model]. Encode documents in order in batches of up to 16 and
individual queries separately. Use the quantized AVX2 ONNX encoder on CPU with
128 tokens including special tokens. Record truncation by input kind. Measure
delivered JSON with the same tokenizer without special tokens or truncation.

## Scoring and stop rule

Evaluation engineers should average binary completeness first over the eligible replies
in a page component, then equally over all represented components. Complete means the
delivered IDs cover every required chunk for **every** distinct cited span, so a wrong
page cannot earn credit. Report pooled complete counts, any hit from the correct page,
required chunk recall, reciprocal rank of the first required chunk and binary nDCG@3.
Report separate results after removing repeated current queries and after removing
repeated histories. Include the group counts and score multi-chunk requests separately.

Use the highest group mean among all controls, then lowest mean delivered token count,
then method name in ascending order. Repeat this selection in each of 10,000 paired
component draws with replacement using NumPy PCG64, seed 71322. Resample the entire
component and pair the same draw across methods. Use the 2.5th and 97.5th percentiles
of the candidate minus reselected rival, with linear interpolation.

Require at least **five percentage points** of primary gain on each panel and a
strictly positive lower interval endpoint. Require a positive gain against the
best control separately in both repeat-excluded populations. Mean delivered tokens
over all replies must stay within 110% of the primary rival. A new index and second
query need a material return. A tie with SQLite rules out a Morgan-specific advantage.
No promotion of a winning control, retuning or alternative split after evaluation.

## Resource budget and limits

For operators, use Python 3.12.10, SQLite 3.49.1, NumPy 1.26.4, ONNX Runtime 1.17.3
and tokenizers 0.22.2 on Windows. Set hash seed zero and all numerical thread counts
to one. Pin CPU 4, then repeat independently on CPU 9. Allow 15 minutes, 768 MiB RAM
and 30 MiB of new scratch data per operator and panel. Use the existing ZIP and
17.5 MB model only. Measure index construction, query encoding, retrieval and packing
separately. Report p50, p95 and p99 for per-request timings. Shared work and fixed
order preclude a speed claim.

Use no remote inference, generation or prompts. Direct in-process ranking excludes
service authorization, reader answers, live deployments and model pretraining overlap.
The fixed pools of single-page dialogues cannot establish multi-page reasoning.

[paper]: https://aclanthology.org/2020.emnlp-main.652/
[shared]: https://aclanthology.org/2022.dialdoc-1.12/
[prev]: https://github.com/lazarevtill/Morgan/pull/233
[base]: https://github.com/lazarevtill/Morgan/tree/d046439ec52519357627ae08ec51989b933b0056
[book]: ../../../morgan_brain/team_handbook.py
[compiler]: ../../../morgan_brain/memory/store/fts.py
[encoder]: https://github.com/lazarevtill/Morgan/blob/913e22a81ed122ace52a4cd8c4dcb185942f2458/docs/measurements/2027-01-01-paper-evidence/run.py.txt
[model]: https://huggingface.co/sentence-transformers/paraphrase-MiniLM-L3-v2/tree/4ca70771034acceecb2e72475f72050fcdde4ddc
