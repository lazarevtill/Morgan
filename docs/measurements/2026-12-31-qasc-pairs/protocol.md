# Can a shared term recover the second note?

Retrieval engineers can use this protocol to test a question-only heuristic against
simpler retrieval and packing. Both notes must be cited. A single hit can conceal a
missing link. This is an offline experiment based on Morgan at
`cc91292269b1dabc168dab2a748d94d210746565`. It makes no change to default recall.

## Dataset and scope

The [QASC authors][repo] supply pairs of annotated statements for multiple-choice science
questions. Use their [CC BY 4.0 data][card] under the attribution in the
[original paper][paper] by Tushar Khot, Peter Clark, Michal Guerquin, Peter Jansen and
Ashish Sabharwal. The original archive host did not resolve here. Pin the
[Allen Institute Parquet release][files] instead. The small, enriched note pools below
differ from the paper's 17-million-sentence corpus and choice-conditioned retrieval.
Do not use answer options, answers, composed facts or the unlabeled test split.
Publish only IDs, digests, metrics and labels indicating success or failure.

[repo]: https://github.com/allenai/qasc#downloading-data
[paper]: https://arxiv.org/abs/1910.11473
[card]: https://huggingface.co/datasets/allenai/qasc/blob/a34ba204eb9a33b919c10cc08f4f1c8dae5ec070/README.md
[files]: https://huggingface.co/datasets/allenai/qasc/tree/a34ba204eb9a33b919c10cc08f4f1c8dae5ec070/data

| Split | Rows | Bytes | SHA-256 |
| --- | ---: | ---: | --- |
| train | 8,134 | 1,967,904 | `b9a297b5ab55f1605c7682ffbb7042c26d7ecb9ff1e1aa5a820d4e791c8302d1` |
| validation | 926 | 223,553 | `d1ae34ae13c5fce2c55305372c203c6cdb789728d0d7e5ea2956d55bc33f40ae` |

Use PyArrow 24.0.0 offline to project only ID, question and the pair of statements
after checking the hashes. The measurement needs no provider, GPU or embeddings.
Use Python 3.12.3, SQLite 3.45.1, Ubuntu WSL2 and one Ryzen AI Max+ 395 CPU.
Allow five minutes of retrieval per split, 512 MiB RAM and 60 MiB of temporary disk.
Use CPU 4 then 9 separately for the independent run.

## Assemble separate pools

Benchmark authors must build both inventories before ranking. Normalize each field with
NFKC, case folding and collapsed whitespace. Group questions transitively across both splits
when they share a normalized question or either normalized gold statement. Count groups
before filtering. Exclude any row with empty inputs, identical normalized statements or
a match to the fixed [lexical screen][screen] on these three text fields. Keep an
accounting of every exclusion. Drop all training groups touching validation, including
their distractors. Use SHA-256 of a normalized statement as its opaque ID and the smallest
exact original string for duplicates within a pool. No pair links appear in the index.

[screen]: ../../../examples/scifact_recall.py

- Order remaining train components by the SHA-256 of `4421:` plus the smallest row ID.
  Give alternate components starting with the first to development. Reserve the rest
  for confirmation distractors. Select 512 development rows by the same hash on row ID
  within the development inventory. Confirmation uses all eligible validation questions.
- Start each pool with all gold sentences for its selected rows. Fill with distinct
  sentences from the assigned training inventory in citation ID order to 4,096 notes.
  Both pools must fit. Insert in SHA-256 order of `notes:` plus citation ID.
- Stop if normalized questions or notes cross pools, if fewer than 80% of validation
  questions survive, or if either split has fewer than 100 question components. Report
  retained questions, component sizes, unique sources and input digests. No alternate
  seed or replacement split. This screen cannot detect paraphrases or prior exposure.
- Freeze the runner and inputs first. Use only training outcomes to decide whether
  confirmation may run. Do not rank validation on a failed development result.

## Compare the same evidence budget

Implementers must keep the exact question and 4,096 notes fixed. Rank the first 64 results
from keyword-only `MemoryGate.recall` on a single project with 4,096 eligible events.
Use separate SQLite FTS5 indexes with the same insertion order, tokenizer and BM25.
Compare Morgan's unmodified query compiler and the distinct non-stopword query from
[query_words][screen]. Match Morgan's first 128 lexical hits before taking 64.
Resolve ties by each engine's native order. Report ordered agreement. An empty response
is the no-memory baseline.

Charge the entire compact JSON array of `[id,text]` pairs in UTF-8 with Unicode retained.
Allow eight distinct notes and 2,048 bytes including syntax and escaping. Skip items that
do not fit. Compare four rules over each ranking. Content words are sets from
`query_words`. No answer extraction, language model, or dense model runs.

1. Pack in rank order.
2. Greedily maximize newly covered question terms per added byte. Break ties by rank.
3. Form pairs where each item contributes a question term absent in the other. Sort by
   decreasing question coverage of the union, increasing sum of ranks, then individual
   ranks in ascending order.
4. Require the same complementary coverage plus a shared nonquestion term. After union
   coverage and before rank sum prefer the lowest document frequency of a shared term.
   Count distinct documents in the pool.

For both pair rules, add unused pairs that fit together, better-ranked member first.
Skip a pair if either member is already present. Fill remaining capacity in direct order.
Count all questions, including lexical misses and infeasible cases. Report the top-64
availability of both golds, applicability of the link rule to the gold pair, pair byte
feasibility and changes relative to the same eight slots with the byte cap removed.

## Decide whether to continue

Reviewers should credit the linked Morgan order only for paired, reproducible improvements.
The primary outcome is complete pair recall. Also report mean sentence recall, MRR,
binary nDCG and any-hit rate at the final budget, wins and losses, bytes, index build
and search times, p50/p95/p99 latency and process high-water memory. Separate engine
work from reranking on cached candidates. Replication on this host repeats computation
on the same questions. No result estimates answer quality or organizational utility.

Require a gain of at least five percentage points over the best of all nine unlinked
orders. Require positive lower 95% paired bootstrap bound, resampling question components
with replacement 10,000 times with seed 301. Sum counts across all rows of each sampled
component, reselect the best rival on every draw and use sorted indices 249 and 9749.
Mean sentence recall must be within two points of the strongest unlinked sentence recall.
An added pairing pass must recover at least one more full pair in twenty without trading
away too many single sources. Require exact integer comparisons on the two point gates.

Repeat the comparison with both linked raw controls before crediting any advantage to
Morgan. If a simpler engine ties, a successful rule could be useful outside Morgan.
Stop on a failed unlinked comparison, provenance error, exceeded budget or irreproducible
decision. Independent confirmation on the reserved split is mandatory for adoption.
