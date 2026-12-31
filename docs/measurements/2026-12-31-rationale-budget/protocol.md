# Complete cited evidence under a fixed byte budget

Use this study to judge whether ranking by both sentence and parent document yields more
complete evidence in a small context package. A retrieved document can still omit the
sentences needed for a claim. We score those sentences directly. This is an offline
experiment at `f2d8857d41928d60f456461b61afdf7f076c91cc`, without a generated answer,
entailment label or new delivery API.

## Inputs and scope

Benchmark engineers should use the [SciFact release](https://github.com/allenai/scifact)
and [annotation schema](https://github.com/allenai/scifact/blob/master/doc/data.md)
from Wadden et al. ([paper](https://aclanthology.org/2020.emnlp-main.609/)).
The [terms](https://github.com/allenai/scifact/blob/master/LICENSE.md) specify
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) for claims and annotations,
[ODC-By 1.0](https://opendatacommons.org/licenses/by/1-0/) for the Semantic Scholar
S2ORC abstracts. Keep text outside Git. Publish measurements, IDs and digests only.

- Verify SHA-256 `11c621288d41ac144d29b13b0f8503b3820b7d6e8b1f6ff24dff335c196d76be`
  on [the archive](https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz).
  Reuse the [existing screen](../../../examples/scifact_recall.py). Keep all 4,401
  admitted documents and the 158 annotated dev queries in their original order.
  Verify selection SHA-256
  `9c8b461d4efe31a3c69471503b9a4e05437395cfd99617c79fd274c01adf1cde`.
  Report screened-in queries with no evidence separately. Those are not labelled
  corpus-wide negatives. Exclude claims with filtered gold documents explicitly.
- The dev cohort has been measured for document retrieval. Use training claims only
  for confirmation after a development pass. For development connect all dev claims
  before filtering by shared cited or annotated document IDs or equal claim text
  after NFKC, case folding and whitespace collapse. For confirmation apply the same
  rule to the union and exclude every training component touching dev, including
  excluded dev claims. Keep the same document corpus. Record all exclusions.
- Use a single owner and project, one original abstract per memory. Store through
  `MemoryGate` in release order with a fixed UTC clock, import attribution and no
  embeddings. Keep citations, evidence labels and component IDs out of ranking.
  Use the same parent text everywhere, title once followed by newline-separated
  body sentences. The global sentence index includes only original body text.

## Controls and candidate

Retrieval engineers can use the following arms to isolate the value of the packing
policy from the choice of retriever. Compute parent and sentence ranks once per query.

1. Compare empty retrieval and global sentence BM25 with no parent restriction.
2. Retrieve 20 parents using Morgan keyword-only recall on the original query. Use
   two standalone SQLite parent controls, one with the native `to_match_query`
   compiler and one with quoted distinct non-stopword terms from `query_words`.
   Use FTS5 unicode61 with diacritic removal 2. Break SQL ties by string document ID.
3. Rank all matching sentences from one global index with the distinct non-stopword
   compiler, ascending BM25 then string document ID and zero-based sentence index.
   Retain the original one-based global ordinal even when restricting to 20 parents.
4. Run four policies per parent arm. Pack complete abstracts atomically in parent order,
   lead sentences in parent then sentence order, matching sentences in global order,
   or those same matches by reciprocal-rank fusion. For parent rank d and sentence
   rank s use descending `1/(60+d) + 1/(60+s)`, breaking ties by s, d and citation.
   The constant and all policies are fixed before scoring.

Serialize an ordered array of `[string_doc_id, zero_based_sentence_id, original_text]`
items using UTF-8 JSON, `ensure_ascii=False` and compact separators. Count citations,
escaping, brackets and commas within 2,048 bytes. Skip items or whole groups that do
not fit and continue. No truncation or repeated identities. Limit sentence policies
to three items per document. The atomic whole-abstract arm includes every sentence
in the selected abstract. Verify each emitted citation against its source.

## Scoring and gates

Reviewers should require one full annotated rationale in **every** required document.
A rationale is a set of sentences. Alternatives in the same document are disjunctive.
Never combine partial alternatives. Retain contradictory and supporting annotations.
Report complete-claim coverage, per-document rationale coverage, source recall, reciprocal
rank, span counts, context bytes, skips, no-information output and paired transitions.
Separate multi-source and multi-sentence subsets. Preserve the per-claim scored outcomes.

- For each resample, compare Morgan fusion to the best nonfusion arm in that sample.
  Resample whole connected components with replacement, preserving all claims within
  each component. Use claim-weighted means, 10,000 draws and seed 301. Require a gain
  of at least five percentage points, a positive lower 95% percentile bound and at
  most two percentage points loss in mean document recall against the best control
  for that measure. Compare inclusive thresholds exactly before rounding.
- Apply the same gates against the stronger of the two raw fusion arms for a separate
  Morgan-specific advantage. Equal raw performance credits only the packing policy.
  A budget, provenance or isolation error rejects the experiment.
- Stop after a failed development gate. Require confirmation and separate reproduction
  from the same revisions before accepting any gain. Report timing as diagnostic only.
  No API or runtime promotion follows from this single corpus.
- Use one Ryzen AI Max+ 395 CPU, Ubuntu 24.04 under WSL2, Python 3.12.3, SQLite 3.45.1,
  sqlite-vec 0.1.9 and hash seed 0. Allow 45 minutes, 768 MiB of RAM and 250 MiB of
  temporary disk. No GPU, embeddings, model downloads or inference calls.
