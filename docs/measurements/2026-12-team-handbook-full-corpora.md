# Full-corpus Team Handbook ranking on public data

**Implementation basis:** Morgan `6e8ef795224e9e66034df73e42c1873989a9df46`.
This offline run evaluates ranking over full public archives. It does **not**
raise or test past the 512-chunk Team Handbook service limit, establish answer
correctness, or use a company workspace.

| BEIR test split | Candidate documents | Judged queries |
| --- | ---: | ---: |
| ArguAna | 8,674 | 1,406 |
| FiQA | 57,638 | 648 |

ArguAna is a counterargument retrieval corpus from
[Wachsmuth, Syed and Stein](https://aclanthology.org/P18-1023/).
FiQA is financial QA from [Maia et al.](https://doi.org/10.1145/3184558.3192301).
The [ArguAna](https://huggingface.co/datasets/BeIR/arguana) and
[FiQA](https://huggingface.co/datasets/BeIR/fiqa) packaging pages for BEIR document
CC BY-SA 4.0. Only aggregate scores and checksums are stored here. Authors'
candidate texts and judgements are downloaded from the original BEIR archives.

## Method

- All corpus documents and all queries with positive released **test** labels;
  no relevance-conditioned candidate pools or test-set parameter fitting.
  Normalize whitespace and truncate the title plus body to 1,200 characters,
  one offline candidate per source document, matching the per-chunk text cap.
  Queries are also whitespace-normalized and capped at 1,200 characters.
  This affected 2,460 documents and 552 queries on ArguAna, and 9,661
  documents and no test queries on FiQA. Empty path and heading remove
  metadata boosts from both comparisons.
- Query/document identifiers are sorted for stable ties. A document with the
  query's ID is masked from both rankings, as in the [default BEIR evaluator](https://github.com/beir-cellar/beir/blob/main/beir/retrieval/evaluation.py).
  The ArguAna qrels reference five IDs absent from the pinned corpus (an example
  is documented in [BEIR #172](https://github.com/beir-cellar/beir/issues/172));
  the affected queries remain in denominators as unavoidable misses. No
  FiQA positive is outside the corpus.
- Compare Morgan BM25 and exact-ID rules alone versus the same lexical ranking,
  dense cosine greater than 0.2, and reciprocal rank fusion (`k=60`). This
  vectorized offline runner agrees with the service on a separate bounded,
  deterministic ranking fixture. It does not exercise HTTP failure recovery.
- AMD EPYC 9V45, Python 3.12, AVX2 quantized ONNX, 128 model tokens, attention-mask
  mean pooling, float64 cosine, 48 texts per embedding batch. Model versions and
  package pins are documented in the [synthetic measurement](2026-12-team-handbook-retrieval.md).
  Timing excludes query embedding from per-query ranking and is sampled while
  other experiments share the CPU. Treat it as diagnostic, not serving latency.

## Results

| Dataset | Ranking | Hit@1 | Hit@10 | nDCG@10 | Recall@10 |
| --- | --- | ---: | ---: | ---: | ---: |
| ArguAna | BM25 + exact ID | 22.33% | 71.05% | 0.4474 | 71.05% |
| ArguAna | Hybrid: MiniLM-L3 | 23.97% | 77.45% | 0.4851 | 77.45% |
| ArguAna | Hybrid: multilingual MiniLM-L12 | 27.03% | 80.80% | 0.5193 | 80.80% |
| FiQA | BM25 + exact ID | 20.52% | 46.14% | 0.2206 | 27.80% |
| FiQA | Hybrid: MiniLM-L3 | 20.99% | 50.77% | 0.2406 | 31.05% |
| FiQA | Hybrid: multilingual MiniLM-L12 | 24.69% | 52.47% | 0.2611 | 32.61% |

[Machine-readable run metrics and checksums](2026-12-team-handbook-full-corpora.json).

These are ranking results on English public corpora, not handbook validation.
Title/body truncation, question length, corpus, and checkpoint all matter.
Unjudged documents can be relevant, training overlap was not assessed, and
the tests do not estimate false returns on unanswerable requests.

## Reproduce

Install Morgan, then install the optional benchmark packages from the
[synthetic measurement](2026-12-team-handbook-retrieval.md).
Obtain [arguana.zip](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/arguana.zip)
or [fiqa.zip](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/fiqa.zip),
and the pinned model/tokenizer pair described there. The evaluator checks the
archive SHA-256 and records both model file digests in its JSON output.

```sh
OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
  python examples/team-memory/handbook_full_corpus.py \
    arguana /path/to/arguana.zip /path/to/model \
    --model paraphrase-MiniLM-L3-v2 --threads 2 --batch 48
```

For FiQA use `fiqa` and the corresponding archive. The optional parity test
is `pytest -q tests/unit/test_handbook_full_corpus.py`.
