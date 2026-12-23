# Git handbook retrieval: lexical vs. local embeddings (22 December 2026)

Morgan's team scope is checked before ranking or querying a model. Each space
indexes pinned Git Markdown and returns exact commit/path/line citations. This
experiment tests handbook ranking only; agent-written notes are not reranked.

## Design and evidence

- Keep a strong lexical baseline: BM25 (`k1=1.2`, `b=0.75`) rather than raw
  term overlap. Preserve complete incident identifiers; a standalone incident
  key is an exact lookup, not an invitation to find similar incidents.
  [Robertson and Zaragoza](https://doi.org/10.1561/1500000019);
  [BEIR](https://arxiv.org/abs/2104.08663).
- Combine lexical and cosine rankings by position, not by adding incompatible
  raw scores (RRF, `k=60`). Exact identifiers take precedence; the existing
  cosine floor (strictly greater than 0.2) was not fitted on this corpus.
  [Cormack, Clarke and Buettcher](https://doi.org/10.1145/1571941.1572114).
- Evaluate answerable and unanswerable queries separately. A search result is a
  candidate citation, not an answer or execution authority. In particular,
  topic similarity does not establish that an out-of-scope policy exists.

The task-specific suite covers exact-key preference despite stronger model or
word matches, no partial/unknown key substitution, Git LF line numbering,
lexical fallback, startup outage and authorization before model calls.
The model benchmark is separate: 14 one-chunk invented pages, 18 predetermined
queries, no work data or Slack. Pinned models used int8 ONNX on AMD EPYC 9V45,
two ONNX CPU threads, a 128-token cap and attention-mask mean pooling.

| Retrieval | Hit@1 | Hit@3 | MRR@5 | Results for unanswerable | Median query |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 + exact-key handling | 6/14 | 6/14 | 0.446 | 1/4 | 0.014 ms |
| Hybrid: MiniLM-L3 | 9/14 | 10/14 | 0.679 | 2/4 | 5.44 ms |
| Hybrid: multilingual MiniLM-L12 | 8/14 | 12/14 | 0.720 | 2/4 | 6.23 ms |

Exact and literal queries were 3/3 top-one each in every configuration.
English paraphrases improved from 0/6 to 3/6 top-one with MiniLM-L3, and from
0/6 to 1/6 with multilingual MiniLM; both found 4/6 in the first three results.
RU↔EN queries were 0/2 in the top three with either lexical or MiniLM-L3, and
2/2 with multilingual MiniLM (1/2 at rank one). Each hybrid returned a plausible
but insufficient passage for two unanswerable queries. That trade-off and the
small, synthetic sample do not justify a universal model or confidence threshold.
Timings are single-pass local query times (including HTTP, no index build);
not production SLOs. [Per-query results](2026-12-team-handbook-retrieval.json).

Before enabling on a team's data, use a separately labelled holdout covering
near misses, bilingual queries, conflicting revisions, and distinct spaces.
Measure source-level relevance, false returns, and latency; have the owner
review the exact cited passage. Word limits, rank position and similarity are
not permissions. Use a separate deployment if spaces require separate runtime
administrators; no private repo or live Slack was used for this measurement.

## Reproduce

The recorded synthetic results use Morgan revision
[`abc9ea470f299e067f5f4c7da90bdb4dbd34c0b6`](https://github.com/lazarevtill/Morgan/commit/abc9ea470f299e067f5f4c7da90bdb4dbd34c0b6).
Check out that revision before running the commands below.

Install Morgan in a scratch virtual environment. The reference loopback backend
additionally needs `onnxruntime==1.23.2`, `tokenizers==0.22.1`, and `numpy==2.5.5`.
From each pinned model revision download `tokenizer.json` and
`onnx/model_quint8_avx2.onnx`; save the latter as `model.onnx` alongside the tokenizer.
The runner accepts no real repository path or corpus and uses no API key.

- [MiniLM-L3 revision](https://huggingface.co/sentence-transformers/paraphrase-MiniLM-L3-v2/tree/4ca70771034acceecb2e72475f72050fcdde4ddc);
  model SHA-256: `7b411e18f5974428b388be5667cf76d57c2a52968e1d6b0153a30a8ccfb34204`
- [Multilingual MiniLM-L12 revision](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/tree/e8f8c211226b894fcb81acc59f3b34ba3efd5f42);
  model SHA-256: `98a01d88b7de996cdea58c32ca71208c09968d143798814b2ea09d3439dc334f`

Set `MODEL` to `paraphrase-MiniLM-L3-v2` or `paraphrase-multilingual-MiniLM-L12-v2`.
Run these commands in separate terminals, replacing `PORT` with the printed port:

```sh
python examples/team-memory/onnx_eval_server.py /path/to/pinned/files --model "$MODEL"
python -m morgan_brain.eval.team_handbook \
  --endpoint "http://127.0.0.1:$PORT/v1" --model "$MODEL" > result.json
```

The runner aborts rather than counting an embedding outage as a hybrid run.

For a separate bounded benchmark using true public passages and existing labels,
see [ArguAna handbook ranking](2026-12-team-handbook-public-arguana.md).
