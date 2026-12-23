# Morgan handbook retrieval on a public labelled corpus (22 December 2026)

**Revision:** [`0e6eb474bda445ad0721763a53d1d4cdec173666`](https://github.com/lazarevtill/Morgan/commit/0e6eb474bda445ad0721763a53d1d4cdec173666).
**Data:** [ArguAna](https://aclanthology.org/P18-1023/) via the
[BEIR release](https://huggingface.co/datasets/BeIR/arguana), its existing test
relevance judgments and a deterministic bounded candidate pool. This measures
retrieving a relevant counterargument for a real English debate passage, not
retrieving a policy, detecting an unanswerable query, or giving a correct answer.

## Protocol

- 96 test queries, selected by a fixed SHA-256 ordering before scoring. The shared
  496-chunk candidate pool includes the 96 labelled references and 400 candidates
  from the same original corpus. Selected query documents are excluded from the
  pool to prevent retrieving the query itself. Each admitted document contributes
  one chunk (normalized title and text, up to 1,200 characters); all runs use the
  same corpus, labels and chunks. No threshold or model weight was fitted here.
- This is **not** a BEIR leaderboard result: it replaces the full candidate
  set with a smaller, judgment-conditioned pool, shaped to stay within Morgan's
  512-chunk budget. Unjudged alternatives may be useful. Model training overlap
  cannot be ruled out. Do not use the numbers as a production quality or latency promise.
- AMD EPYC 9V45, Python 3.12.16, CPU int8 AVX2 ONNX. Same two pinned model
  revisions and reference server as the [synthetic measurement](2026-12-team-handbook-retrieval.md).
  Query times include loopback HTTP for hybrid, exclude index preparation, and
  come from one measured pass. An earlier pass at the same ranking settings
  returned identical ranks for every query. No company documents or Slack were used.

| Retrieval | Hit@1 (of 96) | Hit@3 (of 96) | Hit@10 (of 96) | MRR@10 | nDCG@10 | Median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 + exact matching | 64 | 81 | 91 | 0.761 | 0.807 | 7.27 ms |
| Hybrid: MiniLM-L3 | 65 | 84 | 94 | 0.788 | 0.835 | 16.94 ms |
| Hybrid: multilingual MiniLM-L12 | 72 | 89 | 95 | 0.844 | 0.880 | 24.08 ms |

The two model indexes took 1.41 s and 3.86 s to prepare. On this pool the
multilingual model improved top-one by eight queries, at about 17 ms extra
median query time. That does not make it a global default: BM25 needs no model,
and this corpus does not measure the false returns observed in the synthetic
near misses. An approved, separately labelled handbook holdout remains the
next check for deployment.

## End-to-end smoke

A separate loopback HTTP run put eight documents from the public sample into
a throwaway Git repository and used actual Morgan HTTP, SDK, SQLite, and the
multilingual ONNX backend. An unrelated agent was denied with 403; each of the
eight returned snippets matched its pinned Git lines; a note retained the same
ID after the provider process stopped. Recall returned lexical fallback in
411 ms in this run. The automated regressions separately exercise HTTP 503
retries, concurrent note writes, malformed vector numbers, cold-index retry,
and fenced headings. This does not use a live Slack workspace.

## Reproduce

Check out the revision above. Download the
[pinned BEIR archive](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/arguana.zip)
(`SHA-256 cfdf79adce27a401b3cd3ea267903134dbfab2c6afeb95d7fe5724a00bf7557b`).
Start the loopback model server as in the synthetic measurement, then run:

```sh
python -m morgan_brain.eval.handbook_arguana /path/to/arguana.zip \
  --endpoint "http://127.0.0.1:$PORT/v1" --model "$MODEL" > result.json
```

The [measured receipt](2026-12-team-handbook-public-arguana.json) records per-query
ranks in the fixed sample order without redistributing source passages.

### Replay the HTTP smoke

From the repository root, with the same public archive and pinned multilingual model
files and optional ONNX dependencies installed, run:

```sh
PYTHONPATH=. python examples/team-memory/handbook_arguana_http_smoke.py \
  /path/to/arguana.zip /path/to/multilingual-model
```

The driver reconstructs the original selection: take the first labelled query in
the deterministic sample, write its target and the first seven other candidates
in sample order to a disposable Git checkout (query `test-health-dhiacihwph-pro01a`,
expected path `0452.md`; others `0000.md` through `0006.md`), then run the SDK against Morgan
and a local ONNX subprocess. It does not persist texts, tokens, or private paths
in its receipt. The sanitized final output of the replay was:

```json
{"acl": 403, "cited_count": 8, "git_citations": "exact", "fallback": "lexical_only", "note_preserved": true, "fallback_ms": 411}
```

The 411 ms replay matched the historical timing in this run; timings are not an assertion.
