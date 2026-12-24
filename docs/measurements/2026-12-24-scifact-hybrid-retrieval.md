# SciFact: real embedding hybrid evidence-document retrieval

**Question:** Does the actual Morgan hybrid recall path improve retrieval of
judged evidence documents over keyword-only retrieval, at what cost?
Implementation: Morgan main
[`f47bb73b2281cdc2e5527f89d4f9427a12d9c1fe`](https://github.com/lazarevtill/Morgan/tree/f47bb73b2281cdc2e5527f89d4f9427a12d9c1fe).
This extends the [keyword-only SciFact report](2026-12-scifact-keyword-retrieval.md),
using exactly its fixed selection, not new tuning. It exercises the real
MemoryGate, SQLite/FTS5/sqlite-vec and checked OpenAI-compatible embedding
provider. It is **core evidence-document retrieval**, not the separate team Git
handbook ranking implementation, an agent trajectory benchmark, claim entailment,
reader quality or an assertion of production readiness.

## Input and frozen design

The authors' [SciFact release](https://github.com/allenai/scifact) supplies real
published scientific claims with annotated evidence documents, not generated
questions or model-generated labels. The
[license](https://github.com/allenai/scifact/blob/master/LICENSE.md) covers
claims/annotations under CC BY 4.0 and the S2ORC corpus under ODC-By 1.0.
No raw corpus, claims, document texts, model files or user data are committed.
The receipt contains public claim IDs, gold counts and derived relevant ranks.

Use the same fixed conservative sensitive-topic token exclusion from the prior
report, applied to the corpus and claims, and retain only dev claims whose
nonempty gold evidence document set is fully present after filtering.
Corpus: 4,401 of 5,183 abstracts. Official dev: 300 total, 188 evidence-bearing;
158 retained (10 multi-document). This excludes unanswerable questions and
782 abstracts; therefore external validity is narrower than official SciFact.
The filter is not exhaustive screening. No training, tuning, selection of
queries by observed retrieval result, or model substitution.

Archive SHA-256:
`11c621288d41ac144d29b13b0f8503b3820b7d6e8b1f6ff24dff335c196d76be`.
Exact unpacked files:

| File | SHA-256 |
| --- | --- |
| corpus.jsonl | `b8d6c89624cb2ed74dee8938effc4f5d8bd2086887880af8110d64be4ceade62` |
| claims_dev.jsonl | `86f0435d08fdb65d1aa41d1472684f57e6e71930626497bdf4d7a9ec1a632217` |

Selection ID-list hash:
`9c8b461d4efe31a3c69471503b9a4e05437395cfd99617c79fd274c01adf1cde`.
All three lanes ingest the same title-plus-abstract text and use the same
fixed query order and top 20. Standalone FTS5 uses unicode61, OR of unique
query terms, the prior small explicit stoplist, BM25 and ID tie break.
Morgan keyword-only and hybrid run on the **same** fresh vector-bearing
in-memory database, with the fixed effective clock, same owner/project and
no fact/revision history or relevance floor. Keyword-only never calls the
embedder. Hybrid uses Morgan's native vector/keyword ranking fusion (not
a custom semantic-only ranker or a handbook RRF experiment). Build uses
4,401 actual sequential MemoryGate writes; no bypass of the indices. FTS
and keyword queries are interleaved, followed by hybrid queries, so there is
no randomized order or cold/warm isolation between the two DB retrieval modes.

The provider is the already cached Apache-2.0
[paraphrase-MiniLM-L3-v2](https://huggingface.co/sentence-transformers/paraphrase-MiniLM-L3-v2)
at revision `4ca70771034acceecb2e72475f72050fcdde4ddc`, AVX2 unsigned INT8
ONNX artifact `onnx/model_quint8_avx2.onnx` (as `model.onnx` in local folder),
384 dimensions, 128-token cap, attention-mask mean pooling, no prefixes,
two CPU threads. Artifact identity matches the [prior handbook benchmark](2026-12-22-handbook-retrieval-tuning.md):

```text
7b411e18f5974428b388be5667cf76d57c2a52968e1d6b0153a30a8ccfb34204  model.onnx
a9576e4dadfe7f78f071a1c00ba6902cc83ec6ed7e9b590ee974950bd4d54393  tokenizer.json
```

ONNX Runtime 1.23.2, tokenizers 0.22.1, NumPy 2.5.5, Python 3.12, Linux cloud CPU.
The checked native provider is configured with no proxies, no authentication,
and a loopback-only endpoint. No paid or external model call. Abstracts past
128 tokens are truncated by this model server, which may affect ranking; the
experiment does not isolate its contribution. Only this model and quantization
are evaluated.

## Results

All 4,401 stores completed and 158 queries per lane completed, zero provider
failures or silent fallback. Failed hybrid calls, if any, stay as empty
rankings in the planned denominator; unexpected errors abort the run.
Each score refers to annotated document IDs, not individual answer correctness.
All ranking scores reproduced exactly across three fresh independent runs.
The [final compact receipt](2026-12-24-scifact-hybrid-results.json) includes
per-query relevant ranks, and an independent recomputation matched all recall,
nDCG and MRR values and the ordered selection hash.

| Metric | FTS5 BM25 | Morgan keyword only | Morgan hybrid |
| --- | ---: | ---: | ---: |
| Mean recall@1 | .70833 | .70833 | .67162 |
| Mean recall@5 | .85812 | .85812 | .85359 |
| Mean recall@10 | .92880 | .92880 | .91498 |
| Mean recall@20 | .93797 | .93797 | .95665 |
| Hit@20 | .95570 | .95570 | .97468 |
| nDCG@10 | .82215 | .82349 | .80106 |
| MRR@20 | .79499 | .79651 | .77851 |
| All labeled documents in top 10 (multi, n=10) | 4/10 | 4/10 | 2/10 |
| All labeled documents in top 20 (multi, n=10) | 4/10 | 4/10 | 4/10 |

Paired query-level counts for hybrid versus Morgan keyword (more / same /
fewer relevant documents, n=158):

| k | Wins | Ties | Losses |
| --- | ---: | ---: | ---: |
| 1 | 12 | 129 | 17 |
| 5 | 11 | 135 | 12 |
| 10 | 4 | 148 | 6 |
| 20 | 5 | 152 | 1 |

Hybrid improves mean recall at 20 by 1.87 percentage points, but loses
at every smaller reported cut, with lower nDCG and MRR and worse all-document
coverage at 10. No general winner or significance claim. For this evidence
retrieval regime a keyword-first default remains a reasonable choice for
interactive top-5/10 work; trial hybrid when wider recall matters and evaluate
on your actual corpus. Do not automatically enable a model or change
production policy on this result.

### Observed cost (third, exact final run)

| Lane | Query p50 / p95 (ms) |
| --- | ---: |
| Standalone FTS5 | 3.31 / 5.63 |
| Morgan keyword | 18.72 / 27.71 |
| Morgan hybrid | 39.99 / 58.11 |

Nearest-rank p95 over 158 queries. First hybrid query 58.11 ms; maximum
64.74 ms. The server was already loaded before timing, and it was warmed
by the 4,401 index writes before queries. Standalone FTS build 0.114 s;
**one shared** Morgan DB build (real embeddings + writes) 50.01 s,
not one build per retrieval mode. The preceding two independent runs
built it in 49.05/50.55 s with identical ranking metrics; hybrid query
p50 varied from 39.57 to 44.81 ms and p95 from 51.33 to 67.32 ms.
No concurrent workload or production latency claim.

Allocated Morgan DB pages: 47,910,912 bytes. Benchmark process peak RSS
138,544 KiB, including the in-memory FTS baseline and source texts but
not the separate embedding process. This cannot establish a total memory
cost or compare independent per-lane RSS.

## Reproduce

Use a full Morgan checkout at the stated implementation plus this research
runner, Python 3.12 development dependencies, and the exact public files
as in the [prior report](2026-12-scifact-keyword-retrieval.md#reproduce).
The script verifies both input hashes and selection hash. The model weights
and tokenizer are operator-reviewed inputs, not dependencies installed by
the runner. Check the above artifact digests before running. Start the existing
benchmark model server in one terminal (requires optional ONNX dependencies):

```sh
python examples/team-memory/onnx_eval_server.py /path/to/reviewed-model-files \
  --model paraphrase-MiniLM-L3-v2 --max-length 128
```

Use its displayed loopback port in another terminal:

```sh
PYTHONPATH=. python -m examples.scifact_hybrid_recall /tmp/scifact-eval \
  --endpoint http://127.0.0.1:PORT/v1 > scifact-hybrid-result.json
```

Stop the reference server afterward. The output includes all rank metrics,
coverage, paired counts, build/query times and public claim IDs with derived
relevant-rank arrays; no content text. The script does not fetch data/weights,
and in-memory databases are discarded at exit. Do not commit downloaded raw
files or credentials. Model server startup time is not included; sequential
index timing includes checked provider request/fingerprint and storage work,
while query times include ranking and (hybrid only) actual provider request.
`ru_maxrss` is Linux benchmark process high-water, including both DBs and
corpus, excluding the separate server, not total system memory. DB bytes report
SQLite allocated pages rather than process memory.

Two focused unit smoke tests check the prior harness and the new payload-free
per-query report and paired counting. This does not establish deployment,
latency SLA, sustained concurrency, semantic answer quality, cross-project
permissions or longitudinal memory performance.
