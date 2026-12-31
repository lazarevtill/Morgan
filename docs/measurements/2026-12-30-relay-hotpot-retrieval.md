# ReLay-inspired HotpotQA retrieval: evidence, not a reader benchmark

**Question.** Does a token-level late-interaction rerank improve retrieval over
a fixed local mean-pooled cosine retriever, and does it compete with Morgan's
existing scoped keyword and hybrid retrieval? This is a research-only offline
experiment. It does not execute ReLay-LM, a generative reader or a judge, change
Morgan's core, or establish a deployment or authorization guarantee.

## Sources and reproduction boundary

[Agrawal et al., Retrieval Layers (v1)](https://arxiv.org/abs/2612.44477v1)
reports a trained sparse cross-attention reader with an encoder-produced token
KV bank and per-output-token selection. The paper's
[architecture and evaluation details](https://arxiv.org/html/2612.44477v1)
differ fundamentally from our fixed-query passage ranking. The authors'
[code revision](https://github.com/rohunagrawal/retrieval-layers/tree/181a03c016d8b70244b0e794ea556f37faa4b9cf)
and [model revision](https://huggingface.co/ragrawal36/relay-lm/tree/39607620e618402f0ff0e9a79bf2fa1fc29a680a)
were inspected only as documentation. Explicit code/weight reuse licenses
were not established; no upstream code or weights were downloaded or run.
The cloud host had no locally available NVIDIA GPU proof. The documented
9.3 GB model and custom CUDA/vLLM runtime are not provided by this experiment.

We use only the HotpotQA portion of the authors'
[pinned evaluation data](https://huggingface.co/datasets/ragrawal36/relay-lm-eval-multihop/tree/2138c3c77358cc03aba93fc70dca5024d2ba4f23).
The publisher directs users to the original terms; the
[original HotpotQA authors](https://hotpotqa.github.io/) distribute the data
under CC BY-SA 4.0. Credit both groups. The cohort contains 256 questions
and their supplied annotated supporting document IDs, paired with an ordered
12,715-passage augmented bank. This is their fixed held-out selection (seed
20261104), **not the entire official HotpotQA validation set**. The publisher
states that the augmented bank includes missing support and context passages.
It is not an unrestricted Wikipedia search benchmark.

Data files, downloaded once from the pinned release into a separate local
directory (no raw corpus/model bytes are committed):

| Local file | Source path | SHA-256 |
| --- | --- | --- |
| `cohort.json` | `cohorts/hotpotqa_heldout256.json` | `3a1fb6a277a808d8ccb8fd536e8d87f51a49e75588aefa0b7addd5ef93558b58` |
| `corpus.jsonl` | `corpora/hotpotqa_heldout256_docs.jsonl` | `eff88ea792fec473cdbbbb67157e31882eeaf0bd7869b2b3b36cf6bed12d281d` |

The two input files total 7,738,181 bytes. The corpus SHA also matches the
publisher's embedded bank metadata. Before any model encoding, reuse the
conservative sensitive-topic expression from
[the prior SciFact experiment](2026-12-scifact-keyword-retrieval.md)
(biological/pathogen, weapon/explosive, intrusion/exploitation, credential
and malicious-software terms) and Morgan's credential-shape refusal.
Apply the same screening to question text and exclude questions if any gold
document is absent after screening. These are conservative lexical filters,
not a proof of exhaustive safety screening. They remove 118 of 12,715
passages. One question matches the screen and three lack gold after screening
(one overlapping; zero empty-gold samples and four distinct removed gold IDs).
Exactly **253 questions, all multi-document**, remain. Preserve order and
freeze their ID-list SHA-256:
`2e98e216365760c692c3fec65461cf142a4c3da74ec5983a904fac479a2d24d0`.
No tuning or removal based on ranking results. All planned retained cases
remain in the denominator.

## Matched offline protocol

Core basis: Morgan main `7fba46a7cb65dfb284112edf94a7161494351449`.
Same eligible passage bank and questions for all four lanes; each passage is
one memory ID. Model:
[paraphrase-MiniLM-L3-v2](https://huggingface.co/sentence-transformers/paraphrase-MiniLM-L3-v2),
Apache-2.0, prior pinned release `4ca70771034acceecb2e72475f72050fcdde4ddc`,
existing `onnx/model_quint8_avx2.onnx` (local name `model.onnx`, checksum in
runner), same model and tokenizer hashes as the
[prior SciFact hybrid study](2026-12-24-scifact-hybrid-retrieval.md).
CPU-only ONNX Runtime uses two intra-op threads and an input limit of 128
WordPieces, counting special markers. Attention-mask mean pooling produces
384-dimensional unit-normalized vectors.
This is not the paper's Qwen encoder, training, 256-token chunking, generator
or retrieval baseline. Longer passages are truncated for the encoder, while
Morgan receives whole passage text for keyword ranking.

- **Morgan keyword/hybrid:** actual MemoryGate stores every admitted passage
  with an import origin in one new disposable SQLite database, then native
  keyword or vector/FTS RRF recall at top20, no fact generation, relevance
  floor or implicit personal scope. The local research embedder protocol
  supplies exactly the batched precomputed MiniLM vectors during actual
  stores and each independently computed query vector during recall.
  This exercises core storage and ranking, not the HTTP provider adapter.
- **Pooled cosine:** full dense dot-product ranking over the same normalized
  passage embeddings; deterministic ID tie-break. No external service.
- **Late proxy:** same cosine top50 eligible passage shortlist, then mean of
  each non-special query token's maximum normalized contextual-token cosine
  within each candidate (document token vectors stored FP16, compute FP32).
  Keep top20. This is a conditional, untrained late-interaction proxy,
  not ReLay-LM, not generative-token attention, not CAGRA or a general index.
  Its rank timing includes the dense shortlist plus rerank.

All lanes are evaluated by annotated document recall, all-support success and
MRR, not answers, claims, citation correctness or assistant task success.
To compare under a common evidence budget, retain only the contiguous
ranked prefix of whole sources that fits 1,024 **uncapped** model-tokenizer
WordPieces (tokenize full text without special tokens; no clipping or skipping
oversized sources; at most 20). No prompt or model-output budget is asserted.
The capped encoder WordPiece totals also identify the different input cap.
Candidate generation/ranking and query encoding costs are separated, with
semantic end-to-end measured as the sum; loopback HTTP is not involved.

The corpus is one isolated owner/project with no unauthorized candidate rows.
A separate tiny synthetic MemoryGate control checks current correction only,
no returned foreign owner/project, project forget and unrelated retention.
This is not proof of unchanged ranking under shared-corpus FTS statistics,
trusted restore/rollback resistance, authority validation or withdrawal
from external copies. Any future latent bank must be built from independently
eligible current source revisions before candidate selection, not a shared
foreign ANN followed by post-filtering; correction and forget must invalidate
that bank and every serving cache. A latent attention output cannot itself
authorize evidence delivery.

## Results

All five full author runs completed 253/253 questions in each lane, with identical
ordered per-question relevant-rank arrays and successful synthetic scope
controls. The initial exploratory run did not freeze its exact runner and
measured late-proxy rerank time separately; it is retained for the quality
comparison only. The second runner was measured at SHA-256
`297a1dba1b6e5b11ef33bef666d769b6e44eb90327fdb14f25838b6687edfa8b`
(Git blob `a087f9fd2a64a0acd8f519314ed1f7e4d9ea96b6`) on the exact core
basis above, before adding this report.

[Second raw numeric receipt](2026-12-30-relay-hotpot-retrieval.json)
(SHA-256 `00e1f9a37eb78cd5960a0741600ea1bb318e53984d486a5789b5f2c3033219f3`) and
[exploratory receipt](2026-12-30-relay-hotpot-exploratory.json)
(SHA-256 `79167491ef1e7b8dfe1dee0d5b8b650bf657c129e75314771d4ab2151c50000c`).

The third runner added explicit public artifact checksum metadata in
standard digest/filename order, with all pinned checksum values unchanged.
That run used SHA-256
`88ed2f82190f30954a821b617a1a6f780d7f790e63b662a6d956c58fba5b7afc`
(Git blob `5717e8542b3ab97b2715590510a622899cc56bf8`), same core basis.
[Third-run numeric receipt](2026-12-30-relay-hotpot-checksum-recheck.json),
SHA-256 `811f10180f7645af4019848f66265b0275c41d22523d2d77c5216ec3a7c3dc17`,
has exactly the same 253 ordered per-question records, non-timing retrieval
metrics, storage payload sizes, and scope controls as the second receipt.

The fourth runner separates corpus preparation, ingestion, ranking,
recording, and measurement into typed structures and bounded helpers. It
preserves artifact pins, scopes, algorithm and measurement boundaries. Its
actual run used SHA-256
`c27f4082b455cbe0bd1d679f6b775ff9c80220482afc9d89ac10dbb62f54fc38`
(Git blob `194902708416265d78456fa5ae8ce5e395efa800`), same core basis.
[Fourth-run numeric receipt](2026-12-30-relay-hotpot-refactor-recheck.json),
SHA-256 `c4313932e81185bc7526d7e2d97834f1ed791b418421dea76b6b7a022c937d21`,
has the same ordered per-query records, non-timing retrieval metrics,
storage payload sizes, and scope controls as the third receipt.

The fifth (current) runner moves quiet logging to executable entry points,
including both SciFact examples, so importing research helpers cannot change
other code's logging configuration. CLI benchmark logging and the safety
screen remain unchanged. Its actual run used SHA-256
`a4499c0035813ceb17bfde8a4b3205ecf49f6f07df9a03a5cf36852c561903f3`
(Git blob `6ed7f6161a7721c1dea920290f83fbedd847c989`), same core basis.
[Current-run numeric receipt](2026-12-30-relay-hotpot-import-recheck.json),
SHA-256 `a8ff71c65ace8966e95cf7925a6cee500f5a7ddd8e4a6e69f6272401a58d7c9f`,
has the same ordered per-query records, non-timing retrieval metrics,
storage payload sizes, and scope controls as the fourth receipt.

| Path | Recall@5 | All support@5 | Recall@20 | All support@20 | MRR@20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Morgan keyword | 70.36% | 45.45% | 91.50% | 83.00% | 0.8525 |
| Morgan hybrid | 74.70% | 52.17% | 90.12% | 80.24% | 0.8723 |
| Pooled cosine | 64.62% | 37.55% | 78.06% | 58.10% | 0.8367 |
| Conditional late proxy | 67.39% | 41.90% | 81.62% | 65.22% | 0.8173 |

| Path | Recall under 1,024 WordPieces | All support | Mean used | Mean retained |
| --- | ---: | ---: | ---: | ---: |
| Morgan keyword | 81.62% | 64.03% | 947.8 | 8.70 |
| Morgan hybrid | 80.43% | 62.06% | 946.6 | 8.60 |
| Pooled cosine | 71.74% | 48.22% | 947.3 | 8.56 |
| Conditional late proxy | 72.53% | 50.59% | 934.8 | 7.45 |

Second-run timing and resource observations (not the current runner):

| Path | Rank p50 / p95 (ms) | First rank (ms) | Encode + rank p50 / p95 (ms) |
| --- | ---: | ---: | ---: |
| Morgan keyword | 63.13 / 87.44 | 85.17 | No encode |
| Morgan hybrid | 117.30 / 151.81 | 137.16 | 119.27 / 153.55 |
| Pooled cosine | 7.49 / 10.28 | 21.07 | 9.29 / 12.42 |
| Conditional late proxy | 12.42 / 17.31 | 30.06 | 14.36 / 19.71 |

Local Linux CPU, Python 3.12.16, NumPy 2.5.5, ONNX Runtime 1.23.2,
tokenizers 0.22.1. Encoder startup 0.151 s; corpus encoding 39.762 s;
actual sequential Morgan stores with cached embeddings 31.982 s.
Query encoding p50/p95 1.75/2.70 ms. Measured in-memory SQLite allocated
91,078,656 bytes, pooled vector payload 19,348,992 bytes, token vector
payload alone 961,468,416 bytes (49.69x pooled; excludes Python overhead).
Whole experiment peak process RSS 1,447,280,640 bytes on Linux, not a
separate per-lane RSS measurement. Timings are single-process observations;
rank first-query timings are not fresh process/model cold starts.

Third-run rank p50/p95 ms: keyword 64.21/88.74, hybrid 115.38/149.39,
pooled cosine 7.15/9.91, late proxy 11.79/17.01. Semantic encode plus rank
p50/p95 ms: hybrid 117.13/151.13, cosine 8.76/12.22, late proxy 13.37/18.87.
Encoder startup 0.218 s, corpus encoding 40.461 s, actual stores 27.469 s;
query encoding p50/p95 1.69/2.43 ms; peak process RSS 1,447,141,376 bytes.
These are independent observations, not a performance change from checksum
metadata; the third-run receipt contains the first-rank timings as well.

Fourth-run rank p50/p95 ms: keyword 72.38/94.53, hybrid 128.64/165.85,
pooled cosine 8.13/12.18, late proxy 13.62/19.82. Semantic encode plus rank
p50/p95 ms: hybrid 130.54/167.90, cosine 10.05/14.24, late proxy 15.51/22.50.
Encoder startup 0.208 s, corpus encoding 44.135 s, actual stores 32.873 s;
query encoding p50/p95 1.84/3.01 ms; peak process RSS 1,441,034,240 bytes.
The measured storage sizes remain identical. These are separate observations,
not a causal estimate of refactoring overhead.

Current-run rank p50/p95 ms: keyword 69.97/92.90, hybrid 121.07/159.09,
pooled cosine 7.92/11.40, late proxy 12.92/19.09. Semantic encode plus rank
p50/p95 ms: hybrid 123.26/160.79, cosine 9.76/13.88, late proxy 14.75/22.36.
Encoder startup 0.183 s, corpus encoding 41.439 s, actual stores 30.718 s;
query encoding p50/p95 1.80/2.85 ms; peak process RSS 1,441,157,120 bytes.
Storage sizes remain identical; these are separate observations rather than
an estimate of the effect of moving logging configuration.

Paired changes in the number of gold documents retrieved:

| Candidate vs reference | @5 wins / ties / losses | @20 wins / ties / losses |
| --- | ---: | ---: |
| Hybrid vs keyword | 42 / 188 / 23 | 7 / 232 / 14 |
| Late proxy vs cosine | 48 / 169 / 36 | 28 / 215 / 10 |
| Late proxy vs hybrid | 16 / 188 / 49 | 7 / 197 / 49 |

The untrained late proxy improves its corresponding pooled baseline but
does not beat actual Morgan, and costs about 50x more vector payload.
Hybrid helps at early ranks; keyword retrieves more complete evidence
at 20 and under the fixed whole-source budget. Several per-query losses
remain; no universal quality winner. Keep the existing Morgan defaults
unchanged. If a licensed model/runtime and appropriately isolated hardware
become available, compare actual ReLay answer accuracy and evidence support
with a separately preregistered reader experiment, matched source permissions,
cold bank and index construction, warm generation, and explicit cache lifecycle.
No current evidence supports shipping this late proxy.

## Reproduce without external inference

Use a trusted local Python environment with Morgan dev dependencies and the
already approved optional ONNX Runtime, tokenizers and NumPy versions.
Place the two pinned input files and the two exact model artifacts in separate
local directories. The runner refuses any mismatched artifact hash.

```sh
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 \
  python -B -m examples.relay_hotpot_retrieval /path/to/data /path/to/encoder
python -m pytest -q tests/unit/test_relay_hotpot_retrieval.py
```

No raw question, answer, document text, embeddings or model artifact is in the
machine-readable receipt. Public question IDs, gold counts and derived relevant
ranks are retained for paired analysis. This report is not permission to send
a real project or private memories to any model.
