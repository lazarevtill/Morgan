# Hindsight-inspired retrieval: bounded offline comparison

**Research only.** Morgan source basis
`cf41106d0de759a4d1b5ca4f3e7f3b8dd0ebe640`; no serving, storage, authorization,
retention or ranking policy change. This benchmark compares Morgan's actual
handbook lexical scorer and two-arm fusion with deliberately simple offline
co-occurrence and publication-time retrieval proxies. It does **not** run
Hindsight, its entity/fact extraction, its graph, its cross-encoder, or any
answer generator. The result is evidence retrieval, not answer accuracy.

## What to learn from Hindsight

The [Hindsight README at f9651753][hindsight-source]
separates retain, recall and reflect; it describes parallel semantic, BM25,
entity/temporal-graph and temporal retrieval, rank fusion and cross-encoder
reranking. Its [technical report](https://arxiv.org/abs/2512.12818) reports
end-to-end answer accuracy with a model and extraction pipeline. Those scores
cannot be compared to our session labels or transferred to Morgan.

Concrete design ideas worth testing independently:

- Keep event evidence, extracted claims and inferred observations distinct.
  Incremental retain should preserve exact source IDs/revisions, attributed
  speakers, validity/observation times and supporting quotes; record extraction
  and consolidation costs and uncertain classifications, never silently replace
  the evidence. Treat a correction/fork/withdrawal as an eligibility decision,
  not a freshness boost. Do not make memory text an execution grant.
- Use controlled exact entity labels for stable person/project/product domains;
  optional free-form extraction belongs in a separately reviewed strategy.
  [Hindsight OSS 1.2 retain](https://hindsight.ai/oss/1.2/developer/retain)
  and [memory-bank settings](https://hindsight.ai/oss/1.2/developer/api/memory-banks)
  describe label groups, exact labels versus ordinary fuzzy name resolution,
  optional tags and consolidation scopes. A classification label or fuzzy
  identity must never imply Morgan authorization. Version the ontology, keep
  source links, detect merge/split errors and measure extraction accuracy and
  cost before comparing retrieval. Avoid automatic cross-space consolidation.
- Bound graph work *and* final context separately. Graph expansion may improve
  complete evidence, but never cross an unauthorized bridge or let foreign
  rows affect candidate selection, counts, entity resolution or lexical stats.
  Require a separate security gate, not a mean recall score.
- Temporal retrieval should use explicit event/validity intervals and known-at
  evidence when supported. Publication time is a different signal. Hindsight
  [OSS 1.1 recall](https://hindsight.ai/oss/1.1/developer/api/recall) documents
  `temporal_window` as a boost, not a filter, and `max_tokens` as fact-text
  accounting (a first oversized fact can exceed the requested cap; related
  chunks have another budget). Equal native knob values do not guarantee equal
  reader context. In a future actual side-by-side run, capture pre-cap native
  ranks, serialize the **same** evidence contract with IDs, provenance, metadata,
  delimiters and included chunks, and impose an independent strict common
  envelope using the actual shared answer tokenizer/template. Retain and query
  work/latency must be counted separately. These are versioned 1.1/1.2 docs,
  not a claim that that implementation was executed here.

Morgan already has owner/project and explicit revision/effective-time filters
inside eligible vector SQL, an entity index, scoped FTS/vector RRF, and a
keyword-only path when team embeddings are absent or unavailable. Its entity
index is not a third ranking arm in this source basis. Team handbook search
has its own per-space BM25/semantic fusion and optional reranker. See
[architecture](../ARCHITECTURE.md),
[vector-access boundaries](2026-12-29-vector-access-boundaries.md), and
[temporal candidate filtering](temporal-read-candidate-filter.md). The latter
checks exact interval eligibility, not heuristic graph recency. The vector
boundary audit establishes scope-filtered KNN, and demonstrates that global
FTS statistics in a shared personal DB can still change permitted ranks;
team spaces already have distinct DBs. Local owner/project filters are not
human authentication; team grant/agent identities are separate. The research
fixture below uses an explicit scope tuple only; it is not an ACL service or
withdrawal enforcement. Do not replace those real boundaries with graph tags.

## Frozen protocol

- Data: [official cleaned English LongMemEval-S release][lme-cleaned],
  MIT, `longmemeval_s_cleaned.json` (277,383,467 bytes), SHA-256
  `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442`.
  The 500 test questions comprise 470 answerable, 30 annotated abstention.
  These are constructed benchmark histories rather than real-user operational
  logs. No private data, answer text or transcripts are committed.
- Selection fixed before scoring: four answerable per each of the six question
  types and up to two annotated abstentions per type, sorted by SHA-256 of
  `morgan-hindsight-v1/` plus upstream question ID. The 32-case sample has
  24 answerable and 8 abstention. ID list digest recorded in the receipt.
  No hyperparameter search, no development/test adaptation, no claim of
  representative overall population accuracy. These are related benchmark
  questions (some abstention counterparts share a base ID), not independent
  random draws; paired descriptive counts, not statistical significance.
- Same raw retained material for all arms, one case's haystack per explicit
  fixture scope, one role-prefixed turn split at the existing handbook
  1,200-character boundary. Current status is true for LME rows (the release
  has no revision validity schema); publication date after question date is
  excluded before any index/model call. No extraction, compression, generated
  facts or gold-informed ranking. Retained-input budget 250,000 shared tokens
  (sum of independently serialized raw evidence envelopes, plus query; error
  on overflow rather than dropping scored rows). This is a full input for
  each selected case, not a claim of equal Hindsight retention behavior.
- Existing cached local CPU paraphrase-MiniLM-L3-v2 ONNX + vocabulary artifact,
  verified against the canonical
  [existing public model receipt](2026-12-team-handbook-full-corpora.json)
  `runs[0]` SHA-256 entries. The existing `examples/team-memory/handbook_full_corpus.py`
  helper uses 128-token truncation, masked mean pooling, L2 normalization,
  two ORT threads; dot-product semantic threshold 0.2 matches current handbook.
  The lexical scorer is the actual `_LexicalIndex`; ordinary lexical, semantic
  and two-arm hybrid use actual `HandbookIndex` inherited rank primitive through
  a research-only adapter (RRF k=10, exact identifier rule and deterministic ties).
  No cross-encoder, confidence-floor or MemoryGate
  note path in this offline panel. A prior
  [full 500-case keyword panel](2026-12-24-longmemeval-retrieval.md)
  and [actual core note embeddings panel](2026-12-22-team-notes-longmemeval.md)
  used different chunks/selection/models; do not pool those results.
- Fixed **allocated** 20 rank slots total per comparison arm: lexical 20,
  semantic 20, hybrid 10+10; graph-only addition 7+7+6, temporal addition
  7+7+6, both 5+5+5+5. A missing arm leaves its allocated slots empty (not
  redistributed); actual populated slots and fused chunks are separately
  recorded. This is not equal CPU work: corpus vectors/lexical seed computation
  shared across arms, graph work measured and separately bounded. Recency
  chooses the first representative chunk of each of the 20 most recent
  distinct sessions. It is a session-evidence control, not event correctness.
- Graph proxy: exact normalized token co-occurrence, not entities or relations
  extracted by a model. Top three permitted hybrid seeds, up to two hops,
  at most 16 rare terms per seed with eligible document frequency 2–8,
  at most three next frontier seeds, no same-session edge. Hard ceiling
  768 postings visits. No different-scope row enters the term postings.
  Temporal proxy parses a small fixed grammar (month+year, one explicit year,
  last month/week/year, yesterday); ranks those publication dates by relevance
  rather than arbitrary recency. It cannot resolve natural-language event time,
  narrative-relative dates or bitemporal uncertainty.
- Context meter: shared actual cached MiniLM WordPiece tokenizer without
  truncation, padding or special tokens, **not** an answer-model tokenizer.
  Fully serialize each evidence unit as a JSON line with source session ID,
  chunk ordinal, publication date and text; count the joined serialized context
  at every addition, hard cap 1,024 tokens even for first oversized unit.
  Keep at most five distinct sessions. If a chunk does not fit, try later
  ranked chunks without silently truncating text; measure no-match separately
  from budget-limited. This tests the explicit evidence envelope, not a whole
  answer chat-template prompt. Future actual-answer tests must meter that full
  template with the actual shared answer tokenizer.
- Score gold **session IDs** (not answer text/labelled exact turn). Mean Recall@5,
  MRR@5, all-labelled-session completeness, pre-context top-five and packed
  context; selecting one chunk of a labelled session may not contain the
  answer itself. Packing skips non-fitting chunks, so packed top-five can
  occasionally improve over precap top-five. Record candidate/no-match,
  empty context on annotated abstention and budget limiting, not answer
  abstention correctness. Metadata-only per-question receipt includes public
  IDs, ranks, counts and scores, no source text or personal data.

## Actual results and negative conclusions

| Arm | Pre-cap recall@5 | Packed recall@5 | Packed MRR@5 | All gold sessions | Budget-limited cases /32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Recency | 15.62% | 15.62% | 0.1333 | 4.17% | 1 |
| Lexical | 93.06% | 93.06% | 0.8854 | 91.67% | 9 |
| Semantic | 94.79% | 94.79% | 0.9375 | 91.67% | 4 |
| Hybrid | 97.92% | 97.92% | 0.9410 | 95.83% | 3 |
| Hybrid + graph | 93.75% | 94.79% | 0.9062 | 91.67% | 15 |
| Hybrid + time allocation | 100% | 100% | 0.9201 | 100% | 2 |
| Hybrid + graph + time allocation | 92.71% | 94.79% | 0.8889 | 91.67% | 15 |

The median populated candidate slots were 20 for recency, lexical, semantic,
hybrid and hybrid+graph; 14 for the time allocation and 15 for the four-arm
allocation. All packed contexts obeyed the measured cap (maximum exactly
1,024 tokens), and the largest retained evidence sum was 155,999 tokens.
The selected cases contained 23,776 eligible chunks and zero excluded future
chunks. Maximum graph visits 364 of 768. All recorded rankings, scores,
packed IDs, no-match flags and token counts were identical across five runs
after type/receipt instrumentation, maintainability refactoring, optional
dependency loading changes and the final research adapter; timings differ.
The committed receipt is from the final source. Its descriptive evidence meter
field is named `evidence_meter` (previously `token_meter`); the value and all
measurement semantics are unchanged.

**No temporal window parsed on any of the 32 cases.** The apparent
`hybrid_time` gain is therefore only a different lexical/dense allocation
(7+7 slots rather than 10+10); its temporal arm contributed nothing. The
four-arm allocation also had unused temporal slots. Do not call either a
temporal improvement or a same-populated-candidate comparison. No post-hoc
slot tuning on these test questions. Retain this negative result and set a
future preregistered parser/equal actual candidate-budget ablation on a
separate development fixture and frozen held-out data.

The graph variant had one better, two worse and 21 tied answerable cases
against the hybrid packed recall; the four-arm allocation had the same paired
counts. The simple rare-term graph does not justify replacing existing
retrieval. It consumed more evidence budget, and its candidate composition
also changed under the fixed allocated-slot split. A weaker proxy is not a
direct measurement of Hindsight's graph or entity ontology effectiveness.
The two-hop synthetic control verifies the proxy can reach allowed evidence
and forbidden high-degree terms/bridge records cannot alter its ranks
when prefiltered (including same-user other project and same-project other
reader). This is intentionally a hard fixture invariant, not a production
security guarantee. All eight abstention cases returned non-empty context in
all arms. No answer model or threshold tuning was done. Recommend keeping
current hybrid default. With only four answerable questions in each stratum,
the four-arm packed recall changes versus hybrid were knowledge update
0.875→1.000, preference 1.000→0.750, temporal reasoning 1.000→0.9375;
multi-session, single-session assistant and user all stayed 1.000. These are
small descriptive observations, not evidence of temporal/knowledge update
answer correctness. Detailed explicit entity-link retrieval is opt-in
research only until it demonstrates incremental complete-support gains.

## Reproduction and next gates

Run on a separate machine with the existing optional ONNX dependencies,
local pinned model files and the exact released JSON; no provider API is
needed. No model or corpus is checked into this repository.

```sh
python -m morgan_brain.eval.hindsight_style_retrieval \
  /path/to/longmemeval_s_cleaned.json /path/to/local-model /path/to/receipt.json
python -m pytest -q tests/unit/eval/test_hindsight_style_retrieval.py \
  tests/unit/test_longmemeval_retrieval.py
```

The [machine-readable score receipt](2026-12-29-hindsight-style-retrieval.json)
records exact test selection, tokenizer/model receipt reference, evaluator
source hash, environment versions, per-case stage timings, raw/pre-context
ranks and packed IDs. Final run Python 3.12.16, ONNX Runtime 1.23.2,
NumPy 2.5.5, tokenizers 0.22.1. No additional model downloads or provider
calls. Final run p50/p95 milliseconds (32 cases): preparation 160.07/198.94,
corpus embedding 1595.60/1945.90, query embedding and cosine scoring 1.62/2.16,
lexical index/rank and full hybrid seeds 45.30/59.57, graph index+rank
28.67/54.06, hybrid packing 1.70/4.32, four-arm packing 3.15/7.24. These share
work across arms, are offline on a shared CPU, and are not an SLA or concurrency
result; the temporal arm had no parsed dates. No model retention LLM calls, no generated
answer tokens, no cross-encoder. Compare actual retention/extraction tokens,
index size, maintenance, query processing/latency and output envelope at the
same input/retained budget in a separately qualified run. Verify the
independent controlled graph, scope, stale/current facts and whole two-hop
support under verbose metadata first. For historical answers distinguish
valid-at from known-at; the synthetic current/observed cutoff here only
checks explicit current flag and publication time, not bitemporal semantics.

For a genuine Hindsight baseline, pin actual source/image and local model
revisions, isolate identical public corpus per authorized space, run retain
with identical input budget and separately controlled retained fact/token
budget (raw and extracted arms distinguished). Record extraction LLM calls
and tokens, human/LLM label adjudication cost, graph index work, candidate
retrieval and cross-encoder work, native pre-context rankings and exact
serialized output under common answer-model cap. Evidence-only metrics first;
then shared fixed answer reader, answer accuracy and rejection/abstention
with source attribution separately. Freeze development and held-out selection
before tuning; do not silently pool prior scores. Include wrong-scope high
similarity and graph-bridge insertions, cross-user/project/space/agent grants,
correction/forks and independent revocation; fail the entire security gate
on a forbidden ID or rank/statistics change, not just average it away. Real
team and personal paths must use their actual authorization/eligibility
contracts. No migration to another DB, automatic consolidation or service
integration follows from this research result.

[hindsight-source]: https://github.com/hindsightai/hindsight/blob/f96517530ee95852d5a47dcee320c6f61d1c493a/README.md#recall
[lme-cleaned]: https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/tree/98d7416c24c778c2fee6e6f3006e7a073259d48f
