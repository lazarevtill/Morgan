# Explicit entity expansion: a negative retrieval result

**Decision: keep the ordinary recall ranking and do not add the experimental API to the
shipping memory core.** This research archive preserves the negative result and a
fixture-only reproducer. Explicit one-hop co-occurrence can find related current events
from selected source IDs, but did not improve labelled evidence retrieval on this fixed
public comparison. It is not a semantic graph, general multi-hop reasoning, or an
authorization feature.

## Historical experiment and archived reproducer

[Hindsight's pinned architecture](https://github.com/hindsightai/hindsight/blob/f96517530ee95852d5a47dcee320c6f61d1c493a/README.md#recall)
combines semantic, keyword, graph and temporal retrieval, fusion and reranking. Its
[OSS 1.1 recall API](https://hindsight.ai/oss/1.1/developer/api/recall) has its own time and
budget semantics. This experiment tests only a much smaller idea on Morgan's existing
entity index: explicit one-hop co-occurrence.

- Original experiment `809f4654ced67087799137ec8145cb79671d0c4c` added an explicitly
  experimental gate method accepting 1–8 distinct source IDs, one user and one named
  project, an optional aware effective time, and a result limit of 1–8 (default two).
  This archive does **not** include that method or any shipping `morgan_brain/` changes.
  `examples/benchmarks/entity_expansion_fixture.py` owns a fresh in-memory SQLite
  database with embeddings disabled; it refuses external or attached databases. Its
  test-only method accepts the same bounded inputs. No runtime entry point, CLI, MCP,
  HTTP, provider, background task or normal recall path uses the helper.
- The existing effective-time/current-leaf candidate resolver applies to both seed and
  neighbor IDs, before the edge selection and ranking limit. Invalid, foreign, missing or
  inactive seeds fail with the same unavailable outcome; an eligible seed with no shared
  names yields no neighbors. The resulting records retain existing revision/conflict
  annotations. This is an event-time view, not an as-known-at knowledge-time guarantee.
- Use up to 16 distinct indexed names of at most 128 UTF-8 bytes, ordered by name. Rank
  neighbors by distinct shared names descending, then stable event ID ascending; each
  result includes the supporting seed IDs and count. No recursive expansion, inferred
  relation/causality, global frequency, vector, FTS or recency score is used in this path.
  The SQL query may still scan eligible metadata before limiting results.
- Source eligibility, scoped index rows and final scoped event hydration share one read
  transaction. The archived fixture runs the metadata-only frontier query with the
  existing candidate resolver, then hydrates selected bodies using the existing
  `MemoryGate.evidence` API on the same fixture. No direct payload query was added to
  shipping code. Foreign-source index rows and foreign scopes cannot enter the frontier
  or consume its result limit. The test induces both valid foreign records and a mismatched
  index row. The actual entity index is derived from deterministic cased-script
  extraction or caller-supplied labels. Neither an index label nor overlapping names
  is proof of a fact relationship, authority, provenance authenticity, or identity.
- The method gives no additional authentication or grants: the embedding/FTS baseline
  already relies on the owner/project boundary. In particular, shared physical FTS
  statistics [can change a permitted ranking when foreign rows are inserted](2026-12-29-vector-access-boundaries.md).
  We do not claim noninterference for automatic seeds selected by that baseline.
  This experiment tests fixed seed IDs and exact scope, not an untrusted multi-tenant
  process or arbitrary database corruption. It does not implement withdrawal admission,
  transfer, or serving enforcement.

## Fixed public test

Data: [LongMemEval-S cleaned English release](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/tree/98d7416c24c778c2fee6e6f3006e7a073259d48f)
(MIT), file SHA-256 `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442`.
Same hash-ranked 60-question selection used by the
[earlier keyword evidence experiment](2026-12-24-longmemeval-retrieval.md); 59 answerable,
one annotated abstention, including 15 multi-session questions. These are public benchmark
conversations, not a sample of a user's real logs. No tuning on these scores.

One actual in-memory SQLite database per question, one memory per session; stable event IDs
by session order and frozen fixture clock 2026-01-01 UTC. Store through the real MemoryGate
with embedding disabled, and run keyword recall at five. Keep the first three baseline
records as explicit seeds; insert up to two returned entity neighbors before baseline
positions four and five; deduplicate records, then pack each lane with the same rules.
No consolidation, semantic model, reader model, or network request. All 60 cases completed.

Both lanes admit at most five nonduplicated records, greedily skipping whole records that
would exceed 8,192 tokens. Count tokens over the **whole JSON array of selected memory
records**, canonical separators and sorted keys, excluding only the embedding field.
Do not truncate records. The tokenizer is the exact cached WordPiece tokenizer from the
[MiniLM comparison](2026-12-24-scifact-hybrid-retrieval.md), SHA-256
`a9576e4dadfe7f78f071a1c00ba6902cc83ec6ed7e9b590ee974950bd4d54393`, tokenizers 0.22.1;
no truncation/padding or special tokens. This is a fixed comparison proxy, not a production
LLM context guarantee: question, system prompt, chat-template overhead and other messages
are outside the experimental evidence envelope. The maximum budget is equal; actual
tokens used can differ. Semantics differ from the earlier unbudgeted gate result.

## Result

| Metric (same 60 questions) | Keyword | Keyword + experimental hop |
| --- | ---: | ---: |
| Recall@5, mean fraction of labelled sessions (59) | 60.37% | 60.37% |
| Any labelled session@5 (59) | 93.22% | 93.22% |
| All labelled sessions@5 (59) | 33.90% | 33.90% |
| MRR@5 (59) | 93.22% | 93.22% |
| Multi-session recall@5 (15) | 38.00% | 38.00% |
| Multi-session all evidence@5 (15) | 0/15 | 0/15 |
| Empty evidence for annotated abstention (1) | 0/1 | 0/1 |
| Total selected records | 106 | 112 |
| Total evidence tokens | 414,931 | 421,422 |
| Largest individual evidence envelope | 8,168 | 8,168 |
| Rank median / p95 ms | 4.07 / 5.78 | 7.89 / 12.99 |
| Pack median / p95 ms | 93.73 / 212.68 | 141.90 / 279.87 |

Paired recall: **0 improved, 59 unchanged, 0 worsened**. Expansion found at least one
neighbor in 58/60 cases, yet retrieved no additional labelled evidence under this budget.
The fixed full-session packing admits far fewer than five records on average. Even the
baseline retrieves all required source sessions in zero of 15 multi-session cases.
The graph therefore provides no demonstrated ranking gain and costs time and extra tokens.
Do not infer model answer quality or claim that Hindsight would have the same results.
A reasonable next experiment is labelled source segmentation and reviewed relation quality
on a different held-out cohort, under an identical full context budget.

Environment: cloud Linux CPU, Python 3.12.16, SQLite 3.55.0, tokenizers 0.22.1.
Timing is local wall clock, not production SLA. Ingestion was 9,520 ms total; rank timings
exclude ingestion/packing, and expanded rank includes the baseline read. Pack timings
include complete serializing/tokenizing of candidates on each admission check. Two fixed
clock runs of the original experiment produced identical selected IDs and token counts
across every question. All timings in the table and raw receipt are historical: the final
named-entry-point run of the original experiment, not performance measurements of the
archived fixture. The archived helper deliberately changes the hydration call path.

## Reproduce

Historical measurement commit `809f4654ced67087799137ec8145cb79671d0c4c`, based on
`cf41106d0de759a4d1b5ca4f3e7f3b8dd0ebe640`. These are **original measured** Git blob IDs,
not the archived fixture's blobs; the original 3 shipping module changes were not adopted:

| Path | Blob ID |
| --- | --- |
| `morgan_brain/memory/gate.py` | `c2ce06b57ca72d398f218987599098c77fcd4df4` |
| `morgan_brain/memory/module.py` | `f5491903c6dbdb8697d294732213b2a0ae7ce45c` |
| `morgan_brain/memory/store/entities.py` | `c7fdecf3f38af9926c5c5f87dec7845271ae68c9` |
| `examples/benchmarks/longmemeval_entity_expansion.py` | `0f06c6b7ef9e627c808e675ef1d9c76ee3843752` |

The archived research entry point below uses the unchanged base gate/store plus the
fixture-only helper. It is an evaluation-only reproducer; it should not be used with a
real memory database. Install the repo's dev environment and optional benchmark tokenizer dependency
(`tokenizers==0.22.1`); no model weights required. Use the verified public dataset
and tokenizer files from the linked reports, both hashes checked by the runner.

```sh
PYTHONPATH=. python examples/benchmarks/longmemeval_entity_expansion.py \
  /path/to/longmemeval_s_cleaned.json /path/to/tokenizer.json > receipt.json
pytest -q tests/unit/test_entity_expansion_fixture.py
```

An independent offline rerun of the original measured code reproduced all 120 lane
selected-ID arrays and token counts, 60 neighbor counts and labels. A separate full
60-case rerun of the archived fixture also matched every one of these fields exactly
using the same pinned inputs: 414,931 baseline and 421,422 expanded tokens in total,
paired recall 0 better / 59 same / 0 worse. A further 60-case rerun after the
canonical tokenizer-reference update matched all selected IDs, token counts,
neighbor counts and labels. No rerun replaced the historical timings.
Six focused synthetic fixture tests include a check
that the shipping gate has no experimental method and that an attached database is
refused. Archived helper and runner Git blobs: `b625222302b952f7274c8f64e766bf7954540681`
and `45418666dbdd1fe8d5a952f5c4e27f22e54c8a84` (current archival runner).

[Machine-readable measurement receipt](2026-12-29-explicit-entity-expansion.json), SHA-256
`f82643d74ab40c56f6ddb3fd35603ab155e36631bb9f0a9448a0a373fc1260ec`.
This is a metadata-normalized copy of the historical raw output: the repeated tokenizer
checksum field is replaced by a reference to the exact same checksum at the existing
[canonical model receipt](2026-12-team-handbook-full-corpora.json),
`runs[0].vocabulary_file_sha256`. The runner still verifies that digest against the local
bytes. All original counts, timings, metrics and case IDs are unchanged. The
[original raw bytes][original-receipt] remain on the retained first review branch,
SHA-256 `fe4b6b95f3c794dd44ba026f52d2235e2694b5c66c8f51ddc759523f1f49c875`.
Neither copy contains conversation text, questions or model files.

[original-receipt]: https://github.com/lazarevtill/Morgan/blob/f637fea596492dabdbde002544b04fe3a15e7c0e/docs/measurements/2026-12-29-explicit-entity-expansion.json
