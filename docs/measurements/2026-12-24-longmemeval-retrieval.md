# LongMemEval-S: evidence retrieval and blind spots

Implementation basis: Morgan main `f80e96321026933ad29696d715edd7d97434b6fd`.
Data: [official cleaned English release](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/tree/98d7416c24c778c2fee6e6f3006e7a073259d48f)
(tagged MIT), SHA-256 `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442`.
All 500 released test questions; 470 answerable and 30 annotated abstention.
No development/test tuning, personal data, generation, model call or LLM judge.
These are constructed benchmark histories, not real-user operational logs.

## Protocol

- Rank complete sessions by publication timestamps (recent baseline) or rank
  each turn in 1,200-character chunks with Morgan's actual handbook lexical
  scorer, deduplicating by session before taking five. This is offline: it
  bypasses service admission limits and is not the notes retrieval path.
- On a fixed hash-ranked 60-case subset, also use actual MemoryGate store and
  keyword-only recall on a fresh in-memory SQLite database per question, one
  note per session. This probes real note behavior, but scope, segmentation and
  sample size differ from the full ranker result. Use the subset’s paired recency
  baseline for comparison. No fact consolidation or semantic retrieval.
- Mean recall is the fraction of labelled sessions retrieved. Completeness
  requires all labelled evidence; hit rate requires only one. No-candidate rate
  is a mechanical check on annotated abstention, not answer refusal precision.
  Record p50/p95; offline ranking includes index construction, gate recall timing
  excludes ingestion. No serving-SLA claim.

| Path | Answerable | Recall@5 | Any hit@5 | All evidence@5 | No candidates on abstention | p50 / p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All: recent | 470 | 15.18% | 26.17% | 6.60% | 0% of 30 | 0.05 / 0.08 |
| All: handbook lexical | 470 | 87.08% | 94.04% | 78.72% | 0% of 30 | 44.21 / 70.60 |
| Subset: recent | 59 | 10.03% | 20.34% | 1.69% | 0% of 1 | not timed |
| Subset: MemoryGate keywords | 59 | 90.08% | 100.00% | 77.97% | 0% of 1 | 4.14 / 5.51 |

Handbook completeness: multi-session **58.68%** (121 answerable), temporal
**73.23%** (127), updates **94.44%** (72), preferences **60.00%** (30).

## How to interpret this

- Knowing that an update's evidence was retrieved does not show the reader
  rejected the older value. Similarly, temporal questions require reading a
  time-qualified answer, not just finding a session. Measure current-vs-stale
  top-one, historical validity, abstention decision precision/recall, and
  complete multi-source support in a separate generated-answer/reader evaluation.
- Compare against Morgan's [bilingual note experiment](2026-12-23-team-notes-bilingual.md)
  (#133 lineage) only as complementary evidence. Its constructed small,
  cross-language corpus, semantic model and reranking do not match this
  English-only release or configuration; the scores cannot be pooled.
- #135 adds exact evidence and capture/handoff; #136 adds independently anchored
  audit observation; #137 changes embedding recall and consolidation; #138
  documents the component boundary; #139 exposes authorized source discovery.
  None of those branches was evaluated here, and retrieval evidence does not
  verify their access, erasure, audit, capture or consolidation properties.

## What to benchmark next

[LongMemEval (ICLR 2025)](https://github.com/xiaowu0162/LongMemEval) gives this
frozen source-label baseline. [LoCoMo (ACL 2024)](https://aclanthology.org/2024.acl-long.747/)
adds event/temporal graph QA over longer generated dialogues, with images and
evidence not present for every QA item. [MemoryAgentBench](https://arxiv.org/abs/2507.05257)
tests incremental acquisition, learning, long-range understanding and selective
forgetting; do not substitute it for a stale-state test with explicit old/new
ground truth. [LongMemEval-V2](https://arxiv.org/abs/2605.12493) and
[MemoryArena](https://proceedings.mlr.press/v306/he26am.html) shift to agent tasks
and behavior across sessions; plan separate sandboxed evaluation with success,
cost, memory-disabled controls and permission-denied cases. [AMA-Bench](https://proceedings.mlr.press/v306/zhao26bs.html)
has real agent trajectories and expert QA; a licensed offline subset would
address the gap between this constructed dataset and observed agent use. These
follow-ups were not run.

## Reproduce

Download `longmemeval_s_cleaned.json` from the pinned release above. From the
repository root with Morgan's dev environment installed:

```sh
python -m morgan_brain.eval.longmemeval_retrieval /path/to/longmemeval_s_cleaned.json
python -m morgan_brain.eval.longmemeval_gate /path/to/longmemeval_s_cleaned.json
python -m pytest -q tests/unit/test_longmemeval_retrieval.py
```

[Aggregate machine-readable receipt](2026-12-24-longmemeval-retrieval.json).
Only scores and upstream question IDs are published, never dialogue contents.
