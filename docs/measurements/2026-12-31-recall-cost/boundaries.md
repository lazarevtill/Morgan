# Recall boundaries and prior evidence

Engineers evaluating recall cost can use this map of `7fba46a7cb65dfb284112edf94a7161494351449`
to identify which behavior must survive a speedup. Verification below refers only to the dated
fixtures linked here. This page records no new benchmark or acceptance run.

## Interfaces and capabilities

This diagram helps adapter authors locate the authorization and retrieval decisions that a new
index or reranker must preserve. Each gate instance uses the database selected for that request.

```mermaid
flowchart LR
    Local[Owner CLI or MCP] --> Scope[Owner and project selection]
    Team[Team HTTP via client or MCP] --> Grant[Authenticate and check space grant]
    Grant --> Space[Select space database]
    Grant --> Book[Optional pinned handbook index]
    Space --> Gate[MemoryGate]
    Scope --> Gate
    Gate --> Module[MemoryModule]
    Module --> Store[(SQLite)]
    Module --> Embed[Optional checked embedder]
    Module --> Rank[Eligible ranks and fact budget]
    Rank --> Result[Scoped results]
    Book --> Result
```

[Core adapters](../../ARCHITECTURE.md) use `MemoryGate` for capture and recall. Keep model
transport in `providers/`, storage queries in `memory/store/` and fusion in `memory/recall/`.
[Team clients](../../TEAM_MEMORY.md) select one space per request. A configured note reranker
may reorder eligible hits. It cannot grant access or introduce a foreign source.

| Capability | Status at this boundary | Evidence or limit |
| --- | --- | --- |
| Keyword, vector and fused recall | Implemented and verified on fixtures | [Access panel][scope]. Local FTS5 corpus statistics can change permitted ranks across projects. |
| Explicit correction and shared handoff | Implemented and verified on fixtures | [Restart panel][shared]. Implicit updates still ranked stale first in [7 of 10 probes](../../ROADMAP.md#retrieval-measurements). |
| Consolidation | Implemented, source validation verified on fixtures | [Two of four runs](../2026-12-retrieval-quality.md#with-a-live-chat-model) cited an unknown ID and failed. One accepted operation cited the wrong note. |
| Optional evidence bundles | Implemented, cross-organization use unverified | [Artifact contract][artifacts]. A namespace identifies the deployment and space. A digest alone cannot authenticate it. |
| Strict answers and entity expansion | Experimental | [Reader limits](../../ROADMAP.md#current-limitations). [Expansion](../2026-12-29-explicit-entity-expansion.md) cost more without an evidence gain. |
| Enforced withdrawal of derived evidence | Proposed | [Admission control](../../decisions/team-withdrawal-admission-negative-control.md) documents a gap. Corrections preserve history. |
| Execution, identity administration and automatic sharing | Out of scope for recall | Callers retain authority. Existing finite task journals are separate from memory. |

## Security and integrity gates

Reviewers should use these controlled checks to reject regressions even when latency improves.
A prior pass cannot establish authorization on an untested path.

| Fixture | Required observation | Prior evidence and exclusions |
| --- | --- | --- |
| Two owners, work, family and personal projects | Filter before limiting lexical and vector hits. Return only selected evidence, IDs and metadata in every ranking mode. | [Access panel][scope]. Family is a project name. The owner is caller supplied. Scope labels confer no read rights. |
| Overlapping agents and inherited grants | Reject forbidden reads and writes before model access. Keep handbook and note results in one space. | [Access panel][scope] and [scale checks][scale]. Separate spaces are required for separate audiences. No per-note access list. |
| Correction, conflict, replay and restart | Preserve authors and parents, expose concurrent leaves and refuse changed replay. | [Shared panel][shared] and [team contract](../../TEAM_MEMORY.md#data-and-access-contract). Historical evidence remains readable. |
| Grant removal and restart | With the [optional deny file](../../TEAM_MEMORY.md#independent-operator-revocations-opt-in) configured, deny new requests for a revoked agent after a valid deny reload even if the roster reload fails. | [Deny-file fixture][scope]. Ordinary roster reload lets in-flight calls finish. External copies persist. |
| Forget and restore | Remove target rows across indexes, preserve unrelated projects and recover the selected snapshot. | [Core scale][scale] verified logical removal and restore. Snapshots retain content. A reader can delay write-ahead log truncation. |
| Summaries, caches, graph traversal and exported context | Require authorized sources throughout derivation. Check lineage and reject incomplete bundles. | [Declared lineage][artifacts] covers referenced inputs. Universal cache invalidation, graph search and downstream revocation remain unverified. |

## Comparison controls

Benchmark authors can use these reference designs to choose matched controls. The release links
identify inspected versions only. No external system was run or scored against Morgan here.

| Reference | Control to keep fixed |
| --- | --- |
| [RAG](https://arxiv.org/abs/2005.11401v4) and [BEIR](https://arxiv.org/abs/2104.08663v4) | Rank the same raw history by BM25 and dense retrieval. Score generation separately. |
| [Hindsight 1.4.1](https://github.com/hindsightai/hindsight/releases/tag/v1.4.1) · MIT | [Multiple retrieval paths](https://aclanthology.org/2026.acl-demo.27/) require a shared candidate and reranking budget. |
| [Mem0 Python 2.2.1](https://github.com/mem0ai/mem0/releases/tag/v2.2.1) · Apache-2.0 | Charge [extraction and updates](https://arxiv.org/abs/2504.19413v1) at ingestion. Keep hosted results separate. |
| [Graphiti 1.0.1](https://github.com/getzep/graphiti/releases/tag/v1.0.1) · Apache-2.0 | Match effective dates and explicit edges before comparing [Zep temporal reasoning](https://arxiv.org/abs/2501.13956v1). |
| [Letta 0.16.8](https://github.com/letta-ai/letta/releases/tag/0.16.8) · Apache-2.0 | Compare [tiered context](https://arxiv.org/abs/2310.08560v2) at the same reader budget. Account for agent calls separately. |

A [controlled raw-history comparison](https://arxiv.org/abs/2610.24671v1) found inconsistent
gains from explicit memory. Keep raw retrieval as a baseline even for a richer representation.

[scope]: ../2026-12-29-vector-access-boundaries.md
[shared]: ../2026-12-team-shared-memory-acceptance.md
[scale]: ../2026-12-morgan-end-to-end-scale.md
[artifacts]: ../../TEAM_ARTIFACTS.md
