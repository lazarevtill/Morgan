# Team memory: component boundary and implementation audit

**Status:** proposed contract and implementation audit, not a release or deployment attestation.
**Baseline:** Morgan main at `f80e96321026933ad29696d715edd7d97434b6fd`, 2026-12-24 Europe/Belgrade.
See [team operation](../TEAM_MEMORY.md), [architecture](../ARCHITECTURE.md), and
[roadmap](../ROADMAP.md) for current contracts.

**Update, 2026-12-24:** #135, #136, #137 and #139 were merged after this audit. Where the text
below calls them proposed or unmerged, it describes the audited baseline.

## Decision

Morgan is the memory data plane. It stores authorized records, retrieves scoped evidence,
preserves corrections, and reports provenance and degradation. Recalled text, decisions and
handoff proposals are untrusted data: they cannot grant credentials, permissions, approval, or
proof that an external action happened. Caller identity and current policy decide access.

An external runtime owns execution, schedules, tool availability, provider credentials,
model and tool routing, deployment and rollback, evaluations, and receipt verification.
Team-memory operations do not launch agents, send messages, invoke arbitrary provider tools,
run workflows, or operate a control plane. Operator-configured loopback embedding and reranking
support retrieval only. The repository's [separate opt-in task SDK](explicit-task-execution.md)
does not change this boundary or wire remembered text to handlers.

## Implemented versus proposed

| Area | In audited main | Not provided by the baseline |
| --- | --- | --- |
| Scope and access | Per-agent bearer credentials; independent read/write grants, optional team membership, authenticated space discovery; one SQLite database per space. | External identity federation, process/host isolation, policy obtained from retrieved content, or delegation. |
| Notes and evidence | Idempotent writes, explicit corrections, conflicts, historical recall, and cited results via team HTTP, SDK, CLI and MCP; Slack has its own routed worker. | Semantic entailment, automatic fact validation, permission inferred from a note, or live-workspace acceptance. |
| Handbooks and models | Operator-listed local Markdown at exact Git commits, path/line citations, optional hybrid retrieval and reranking, and observable lexical fallback. | Git permissions imported automatically, arbitrary tool calls, or a model's ranking treated as authority. |
| Operations | Offline check and space create, backup, restore and retire; grant and handbook reload. Backups are full space copies and require operator retention controls. | Running-request cancellation on reload, encrypted off-site backup or its retention, multi-replica service, autonomous rollout or rollback. |
| Artifacts and audit | Notes and corrections have provenance, distinct from an execution receipt. | [#135] proposes exact evidence and scoped typed artifacts; [#136], stacked on it, proposes an operator-private observation journal against an independently retained anchor. Neither is merged. |
| Personal retrieval | The separate personal core has its own on-demand recall/consolidation and embedding fingerprint. | [#137] proposes Qwen3 query formatting, a default model change, and stricter consolidation provenance. It is not a team-service setting or a merged baseline. |

A pinned Git commit governs the handbook text, not which agent may read it. Reload
validates the replacement configuration atomically; requests already running finish
under their starting configuration. Subsequent requests must use the new grant state.
Rotating to a token absent from the process environment requires a restart. Review the
[reload and rotation contract](../TEAM_MEMORY.md#change-access-or-the-handbook-without-a-restart).
A locally retained catalog or profile revision would describe a snapshot, not preserve
revoked access, a reusable credential, or the right to keep invoking a connector.

The audit journal proposed in [#136] can detect divergence from a separately held exact
anchor. This is not immutability against someone controlling both stores or proof that an
action was authorized or executed. Keep its trust, storage and retention separate from
authoritative execution records.

## Design inputs and strength of evidence

- [Gen2 declarative profiles][gen2] motivates versioned, reviewable descriptions and tested
  access changes. The useful subset for Morgan is authenticated memory discovery and
  provenance; deployment, tool/persona management and evaluation invocation belong outside
  Morgan. A pinned run must not override current grants.
- [METR's independent assessment][metr] motivates separate authority and independent
  observations. It studied a different system in a time-bounded assessment, not Morgan.
  This decision does not claim monitoring coverage or a blanket security certification.
- The [sleep-mode note][sleep] motivates an externally invoked, auditable memory export.
  A heartbeat can acknowledge a durable receipt; it cannot certify the truth of a memory.
  Timers, delivery and rollback authority remain external.
- [Public retrieval comparisons](../measurements/2026-12-team-handbook-full-corpora.md)
  used ArguAna and FiQA offline. The result measures ranking, not answer correctness,
  production throughput, or today's handbook limit.
  [Scale runs](../measurements/2026-12-morgan-end-to-end-scale.md) at an earlier configured
  limit and loopback tests exercise behavior, not production isolation or recovery.
- [Bilingual team-note measurements](../measurements/2026-12-23-team-notes-bilingual.md)
  show trade-offs: longer context recovered late evidence in that suite, while all eight
  unanswerable queries still returned notes. The [reader contract](../READER_CAPABILITY.md)
  requires source-grounded answers and separate acceptance testing. Model-drafted
  consolidation is not reliably correct merely because its output conforms to a schema:
  [#137] reports unknown source IDs in two of four runs under its proposed schema.
  Its 0.6B comparison increased stale-first from 0.50 to 0.70 on ten probes (small sample);
  the offline public harness is not in the repository. CI does not establish model reliability
  or independent replication.

## Follow-ups and acceptance

1. **Memory source catalog:** [#139] proposes a read-only extension of authenticated
   space discovery. Its `morgan.team-catalog.v1` schema returns the caller's agent name,
   permitted spaces, read/write permissions, and available read-source classes: notes
   and, where configured, handbook. Write-only spaces have no readable sources.
   Use `GET /v1/spaces/catalog`, SDK `catalog()` or MCP `spaces(include_sources=True)`.
   The schema version describes response format, not configuration generation.
   Accept only if subsequent requests use current grants even with a cached catalog;
   in-flight requests still finish under their starting configuration (not cancelled).
   A catalog is neither a lease nor authorization for an operation. Add opaque config
   generation metadata only if an operator integration demonstrates the need; it is
   not required for the catalog and must not preserve revoked permissions.
2. **Typed artifacts and independent observations:** before adoption, require one
   scoped evidence lookup with missing/inactive/conflicted states and stable delivery
   under replay. Validate the observation against an anchor kept by an independent
   operator, with changed or stale observations detected. A handoff remains a
   proposal and cannot activate a tool or satisfy external approval by itself.
3. **Pilot in an approved workspace:** show two agents and one unrelated identity;
   confirm live delivery only in that workspace, revocation on the next new request,
   and restored evidence from an operator-verified backup. Record corpus, model,
   deadline and provider-unavailable behavior independently of ranking quality.
   A blocked or missing check remains unverified.

[#135]: https://github.com/lazarevtill/Morgan/pull/135
[#136]: https://github.com/lazarevtill/Morgan/pull/136
[#137]: https://github.com/lazarevtill/Morgan/pull/137
[#139]: https://github.com/lazarevtill/Morgan/pull/139
[gen2]: https://t.me/llm_under_hood/1027
[metr]: https://metr.org/blog/2026-12-22-anthropic-control-assessment/
[sleep]: https://t.me/llm_under_hood/1020
