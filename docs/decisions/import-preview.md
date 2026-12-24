# Decision: inspect import candidates before memory mutation

**Status:** proposed CLI preview and audited lifecycle limits, not deployment acceptance.
**Baseline:** main `f80e96321026933ad29696d715edd7d97434b6fd`.
**Update, 2026-12-24:** #135, #136 and #139 were merged after this audit; the table below
calls them proposals because they were at that baseline.

The [official export documentation][export] describes downloading sensitive account data
and JSON conversations. An export is not verified human authorship or authority to store
everything in it. Morgan accepts an explicitly selected local conversations file; it does not
collect accounts, use browser credentials, or import data from messaging systems.

The import command previously opened its configured memory database before reading the export.
It provided no explicit, DB-independent way to count eligible input and the deterministic
archive/holdout split before deciding whether to write.

## Decision and acceptance

`morgan import FILE --preview --json` reads the specified UTF-8 file, capped at 256 MiB of
source bytes, and returns one versioned count-only report. Parsing still holds the document
in memory; the file cap is not a total memory limit. It needs neither memory settings nor a
data directory. No database is opened, created, migrated or amended; no model call is made.
It neither authorizes nor follows instructions in the file. The original import remains the
explicit mutating operation.

- `conversations` counts supplied conversations even if all their turns are filtered.
- `filtered_turns` counts messages excluded by the importer's existing visibility and content
  rules; `credential_refused_turns` counts otherwise visible turns matching a supported
  credential shape.
- `eligible_turns` and `candidate_chunks` count the remaining fresh source candidates using the
  same whole-turn screen, turn-eligibility helper and text chunking as the normal import.
  This is not a guarantee that a later write, replay, credential policy or model will accept
  all candidates. The normal import can stop on a refused source; it does not skip such a
  failure merely because preview has summarized it.
- `unresolved_user_turns` counts eligible user-role turns. It never authenticates the author.
- Errors are fixed messages without excerpts or archive identifiers. The preview emits neither
  per-source IDs nor text and does not record an import receipt.
- The deterministic destination rule is the existing stable conversation ID hash, not a new
  holdout or a user-selectable project. Historical data, duplicate IDs, vector fingerprints,
  replay conflicts and provider availability cannot be verified without a database.

## Client-facing lifecycle audit and next gates

| Priority | Current evidence / blind spot | Acceptance for further work |
| --- | --- | --- |
| P0: intake safety | This preview lets a person inspect candidate volume and scope without mutation. Known credential shapes are screened, not all secrets or personal data. | Add a user-reviewed source manifest for any new importer; synthetic contract tests must verify destination and provenance, refusals and idempotent retries before real authorized intake. |
| P0: erasure | Personal `forget --project` atomically clears the registered live project stores and keeps undo snapshots. Team space retirement is operator-run and external copies persist. See [erasure guarantees](../MEMORY_GUARANTEES.md) and [team lifecycle](../TEAM_MEMORY.md). | Prove approved retention/deletion against restored scratch copies, including explicit policy for backups and exported data. Do not imply deletion of source accounts or external copies. |
| P1: incremental intake | Same-source replay is idempotent; changed assertions under an ID refuse. Import canary limitations remain. See [conversation export](explicit-conversation-export.md) and [wiring](../WIRING.md#import). | Require deterministic receipt replay and exact changed-source conflict behavior across restarted clients. Keep uncertain completion distinct from successful commit. |
| P1: provenance | Explicit corrections preserve historical records, do not infer author or authorization. See [corrections](../REVISION_CLIENT.md); team exact evidence and typed artifacts in [#135] and independent observations in [#136] are proposals, not this merged baseline. | Compare later readback to immutable source IDs and correction state, independently check observation anchors and never treat retrieved text as a tool permit. |
| P2: interoperability | Existing team HTTP, CLI, SDK and MCP are scoped; [#139] proposes caller-authorized source discovery. No identity federation or generic ingestion framework is implemented. | Validate documented contracts in a separately approved client with synthetic fixtures first, including current grants on subsequent reads after reload and stable receipt replay. |
| P2: operational readiness | [Team runbook](../TEAM_MEMORY.md) defines backup, restore, reload and limits. Actual workplace delivery and recovery are separate from source tests and retrieval benchmarks. | Confirm real client delivery only in approved test space, operator-controlled restore and revocation, provider-unavailable behavior, and a retention decision before onboarding production data. |

No new ingestion sources, connectors, timers, remote calls, provider permissions or action
authority are added by preview. The acceptance tests use generated conversations only,
not private exports or a real account. They run the real CLI before and after a fresh import,
check output counts and no text leakage on success/refusal, and verify existing database
bytes were unchanged by preview. The fresh import test uses deterministic hash embeddings;
it measures admission and lifecycle behavior, not semantic retrieval quality.

[export]: https://help.openai.com/en/articles/7260999-exporting-your-chatgpt-history-and-data
[#135]: https://github.com/lazarevtill/Morgan/pull/135
[#136]: https://github.com/lazarevtill/Morgan/pull/136
[#139]: https://github.com/lazarevtill/Morgan/pull/139
