# Sleep mode: a heartbeat for memory consolidation

**Status: proposal, 2026-12-18.** This document adds no scheduler, memory ingestion, or
notification channel. “Sleep” means a bounded maintenance pass, not training model weights.

## What the owner should see

An authorized caller can periodically hand selected changes from one workspace to Morgan. After
the durable result is verified, the owner can see one short line with up to three highlights: a
useful new fact, a meaningful correction, and a noteworthy unresolved item if present. An
unresolved item must be labeled pending, not remembered. A surprising or funny item is welcome
if it is safe and supported; never invent a third item or let novelty displace a correction.

Example (synthetic): “2 saved: staging now uses PostgreSQL; the Monday deploy moved to Tuesday.
1 conflicting note needs review.” Each claim in the local preview should open its exact source
or revision. This is a human spot check, not a checksum or a claim of complete semantic coverage.

## Why rereading a commit is not enough

Morgan's [roadmap](../ROADMAP.md#current-limitations) describes empty-query recall with a limit
of 50 results, some of which can be facts. This is not a chronological source scan. The
[consolidation selector](../decisions/consolidation-revision-byte-limit.md) prioritizes explicit
revisions only after capture and shows at most 30 records. A valid commit can therefore omit
an important correction. Provenance and commit verification do not establish that tomorrow's
reader will treat the corrected value as current.

A large accessible corpus is not a large model context. Use bounded source queries, aggregation,
and exact evidence reads to assemble only what a run or question needs. Do not send a whole
workspace to the proposer or to a notification adapter.

## Proposed run contract

1. **Coverage:** An explicitly invoked caller names the authorized owner, workspace/project and
   source stream. Enumerate a bounded window from a stable ingestion cursor up to a frozen upper
   bound. Keep eligible, shown, deferred and excluded counts distinct, with reasons for deferral
   or exclusion. A correction outside a ranked or byte-limited candidate set remains pending.
   Advance past a pending source only once it has been recorded durably for replay. A fully
   scanned empty window is different from a partial window or an unavailable source.
2. **Commit:** Use the existing scoped admission, [memory guarantees](../MEMORY_GUARANTEES.md)
   and apply-time basis revalidation. Preserve source attribution and revision links; never
   infer authorization from source text or replace protected facts with an inference. Record the
   run ID and verify applied revisions through exact scoped readback. If the basis changed,
   refuse the stale write and keep the affected work pending. On restart, reconcile the prior
   run before applying again. A verified no-change result is not a memory write.
3. **Delivery:** Build the local preview from readback and separately labeled pending metadata.
   Keep coverage, commit and delivery outcomes separate. Delivery failure must not undo a
   committed revision or rerun mutation. Retry delivery only when authorized, with the same
   run identity; a provider timeout with an unknown outcome is not proof that a resend is safe.
   Provider acceptance is not device receipt or reading. A caller-owned watchdog can distinguish
   a missing run from a recorded no-change or an undelivered notification.

Start with a local preview. An optional Telegram adapter would require separate destination and
content authorization and use a workspace-specific allowlist. For restricted spaces use only
explicitly allowed aggregate counts, or omit the space entirely; do not send raw quotes,
identifiers, evidence URLs, or sensitive metadata by default. A memory write never authorizes
publication. See [owner channel boundaries](../decisions/owner-channel-hosting.md).

## First acceptance pass

Use a scratch store with synthetic sources, a fixed proposer, and a fake delivery sink. Keep
the exact inputs and outcomes so failed cases cannot disappear from the results.

| Fixture | Required result |
| --- | --- |
| Important correction falls outside ranked recall or the display cap | Capture accounting shows it as pending; replay considers it, and exact reads preserve current and historical revisions. |
| Fully scanned window contains no eligible changes | Report no change, with no fictitious highlights or writes; backlog and source failures stay distinct. |
| Commit succeeds but delivery fails | The commit remains verifiable; any authorized delivery retry does not reapply it. |
| Interruption between commit and checkpoint | Restart reconciles the run; no duplicate revision and no lost pending item. |
| Scope mismatch or source revocation before apply | The affected write and any external highlight are refused; no cross-workspace evidence leaks. |

Then use the separate [reader capability contract](../READER_CAPABILITY.md) to test whether
a reader answers a next-day question with the latest authorized correction, citations and
honest uncertainty, while still answering a historical question correctly. Passing this small
replay does not establish reader quality, deployment readiness, or physical message delivery.
Prefer a targeted, reviewed correction over restoring an entire day's memory.

Concept inspiration: the [LLM under the Hood](https://t.me/llm_under_hood) write-up on sleep-mode
memory integration. Its separate system and reported corpus sizes are not Morgan benchmarks.
