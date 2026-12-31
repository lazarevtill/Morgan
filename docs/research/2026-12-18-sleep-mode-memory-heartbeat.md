# Sleep mode: a heartbeat for memory consolidation

**Status: proposal (2026-12-18), reconciled 2026-12-31; not implemented.** Sleep
would be a bounded maintenance pass, not model training. Morgan's memory core
has no scheduler. A trusted, explicitly invoked host would own source selection,
timing and any independently authorized notification.

This is a revised research record of the [original proposal][original-proposal].
The [historical critic experiment](../measurements/2026-12-sleep-critic.md) does
not justify adding a required model gate, and no old sleep runtime is carried
into the current implementation.

## Desired result

After a verified durable change, show a short local preview of up to three
supported facts, meaningful corrections or noteworthy unresolved items. Label
pending items explicitly; never invent a third item. Each claim should cite its
exact authorized source or revision. The report is a human spot check, not a
checksum or proof of complete semantic coverage.

Current [consolidation limitations](../ROADMAP.md#current-limitations) and
[preparation limits](../decisions/consolidation-revision-byte-limit.md) separate
ranked candidate selection from chronological coverage. A valid commit can omit a
correction, and commit verification does not establish tomorrow's answer quality.
Use bounded authorized source queries rather than giving a proposer or notification
adapter the whole workspace.

## Proposed host-invoked contract

1. **Coverage.** Resolve owner, workspace/project and source stream independently.
   Scan a bounded window from a stable ingestion cursor to a frozen upper bound.
   Distinguish eligible, shown, deferred and excluded counts with reasons. Advance
   past a pending item only after durable replay accounting. Empty, partial and
   unavailable windows are different outcomes.
2. **Commit.** Use scoped admission, [memory guarantees](../MEMORY_GUARANTEES.md)
   and apply-time basis revalidation. Preserve source/revision links and never
   derive authority from remembered text or replace protected facts by inference.
   Record operation identity and verify the exact scoped durable result. Refuse a
   stale basis, retain pending work and reconcile interrupted runs before applying
   again. A verified no-change is not a memory write.
3. **Delivery.** Derive a preview from verified readback and separately labeled
   pending metadata. Keep delivery independent of coverage and commit. Failure
   must not undo memory changes or rerun mutation. Retry only under separately
   granted permission and a known safe outcome; uncertain delivery is not proof
   that resend is safe. A host watchdog can distinguish missing runs, no-change
   receipts and undelivered notifications.

Start with the local preview. An optional external channel would require
separate destination/content authorization and an explicit scoped allowlist. For
restricted spaces send only independently approved aggregates or omit the space.
Do not send raw quotes, identifiers or evidence URLs by default. Provider
acceptance is not proof of device receipt. See the existing
[owner-channel boundary](../decisions/owner-channel-hosting.md).

## Acceptance before adoption

| Fixture | Required result |
| --- | --- |
| Correction outside ranked/display cap | Account for pending work, replay it, and verify current plus historical evidence. |
| Fully scanned window has no changes | Honest no-change, no mutation, distinct from incomplete scan or source failure. |
| Delivery fails after commit | Preserve verified commit; no repeat memory mutation. |
| Interruption before checkpoint | Reconcile exact run, no duplicate revisions or lost pending item. |
| Wrong scope or source access revoked | Refuse affected work or disclosure under current authorization. |

These are proposed acceptance cases, not a test receipt. Next, use the
[reader capability contract](../READER_CAPABILITY.md) to assess whether a reader
uses the latest authorized correction with citations while preserving a truthful
historical answer. Retain the exact inputs and unsuccessful cases in a new
synthetic comparison. Do not infer reader quality from a correctly committed
receipt. Targeted, reviewed corrections are preferable to rolling back a day of
unrelated memory.

Concept inspiration: [LLM under the Hood](https://t.me/llm_under_hood).
Its separate system and corpus sizes are not Morgan benchmarks.

[original-proposal]: https://github.com/lazarevtill/Morgan/blob/d469789c117fd75b58c05d7ad67922503564e5c5/docs/research/2026-12-18-sleep-mode-memory-heartbeat.md
