# Source-bound private withdrawal preparation and append

**Status: cooperative private operator experiment, no serving enforcement.**
This step joins the existing [exact source observation](team-declared-dependency-audit.md),
[retained checkpoint](team-retained-checkpoint.md) and
[private SQLite journal](team-private-withdrawal-journal.md).
It does not establish operator authentication, physical retention independence,
stop/drain, admission, policy evaluation, withdrawal or deletion. No routes, CLI,
configuration, providers, model calls or default service paths use this module.
Do not run a protected production deployment with these primitives.

## Contract

The trusted local operator independently verifies the existing source deployment and
space incarnation, single offline writer, retention domains and current checkpoint.
The source, retained checkpoint and journal are existing objects, never created by this
coordinator. A single selected event or fact ID is supported per reviewed intent,
matching the existing journal schema. The complete conservative declared closure
includes its revision family, supports and transitive derivatives. Ordinary independent
records are not added to the affected closure. Index/handbook/external copy coverage
and actual pre-ranking exclusion remain requirements in the
[authority acceptance](team-withdrawal-authority-acceptance.md).

`SourceBoundJournal.preview(receipt_id=..., record_id=...)` returns private metadata:
the exact source observation, actual prior and deterministic next journal intent,
and the observed source file's local device/inode pair. The declaration field binds
`WithdrawalClosure.preview_sha256` (scope, project, complete declaration inventory
digest, selected and affected IDs), not only the inventory digest. The separate
content field binds exact affected event/fact SQL values from the same coherent
source observation. No source text is returned or persisted in the intent. The
file observation is an ephemeral conservative replacement check, not a durable
incarnation, proof of chronology, or trusted filesystem attestation. A matching
preview does not authenticate human review or consent.

`prepare(preview)` and `append(preview)` independently recompute the actual source
observation and require exact equality, including selected root, closure, scope,
content and observed file identity. Prepare recomputes the deterministic journal
intent from its actual prior and uses the existing retained preparation transition.
After an exact append commits, a repeated prepare can return the same prepared
receipt only after re-observing the source and verifying the exact pending intent,
retained prior, and actual last journal entry with its recomputed chained hash. A
copied next anchor alone is insufficient. An advanced or acknowledged receipt
is not a prepared retry.
Append verifies the exact pending intent and calls the existing journal's atomic
append or exact pending replay. Neither advances nor acknowledges the retained
checkpoint. Both refuse forged/changed metadata, wrong scope, changed affected
bytes or declaration graph, missing storage or stale anchors.

## Cooperative writer reservation

Each preview/prepare/append opens the requested private existing source file with
SQLite `mode=rw` (never create, migrate or change journal mode). It repeats
the existing bounded file/sidecar/ledger checks, refuses a known rollback-journal
sidecar, acquires `BEGIN IMMEDIATE` with 100 ms busy timeout, enables and verifies
`query_only`, then reuses the bounded source inventory and digest on that
same connection and transaction. The source is not updated. SQLite may create,
manage or checkpoint WAL sidecars when connections open or close; no physical
byte-for-byte disk immutability is claimed. The explicit transaction is rolled
back on every exit; no source writes are committed.

The source reservation remains held for the synchronous checkpoint/journal
operation and final source path/ledger identity recheck. The sequence is:
source reservation, read/check actual journal and retained state, then exact
prepare or append. The append function retains its internal journal transaction
and existing checkpoint rechecks; those operations use their existing bounded
lock behavior. This is not a general cross-process lock hierarchy or shared
transaction across independent stores. Nothing waits on external I/O under the
reservation; the async source store reads are SQLite-only.

Normal SQLite writers contending for this same source file cannot commit changes
while it is reserved. An already held writer lock causes refusal before preparation
or append. Existing WAL readers can continue; this reservation does **not** drain
readers, providers, response delivery, restore, replacement of files, database
copies, noncooperative writers or administrator operations. File/ledger rechecks
narrow a replacement window, but cannot lock the filesystem namespace or detect
arbitrary replace/restore/reuse/rollback of all trusted state. They may detect a
change after the independent durable operation has already happened; refuse and
retain that state for operator reconciliation, never undo it automatically.
An exact content rewind to the same file identity and reviewed logical bytes may
be indistinguishable. No source-side monotonic generation or delivery fence is
implemented. Genuine release safety therefore still requires the independently
verified cooperative offline protocol; do not use this as a live withdrawal gate.

## Recovery and refusal

- Mutation or a changed declaration after preview, before prepare, refuses with no
  pending intent. An unrelated ordinary content-only change outside the affected
  closure may still match; an inventory declaration change invalidates the review.
- Mutation or replacement after prepare, before append, refuses with the exact
  pending intent retained and no new journal entry. The operator must reconcile
  the retained state; no cancellation, replacement enrollment or alternate append
  is inferred. A copied source file with matching logical content but different
  inode is refused by the same preview.
- If a process fails or exits after prepare, the held source reservation releases
  and the pending intent persists. If it exits after the journal append commit,
  the existing exact pending entry remains. Re-observing the same source and
  retrying the exact append can reconcile its own journal commit/flush, but never
  acknowledges or authorizes disclosure. A changed source still refuses.
- The earlier journal/retained verifier continues to reject one-domain stale
  copies and mismatched/retired/re-enrolled authority. No joint rollback or
  power-loss guarantee, no protected serving state, no auto re-enrollment.
  A refused or uncertain operation leaves service admission outside this module.

## Verification

```sh
python -m pytest -q tests/unit/test_team_source_bound_journal.py \
  tests/unit/test_team_withdrawal_inventory.py tests/unit/test_team_withdrawal_graph.py \
  tests/unit/test_team_withdrawal_checkpoint.py tests/unit/test_team_withdrawal_journal.py
```

Synthetic disposable team SQLite files are populated through the actual MemoryGate.
The existing bounded source inventory, real separate private journal and retained
checkpoint are used. Fixtures verify exact review → prepare → append/replay;
unrelated control, stale affected content and declaration changes, mismatched/forged
source/intent, foreign source and journal, missing source and known rollback sidecar
refusal, matching logical copy/replaced inode, busy source, query-only same-connection
observation and no model calls. Hooks attempt actual separate SQLite writer
reservations while checkpoint prepare and journal append execute; normal writers
are refused and readers remain available. Separate subprocess exits immediately
after actual prepare and append commits demonstrate SQLite lock release and
retained pending state, with exact replay. A synthetic disappearance of source
identity after journal commit returns refusal without undoing that journal entry
or advancing the retained checkpoint. These are actual SQLite/process probes,
not production admission, physical-durability or all-storage rollback tests.

The next gate is an independently retained protected admission lifecycle that all
serving and restore paths must honor. Prove it with two synthetic people and two
actual clients in distinct scoped spaces: ordinary positive and denied reads,
selected/dependent evidence and unrelated allowed control; deterministic pause of
a read/delivery boundary; actual withdrawal under verified drain; current and
historical reads, ranking/provider exclusion before limits; replay and restart;
old content restored under current retained policy and unavailable-authority
refusal. A writer reservation or final generation check alone does not meet
that acceptance. Until the full protocol is tested and approved, keep all
ordinary serving behavior unchanged.
