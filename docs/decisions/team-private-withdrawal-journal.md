# Private SQLite withdrawal journal, not serving authority

**Status:** bounded private operator experiment, not enabled in any service.
This slice gives the [retained checkpoint](team-retained-checkpoint.md) an
actual journal observation to inspect and a deterministic append to test.
It does not verify review authority, source content, service quiescence,
provider work, delivery, or restore admission. There is no withdrawal route,
configuration, CLI, change to content, or data disclosure. Do not operate a
protected deployment with this primitive alone.

## Scope and trust

The trusted local POSIX operator chooses one canonical absolute new directory
for each journal incarnation and independently knows its deployment and space
identity. The separate retained checkpoint must live outside both content and
authority-journal backup rollback domains. The caller must keep the journal
and checkpoint on independently protected storage and coordinate a single
offline writer. The filesystem owner and cooperative local storage are
trusted. The implementation cannot establish that physical separation,
authenticate the operator, prove stop/drain, prevent concurrent or malicious
operator changes, or detect joint rollback of all trusted copies.

`PrivateWithdrawalJournal.provision` makes an explicit new private directory
and SQLite file. It generates a random 128-bit nonce and binds it and the
deployment/space identity into the generation-zero digest. Ordinary opening
requires existing matching storage; it never creates or repairs the journal.
An independently retained genesis cannot be recreated by provisioning another
journal for the same scope. Enrollment remains a separate explicit operator
step, never automatic recovery after loss. If provisioning fails partway,
stop and reconcile; do not delete the existing directory or silently provision
a replacement.

The journal stores canonical reviewed-intent metadata only: scope, receipt
and record identities, declaration and separate content digests, prior and
next generation/digest. It stores no source bodies or model output. A new
entry's digest is SHA-256 over a versioned domain and canonical JSON of the
reviewed intent without the circular next-anchor field; the prior anchor
binds the chain to its genesis. A reader recomputes the complete ordered chain
and refuses missing generations, changed scope, noncanonical encoding,
duplicate receipt identities or mismatched digest. These are private
integrity observations, not signatures, external approval or a disclosure
permit; record IDs and digests must not be logged to ordinary callers.

## Synthetic operator sequence

The API is internal Python only. The following describes the tested sequence,
not a production runbook:

1. Explicitly provision the journal and retained checkpoint separately;
   independently enroll the exact observed genesis.
2. `journal.plan(receipt_id=..., record_id=..., declaration_sha256=...,
   content_sha256=...)` reads the actual bounded journal and computes the new
   intent's deterministic next anchor. Supplied digests are reviewed metadata,
   **not independently verified source observations** in this slice.
3. The separate checkpoint retains the exact prepared intent from the actual
   prior observation. `journal.append(intent, checkpoint)` checks that
   exact pending intent, recomputes the actual chain in a SQLite write
   transaction, and inserts only the next entry. A mismatched, retired,
   unknown, advanced or already acknowledged checkpoint refuses append.
4. If the exact prepared entry already exists at the actual next anchor,
   append revalidates it and repeats the flush boundary without inserting a
   second row. Another receipt or altered intent refuses.
5. The synthetic caller can inspect the actual journal observation again and
   test the separate checkpoint's advance/acknowledge methods. The journal
   never advances or acknowledges it automatically and neither operation
   authorizes service admission.

The two stores have no common atomic transaction or shared admission lease.
Accepting caller-supplied digests is deliberately **not** the future source
binding step; the [source observation](team-declared-dependency-audit.md)
must be independently revalidated under a proven offline stop/drain
protocol before a real decision. A matching snapshot alone cannot prove
source freshness until commit or across delivery. This is why the journal
is not integrated with serving routes or the source observation path.

## Storage boundaries and failure

Existing authority parsing is bounded before materializing entries: owner-only
regular no-link file, canonical private directory, no known SQLite rollback/WAL
sidecars, valid rollback-mode SQLite header (refuse WAL even with no sidecar),
4 MiB physical file and logical page budgets, exact version/application ID and
two supported STRICT tables (SQLite 3.37 or newer). Check schema and known
scope before reading bounded identity fields. Count at most 512 entries,
reject individual canonical intent values over 2 KiB, require exact normal
form and full sequence. The limits are input budgets, not precise allocated
SQLite/Python memory or power-loss guarantees. A trusted filesystem owner
can still replace or modify files; repeated inode and path checks do not make
a general anti-tamper lock.

Writes use SQLite DELETE journaling, synchronous EXTRA, BEGIN IMMEDIATE,
and explicit file/directory flush after closing the connection. Provisioning
also flushes the parent directory. The operator must independently validate
both stores and retention before proceeding. No automatic cleanup,
truncation or hot-journal recovery is attempted.

| Synthetic cutpoint | Result |
| --- | --- |
| Before append or mismatched prepared intent | No appended entry. |
| Process exits before SQLite commit, rollback sidecar remains | Refuse open/append; leave sidecar untouched for operator reconciliation. |
| Commit completed, caller exits or outer flush fails | Exact pending replay may re-verify the committed next anchor and repeat the flush. |
| Older/altered journal but current retained checkpoint | Actual observation differs; checkpoint verification refuses. |
| Current journal but older retained checkpoint | Retained verification refuses. |
| Missing/foreign/newly provisioned journal for same scope | Refuse matching the retained genesis/current anchor. |
| Both trusted stores rolled back or replaced together | Outside the guarantee. |

No actual user data, remote authority, model or external provider participates.
The tested process crashes are not power-loss, multi-host, or independent
storage certification.

## Evidence

```sh
python -m pytest -q tests/unit/test_team_withdrawal_journal.py \
  tests/unit/test_team_withdrawal_checkpoint.py
```

The fixtures exercise actual disposable SQLite writes and the retained
checkpoint; exact replay, forged next anchor, duplicate receipt, two spaces,
random reinitialization, one-domain backup rollback in both directions,
tampered/recomputed chain, malformed/oversized input, unexpected schema,
private-file and WAL preflight, writer contention, flush failure, and separate
process exits before/after commit. An intact matching checkpoint is used as
the independent observation in each scenario, but these temporary directories
do not prove physical separation.

The next distinct gate is the exact source-to-intent binding and recovery
orchestration under approved, verified stop/drain. Complete dependency
index and mandatory pre-ranking, serving, transport and restore policy
remain unimplemented. Do not describe this experiment as item withdrawal,
access enforcement, or revocation of previously disclosed copies.
