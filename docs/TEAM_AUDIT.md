# Independently anchored team-memory audit observations

The optional `morgan_brain.team_audit` SDK stores explicit operator observations in a
separate, operator-private SQLite journal. It records only scoped artifact IDs,
observation hashes, an asserted observer and disposition. It is not part of the
agent-facing MCP/HTTP service and does not grant any action or access.

An operator can inspect a handoff via a dedicated read-only team credential, compare
the evidence and record a receipt in a process and directory agents cannot access.
Retain the latest head independently (for example an existing protected audit
system). The database alone is not proof of integrity.

```python
from pathlib import Path
from morgan_brain.team_audit import GENESIS, AuditJournal, AuditObservation
from morgan_brain.team_artifacts import resolve_artifact

# An explicitly configured, read-only TeamMemoryClient and operator-reviewed ID.
observation = resolve_artifact(client, "platform", handoff_id)
journal = AuditJournal(Path("/operator/audit/ensemble.db"))
try:
    # Load this from the independently protected anchor store, not from the journal.
    # GENESIS is only for a newly created journal.
    anchor = GENESIS
    journal.verify(expected_head=anchor)
    result = journal.append(
        AuditObservation(
            receipt_id="review-2026-12-23-1",
            space="platform",
            memory_id=handoff_id,
            observer="operator-reviewer",
            observation_sha256=str(observation["observation_sha256"]),
            disposition="observed",
        ),
        expected_head=anchor,
    )
    journal.verify(expected_head=result.head_sha256)
    # Persist result.head_sha256 in the independent anchor store before any new append.
finally:
    journal.close()
```

Each append is a SQLite transaction with a caller-supplied expected head. Exact
receipt replay returns the original receipt digest and the current head separately;
a historical replay cannot accidentally reset the anchor to the old entry.
Changed receipts and concurrent appends from a stale head are refused. A full
verification walks the chain and checks its exact final digest against the retained
head. The head must be retained externally after every committed append; reconcile
a lost acknowledgement with the exact latest receipt, not with a new receipt ID.

The API only appends and verifies; it has no update or delete operation. The file
is POSIX-private, separate from the memory and task databases, and rejects foreign
formats and non-private or linked files. This is not an operating-system security
boundary against a process with the operator's credentials. If both the journal and
the independently stored anchor are under the same agent's control, that agent
can replace them. A hash chain is not a signature, and a disposition of
`reviewed` is not an authorization or external execution receipt. Do not put raw
notes, personal details or credentials in the observation fields.

This implementation does not install a service, provide an external WORM store or
change team grants. Operators must supply separate credentials, protected storage,
retention and backup policy. Tests verify reopen/replay, stale and competing
heads, changed observations, tamper/truncation detection and input-path isolation.
