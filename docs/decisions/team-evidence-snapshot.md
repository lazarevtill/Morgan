# Read team evidence on the verified snapshot

Service maintainers should keep the database identity check and the exact records it
authorizes on a single read-only SQLite transaction. Opening the file again for schema
inspection and then for the gate can observe three different states during one request.

## Contract

Callers of the evidence endpoint receive the records visible when SQLite reads the space
identity. A write committed after that read becomes visible on a subsequent request.
The server still checks the deployment ledger and private files on each request. A portable
read checks the active ledger again and derives its namespace from the same transaction.
The external ledger and SQLite do not form one atomic snapshot. The portable timestamp is
an effective-time cutoff. A concurrent commit can precede the timestamp and still fall
outside the database snapshot.

New spaces return missing IDs. Only the exact provisioned identity schema with both version
and application ID zero qualifies for the empty shortcut. Neither case provides portable
evidence. Initialized spaces still load the configured SQLite extension, check the supported
version and source columns, and read through `MemoryGate`. The operator's integrity check
continues to own the full scan.

## Failure and compatibility

Operators can retry a failed read after resolving its cause. A refusal or exception closes
the connection. Reads do not repair a file, stamp an identity or migrate data. There is
no schema, permission, configuration or wire change. The internal path-returning
`TeamStorage.evidence_database` helper is replaced by the scoped `evidence_snapshot`
context manager. Personal readers continue to use `open_evidence_context`.

Reviewers can run the [operator tests](../../tests/integration/test_team_operator.py)
and [independent controls](../measurements/2026-12-31-team-evidence/README.md) to check
ordered output, refusal, cleanup and visibility across an interleaved commit.
