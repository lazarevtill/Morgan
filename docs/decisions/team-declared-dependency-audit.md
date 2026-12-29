# Inspect declared team-memory dependencies without changing disclosure

**Status:** private local read-only developer/operator diagnostic. The existing
team service, grants, model calls, artifact publication and restore behavior
are unchanged. There is no serving route, public command, decision store or
item-level withdrawal implementation.

## Question answered

For one explicitly selected team-space incarnation, which persisted record
identities are linked to the selected identities by the supported declarations?
For example, a correction can link an original and its revision family; a
structured distill or handoff can name source records; a fact can declare
supporting events or its superseding fact. The diagnostic conservatively
includes the revision/supersession family and transitive declared dependants.
It does not infer dependencies from prose or similar embeddings.

The graph is constructed from a complete raw event/fact inventory in one
SQLite read transaction. The private caller supplies the expected deployment
and immutable space identity. The adapter checks the existing private registry
and source files before opening SQLite, verifies database identity inside the
snapshot, then rechecks registry, path/inode and database identity afterward.
It never prepares a missing store, reconstructs a missing registry, initializes
schema, writes content or dispatches a model. It refuses
unknown, malformed, foreign, ambiguous, missing, cyclic, truncated or
over-limit declarations rather than quietly dropping them. Validation also
runs for an empty selection. The current conservative limits are 50,000
records, 300,000 declared links, a 1 MiB bounded registry read, 256 columns
per source table, and a 64 MiB source budget (both on-disk database plus
existing sidecar bytes before opening and logical SQLite pages before identity
or schema queries). Identity checks materialize at most two Boolean rows per
table; this deliberately refuses a static oversized or malformed source
before reading its records. These are conservative input budgets, not a
guarantee of exact process RSS or SQLite-internal allocation limits.

## Internal caller contract

A trusted local operator with already-authorized OS access and independently
known scope and record identities can call the internal Python adapter:

```python
from pathlib import Path

from morgan_brain.surfaces.team_storage import TeamStorage
from morgan_brain.team_withdrawal_inventory import inspect_declared_dependencies
from morgan_brain.team_withdrawal_types import WithdrawalScope


async def inspect(root: Path, deployment: str, space_id: str, record_id: str):
    return await inspect_declared_dependencies(
        TeamStorage(root),
        "platform",
        WithdrawalScope(deployment=deployment, space_id=space_id),
        requested=(record_id,),
    )
```

The returned private metadata includes the verified scope, event/fact counts,
selected and affected IDs, deterministic **declaration** and preview digests.
These are not content hashes, authentication, proof of independent authority,
or permission to disclose the records. Keep record identities and digests in
the private operator context. Never log them to an ordinary client or use
the preview to choose visible retrieval candidates. A changed graph can
produce a different digest; the same graph can occur across different
content snapshots.

## Private affected source observation

The separate internal `observe_withdrawal_source(..., requested=(record_id,))`
operation requires a nonempty selection and returns a `SourceObservation`:
the existing declaration closure plus a content digest. It does not return
record bodies. It validates the same exact scope and current source schema,
then computes the closure and hashes affected rows in **one read transaction**.
The v1 observation is pinned to source schema version 11 and requires all
and only the reviewed visible columns (names
and declared SQLite types) in `memories` and `facts`. Physical schema column
order can differ across normal migrations. The ordinary diagnostic remains
available independently.

The digest covers all stored SQL scalar values of each selected or
transitively affected event and fact, including content, provenance, raw JSON
fields, timestamps, status, fact validity and dependency declarations. It
starts with a domain marker and a length-framed canonical JSON header containing
schema version, scope, project and declaration-preview digest; then frames the
record kind and all named fields in lexicographic affected-ID order. Original
text values are preserved even if a domain-model parser would normalize them
to the same value. This is **logical SQL value identity**, not a physical DB
file hash, signature, or hash of all SQLite storage bytes. It does not cover
FTS/vector indices, external caches, session histories or undeclared copies.
Unrelated content-only edits do not alter this affected-content digest, but
any changed complete declaration graph invalidates the bound preview.
A later source schema must be explicitly reviewed before this encoding is
extended.

The existing physical/page/record/column limits still apply. The source
database must use UTF-8 encoding. Before loading any event or fact into the
domain decoder, after scope and schema validation, fixed SQL queries check
every row in the complete scope. Each row may contain at most 4 MiB of
aggregate SQL value bytes: the sum of `length(CAST(value AS BLOB))`
over all visible reviewed columns (NULL counts as zero; numeric values use
SQLite's textual representation). This counts UTF-8 text including embedded
NUL characters, not field character counts. A SQL-side limit returns only a
refusal marker, not row data. SQLite's separate 4 MiB length limit catches
oversized individual values and may impose a more conservative limit.
Canonical framed input to the hash is capped at 64 MiB; its size is distinct
from the raw value budget. Invalid stored SQL scalar types, missing/duplicate
affected rows, unsupported columns, nonfinite numeric values and exceeded
budgets refuse rather than return partial identity. These are logical input
budgets, not measurements of physical row/storage size or exact Python and
SQLite memory use.

`revalidate_withdrawal_source(storage, space, reviewed)` independently reads
the source again and compares the complete observation. A stale affected
content value, changed declaration, missing or foreign scope refuses. It
does not authenticate the reviewed observation: the caller must retain its
exact identity in a separately trusted operator domain. A content restore can
reproduce an older observation exactly, so comparison alone cannot establish
a current generation. A trusted writer can also change content immediately
after the observation; it is neither a lock nor a cross-store transaction.
No authority journal, serving path, provider or write uses this primitive.
The independently retained checkpoint, future verified journal append and
stop/drain admission protocol remain separate gates. Do not use the digest
as evidence of disclosure permission or complete withdrawal.

## Evidence and provenance

This slice adapts the pure dependency graph and consistent SQLite inventory
work from stages 2 and 3 of
[PR #150](https://github.com/lazarevtill/Morgan/pull/150), commits
`5ac8bbb` and `06c18fb`. The small scope/error types are independent of
the draft's authority store. The authority-enrollment, write decisions,
fencing and ASGI experiment are not imported.

The focused tests construct real disposable team SQLite databases and check
deterministic transitive/family closure, malformed/foreign declarations,
schema and record budgets, missing registry, one-snapshot counts while an
ordinary writer commits, and same-identity database replacement. They check
metadata-only results, unchanged source content, and no model dispatch. The
affected-content tests additionally exercise raw text normalization differences,
dependent and unrelated content edits, stale revalidation, two independent
spaces with matching record names, a concurrent content commit, exact older
SQLite backup restoration, malformed/oversized source and digest budgets.

```sh
python -m pytest -q tests/unit/test_team_withdrawal_graph.py \
  tests/unit/test_team_withdrawal_inventory.py
```

## Boundaries

The private directory and registry are operator-controlled; the caller must
supply independently known scope and not rely on this diagnostic to authenticate
another principal. Read-only SQLite may coordinate with existing WAL/shared
memory files. Trusted concurrent writers can change sidecars between preflight
checks; this is a snapshot observation, not a lock, transport lease or
protection against an adversary with the operator's filesystem authority. An older,
matching content restore can legitimately change its graph; neither this
diagnostic nor the current registry establishes a monotonic disclosure
authority. A future withdrawal implementation must separately establish
independently retained authority, complete indexed dependencies, mandatory
pre-ranking and read/write/provider/publication interlocks, cross-process
fencing and restore/replay boundaries. No claim covers external copies,
handbooks, undeclared derivations, erased content or paraphrases. A trusted
operator can use the read-only audit to investigate known declaration
quality today without introducing those incomplete enforcement mechanisms.
