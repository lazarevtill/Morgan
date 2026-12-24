# Agent ensemble memory: originals, derivations and handoffs

Morgan is a memory substrate, not an autonomous coordinator. The current team service
provides named spaces with per-agent read/write grants and immutable note revisions.
An authenticated author is the service agent, not necessarily an individual human.
The distinction matters when people and agents share a memory.

## Exact evidence

Use `TeamMemoryClient.evidence(space, ids, as_of=None)`, the MCP `evidence` tool,
or `morgan-team-client --space platform evidence ID [ID ...]`. The authenticated
HTTP route accepts `POST /v1/spaces/{space}/evidence` with `{"ids": ["ID"]}`
and optionally `as_of` (ISO time with zone). The read grant is checked before
the database is consulted; missing and foreign IDs are indistinguishable.
At most 32 distinct IDs are accepted. Earlier versions remain readable and carry
their revision root, current leaf IDs/count, recorded and effective time and
revision state as of the requested time, plus a content SHA-256. This is an exact read, not search;
it does not configure/run a model or create/migrate a database.

## Typed records

The existing shared note path accepts UTF-8 text. The optional artifact SDK and MCP
tools `remember_artifact` and `inspect_artifact` compose on top of this path.
There is no new storage, separate worker, automatic action or scheduling permission.

```python
from morgan_brain.team_artifacts import Handoff, TeamArtifact, publish_artifact, resolve_artifact

# client is an existing authenticated TeamMemoryClient; use an authorized space.
original = publish_artifact(
    client, "platform",
    TeamArtifact(kind="capture", title="Release decision", text="Release Thursday",
                 origin="reviewed project note"),
    request_id="release-original-1",
)
summary = publish_artifact(
    client, "platform",
    TeamArtifact(kind="distill", title="Release summary", text="Thursday rollout",
                 origin="agent summary", source_ids=[original["memory_id"]]),
    request_id="release-summary-1",
)
handoff = publish_artifact(
    client, "platform",
    TeamArtifact(
        kind="handoff", title="Review release", text="Check the date against the source",
        origin="agent handoff", source_ids=[summary["memory_id"]],
        handoff=Handoff(owner="reviewer", status="proposed",
                        acceptance=["Confirm the current date"]),
    ),
    request_id="release-handoff-1",
)
record = resolve_artifact(client, "platform", handoff["memory_id"])
```

`capture` keeps the original text verbatim as a JSON field. `distill` links the
exact source IDs rather than replacing originals. `handoff` adds a proposed
owner, reported status, and acceptance criteria. The origin string is asserted
by the writer; it is not independently authenticated. Existing revision links
are for corrections, not derivation; use `revises` to append a correction to a
record, not when producing a summary of it.

Publishing a derived record needs the space's read **and** write grants. The
server checks the exact delivery receipt before evaluating current direct source
IDs for a new note, so replaying the same committed request works after a source
is revised. The typed SDK marks the request explicitly; an older server that
does not support it refuses it rather than accepting unvalidated data. The
server also reserves the structured-envelope prefix on the ordinary note path.
Direct references must be active and unconflicted when admitted. The server
checks them before embedding and again in the write transaction, so a source
corrected in between refuses the note. A source may still change after the note
is stored; inspection checks them again. Credential-shaped
text admission is applied to the unescaped artifact fields as well as the
stored envelope, not just its serialized form.

Inspection retrieves direct references and walks at most 32 unique note IDs,
then checks the discovered links and revision states in one final scoped read.
It reports missing, inactive, conflicted, invalid, cyclic and truncated lineage
as not current or incomplete. A current lineage is structural evidence, not
entailment or proof of a human origin. Plain notes are leaves. There is no claim
that every source external to Morgan was captured. Inspect individual IDs for
the exact original text. No source is silently replaced with a newer one.

## Control and audit boundary

The December 2026 [METR control assessment](https://metr.org/blog/2026-12-22-anthropic-control-assessment/)
motivates a clear separation between shared information and delegated authority.
Morgan's existing scoped grants, immutable revision history, request receipts
and explicit task journal are the foundation, but do not constitute an
independent tamper-proof audit service. In particular:

- A handoff is a report written to shared memory. Its proposed owner and status
  confer no permission and are not independently verified execution receipts.
- Tool users must independently authorize effects; the inspection result always
  returns `execution_authorized: false`. No model calls or actions are triggered.
- Use distinct agent credentials, narrow grants, an unprivileged server and
  operator-owned backups. An independent protected audit sink, revocation across
  external executors, and actual multi-agent deployment acceptance remain
  separate work. Do not treat a successful memory test as a production security
  certification.
- Retain old evidence and current revisions; a heartbeat summary is useful for
  human inspection, not proof of correct operation.

Inspection also emits a deterministic observation SHA-256 over the scoped evidence snapshot.
A separately trusted consumer may retain it in the [operator audit journal](TEAM_AUDIT.md)
and anchor the journal externally; the observation hash alone is not a signature
or an independently protected audit log.

The integration tests exercise the real MCP stdio and HTTP surfaces with
disposable credentials and synthetic notes, including a stale transitive source,
exact replay, cross-space denial and missing/invalid/oversized IDs. The tests do
not claim live Slack, agent orchestration or external side effects.
