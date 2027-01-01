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

A recall hit is a candidate, not a verified handoff. An artifact can have an active
revision and current direct references while one of its transitive sources has
been corrected. Inspect the full bounded lineage before using a derived claim;
if it is incomplete or not current, retain the historical record and review the
current source instead of treating the summary as current. Distinct declared roots
are not proof of independent corroboration. See the
[shared-memory acceptance panel](measurements/2026-12-team-shared-memory-acceptance.md).

## Internal full evidence observations (not selective sharing)

A trusted reader can explicitly retain a complete bounded artifact observation for internal
evidence retention. The existing compact inspection does not contain all indirect source text.
The optional Python SDK **full** export preserves the exact raw evidence rows underlying its
observation digest, including every reachable source ID, original text (Unicode and whitespace),
writer labels, recorded/effective timestamps, revision metadata and derivation edges.

```python
from morgan_brain.team_artifacts import export_full_artifact_observation, verify_artifact_bundle

bundle = export_full_artifact_observation(client, "platform", handoff["memory_id"])
# Retain the FULL digest separately in trusted storage, then serialize the bundle.
anchor = bundle["bundle_sha256"]
# After obtaining the JSON bundle and separately retained anchor:
verify_artifact_bundle(bundle, expected_sha256=anchor)
```

The `morgan.artifact-full-observation.v2` response includes `source.namespace`,
`source.observed_at`, `observation`, `observation_sha256`, `bundle_sha256`,
`current_at_export`, `untrusted: true` and `execution_authorized: false`.
The current observation metadata is also available without the Python SDK:
use MCP `evidence(space, ids, portable_namespace=true)` or
`morgan-team-client --space platform evidence ID --portable-namespace`.
The option is explicit and cannot be combined with the historical `as_of`
cutoff. The default exact-evidence response remains unchanged. These options
use the same already-authorized evidence endpoint and do not grant transfer
or execution authority.

Each exact evidence request reads space identity, schema and records in
[one SQLite snapshot](decisions/team-evidence-snapshot.md). A correction committed after
the identity read can first appear on the next request, even if the server selects the
portable cutoff a moment later.

For full exports, fresh previews and revalidation, the SDK first reads the root.
If it names sources, the next authorized read can include the root together with its
direct sources. This applies when the encoded artifact fits in 3,072 UTF-8 bytes and
the complete first record fits in 3,840 bytes of compact JSON, including escaping
and revision metadata. Larger roots follow ordinary discovery. These limits estimate
the cost of repeating an unchanged root. Metadata can change during discovery.

When the combined read covers the entire graph, it is the final snapshot. This can
finish one request earlier. A later correction or grant withdrawal falls outside
the observation. Revalidate before relying on retained evidence. Deeper graphs still
need a complete final read. If there are two portable reads, their namespaces must
agree. The SDK never combines rows from different snapshots into a full observation.

The portable reference is **(source.namespace, memory_id)**, not the local ID alone:
independent deployments can produce identical local note IDs. The opaque namespace is a
domain-separated SHA-256 of the server's existing deployment and space IDs, verified against
the active ledger and the same database snapshot as the final scoped evidence read.
A backup preserving that identity deliberately retains the namespace. A new deployment or
recreated space has a different namespace. No path, credentials or other space IDs are exposed.
An older server without the opt-in evidence namespace is refused. Existing bare evidence and
compact artifact inspection retain their prior wire shape and observation digest.

`observed_at` is the server UTC effective-time cutoff chosen in that read snapshot, not
a proof of external event time or freshness outside that snapshot. `current_at_export`
describes revision states at that cutoff. Later correction, grant withdrawal, restore or external
change may invalidate it. The full bundle digest covers the server namespace, cutoff, observation
and metadata in addition to the original observation digest. It is not a signature; it is
verified against a separately trusted anchor, not its own checksum.

Export **refuses** incomplete, cyclic, malformed, or over-limit graphs instead of silently
substituting another version. Historical sources remain exact; after correction, a complete
export may have `current_at_export: false`. Verification checks both digests, record digests,
closed reachable graph, supported version and currentness metadata, not live authority.
The 4 MiB canonical bundle limit is an additional integrity check on already parsed data,
not an untrusted wire parser: callers must bound incoming bytes and reject duplicate JSON
object keys before parsing.

Completeness means only the referenced derivation graph, not full workspace history, all
revision siblings/ancestors (only their metadata is included), external files or every relevant fact.
The deprecated-in-design compatibility name `export_artifact_bundle` invokes the same explicit
full observation workflow; it is not a selective share operation.

### Selective context preview for human review

The separate `morgan.context-preview.v1` contract is a **private preview**. A fresh
preview obtains the same complete, authorized observation and selects only the root's exact
stored text by default. Additional source IDs must be explicitly selected, present in the
validated graph, distinct, and different from the root. Unselected rows become minimal
namespaced references with revision status and `disclosure: "withheld"`; no raw source text,
author labels, timestamps or content digests from withheld rows are copied into the preview.

```python
from morgan_brain.team_context import (
    preview_artifact_context, project_artifact_context, verify_context_preview,
)

preview = preview_artifact_context(client, "platform", handoff["memory_id"])
selected = preview_artifact_context(
    client, "platform", handoff["memory_id"], selected_ids=[original["memory_id"]]
)
# Or use an independently anchored full observation already retained in private storage.
selected = project_artifact_context(
    bundle, expected_sha256=anchor, expected_namespace=trusted_namespace,
    selected_ids=[original["memory_id"]],
)
# Anchor the preview digest separately as well.
verify_context_preview(selected, expected_sha256=trusted_preview_sha256,
                       expected_namespace=trusted_namespace)
```

Trust the namespace and full/preview anchor from an authenticated source read and separately
retained integrity record, not a candidate's self-asserted origin or checksum. The projection
has an independent SHA-256, preserves the source namespace, exact IDs and UTC cutoff,
records the full bundle digest, and marks currentness as of the observation. Selected raw
text and content digests are copied exactly, including historical source versions.
Unknown or duplicate selection IDs and incomplete full graphs are refused. A withheld
reference is not missing evidence, and the preview cannot reconstruct its bytes. As with full
observations, callers must bound JSON input before parsing and reject duplicate object keys.

### Revalidate a retained private selection

Before relying on a previously retained current preview, a consumer can ask the
same authorized source for the same root and selection again:

```python
from morgan_brain.team_context import revalidate_context_preview

fresh = revalidate_context_preview(
    client, "platform", selected,
    expected_sha256=trusted_preview_sha256,
    expected_namespace=trusted_namespace,
)
```

The helper verifies the separately trusted old anchors before reading, refuses
an originally historical preview, and obtains a fresh complete source
observation through the caller's existing read grant. An agent credential is
not proof of a human identity, and a preview grants no access to another space.
The root, namespace,
ordered reference identities, disclosure and revision states, and included
exact bytes and digests must match; all references must still be active. An
older observation cutoff is refused. Missing or denied reads and changed
selections fail rather than substituting a newer revision. The original
preview is unchanged. Fresh observation and full/preview digests are not
required to equal the old ones; retain the fresh anchors separately.

This is a read-time check of the selected content and declared reference
identities, not a proof of unchanged withheld bytes or graph edges omitted
from the old preview. It does not authorize a recipient, transfer, import,
write, operation execution or delivery. The source can change, or a grant can
be revoked, after the observed cutoff. It is not an independent durable
rollback or item-withdrawal interlock; those require separate policy and
serving/restore enforcement. Do not use it to claim continuing authorization
or to recall already disclosed copies.

### Private review from the command line

The opt-in module command uses the same SDK and wire format. With your existing
`MORGAN_TEAM_URL` and `MORGAN_TEAM_TOKEN` or `MORGAN_TEAM_TOKEN_FILE` configuration,
select explicit source IDs and review the output privately. No new server route or MCP tool
is installed. For example, in a shell with a private review directory:

```sh
umask 077
python -m morgan_brain.team_context_cli preview --space platform \
  --root "$ROOT_ID" --select "$SOURCE_ID" > preview.json
```

The root is always included; omit `--select` for root-only, or repeat it for more sources.
The command reads the bounded complete graph **inside the trusted source client** before
projecting it. Withheld source bodies are not printed. The selected root, source text and
reference metadata may still be sensitive or include credentials in historical records;
this is not a content redactor. Do not put results in agent logs, a shared directory or a
remote processor. Shell redirection controls file permissions; the module does not create
or manage private files. Use a new private file rather than replacing a retained observation.

For a previously reviewed selection, obtain `EXPECTED_SHA` and `EXPECTED_NAMESPACE` from
separately retained trusted anchors, not by re-hashing the untrusted preview. Verify offline
or request a new observation at the explicit source:

```sh
python -m morgan_brain.team_context_cli verify \
  --expected-sha256 "$EXPECTED_SHA" --expected-namespace "$EXPECTED_NAMESPACE" < preview.json
python -m morgan_brain.team_context_cli revalidate --space platform \
  --expected-sha256 "$EXPECTED_SHA" --expected-namespace "$EXPECTED_NAMESPACE" \
  < preview.json > fresh-preview.json
```

`verify` requires no configured endpoint or credentials and prints only `{"valid":true}`.
It checks an integrity record, not the present lifecycle or disclosure rights. `revalidate`
checks the retained anchors before resolving credentials or sending a source request and
returns the same private preview schema with a fresh cutoff. Keep the previous reviewed
selection and anchor until a human has reviewed the new one. All three commands use UTF-8
JSON; retained input is bounded (4 MiB plus 128 bytes for explicit digest and framing),
with duplicate keys and malformed input refused. Operation errors produce no JSON on stdout
and no input text or credentials in the diagnostic; exit status is nonzero. These are read
operations, never transfer, import, model-processing, write or execution authorization.

**Actual human transfer remains a separate authorization boundary.** Even the root's
text can contain sensitive derived content or private references, and minimal reference
IDs or lifecycle states may themselves be sensitive. Do not send this preview to a
recipient before an authorized human has reviewed every included byte and reference,
confirmed source disclosure permission and destination consent/retention policy. Neither
the preview nor the full observation proves such approval: `transfer_authorized: false`
and `execution_authorized: false` are explicit. No real transfer or import is implemented.

Within a shared authorized space, publish a separate derived artifact with exact source IDs to
extend the handoff; corrections are separate revisions. Across spaces or organizations there is
no automatic import, identity remapping, permission transfer, or fork write. Only transfer data
if the humans with authority over it have expressly approved the recipient and storage. Grant
revocation prevents fresh authorized reads but cannot recall already retained copies.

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
