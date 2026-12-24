# Team item withdrawal: acceptance design, not implemented

A portability workflow needs the owner of a team space to be able to withdraw
an item without destroying its original bytes. At main
`f47bb73b2281cdc2e5527f89d4f9427a12d9c1fe`, Morgan has corrections, exact
historical evidence and space-grain retirement, but no such item-level authority
or disclosure fence. Do not use correction as revocation, or call a read filter
erasure. This design is specific to team memory, not a new control plane.

## Current behavior and evidence

| Path | Current behavior | Implication |
| --- | --- | --- |
| `/remember`, `/recall` and `as_of` | Corrections append immutable revisions. A current correction suppresses the earlier event in ranked recall; a historical cutoff can select it. | A correction is a semantic update, not a stop-disclosing decision. |
| `/evidence` | Scoped exact evidence deliberately returns inactive versions, including text, hash and revision metadata. | Ordinary historical readers still see the earlier item. |
| `TeamArtifact` and resolver | Publication validates current direct evidence. An existing derived artifact has its own stored text and revision family; the resolver reports non-current lineage and returns artifact and available direct source records. | A stale-lineage flag is not an access decision. Distill/handoff descendants need a separate withdrawal rule. |
| Retry | Internal `_delivered` checks prior exact bytes via `gate.get` before new-source validation. | Reconciliation is not authority to publish or reveal a withdrawn item again. |
| Operator | Offline `check`, `create`, `backup`, `restore`, `retire`; `spaces.json` binds databases to deployment and space incarnation. Restoration of a matching older DB is legitimate; the binding ledger can currently be rebuilt from databases when absent. | A content snapshot cannot be the authority for a monotonic item withdrawal; missing authority cannot mean none. |
| Grants | Agent read/write grants are evaluated on each team request; config reload swaps current configuration. | A grant governs the whole space, not a specific item, and cannot cancel requests already in flight. |

The synthetic integration probes
`test_correction_and_restore_preserve_historical_evidence` and
`test_structured_derivations_remain_records_after_source_correction` in
`tests/integration/test_team_operator.py` pin the distinction. Existing
`test_exact_evidence_preserves_versions_and_scope` and the team revision and
audit-observation suites establish related boundaries. They are tests of the
current ordinary contract, not a test of successful withdrawal.

If a deployment needs to stop new ordinary requests immediately, remove affected
read/write grants (or the space from all agent grants) in the operator-reviewed
configuration and reload, then verify the result and wait/stop the service for
in-flight requests to end. This temporarily disrupts the whole affected scope;
it does not withdraw an item, recall already released copies, change backups,
or make raw storage private from its OS owner. No production action is proposed.

## Required contract

- An explicit offline operator action, separate from agent read/write tokens and
  all remembered instructions, accepts a validated deployment, immutable space
  incarnation, exact existing record ID, and an operator-approved operation
  receipt. It previews affected IDs/counts without text, refuses foreign or
  unknown IDs, and binds confirmation to the preview's exact generation.
  Repeated receipt+intent reconciles without a new decision; mismatched reuse
  refuses. An operator audit/receipt is separate from memory and carries no
  stored source text. No model invocation, automatic withdrawal, or restoration
  of disclosure from an ordinary write.
- Persist monotonic withdrawal decisions in a private authoritative store
  outside each content DB and independently of its rollback snapshots. Bind
  authority to the deployment and immutable space incarnation, version its
  schema, retain an independently protected generation/checkpoint, and require
  an explicit audited initial enrollment. Old or missing/invalid authority,
  incomplete migration, or a mismatched generation fail closed for the
  affected incarnation, including on restart or restore. The existing
  reconstructible space registry is not sufficient by itself. Recreate a space
  only under a new incarnation; do not recycle its withdrawal state into
  another space. A recovery run must restore the latest authority from its own
  independently retained copy, not infer an empty ledger from content. Define
  and test the flush/atomic commit/checkpoint order; do not claim resistance to
  an administrator rolling back every trusted copy or changing the binary.
- Keep original content privately in the operator-controlled database and
  snapshots; never physically delete it as part of withdrawal. No promise to
  retract prior exports, clients' cached responses, previously delivered
  artifacts, copied text or provider records. True erasure, legal retention,
  backup disposal and authorized access to retained originals need a separate
  contract and policy. No permanent hidden-data administrative endpoint is
  implicit in the command.
- Preview a conservative closure covering the named record's revision family
  and declared transitive dependants, including structured distill/handoff
  chains and facts with that support. Preserve original links privately, but
  withhold entire affected records and references in ordinary responses. Do not
  resurrect a suppressed parent or sibling when a visible leaf is excluded.
  Unknown, malformed, cyclic or incomplete mandatory lineage should block
  publication or fail closed rather than silently expose a derived record.
  Record dependency edges on each accepted publication and migrate existing
  typed records from validated envelopes. A declared graph cannot discover
  paraphrases or arbitrary text copied into unrelated notes, handbooks, or
  external caches; a withdrawal guarantee must explicitly limit itself to
  scoped identities and tracked dependencies. Unverified imports cannot be
  treated as isolated originals merely to bypass that guarantee.

## Implementation order and interlocks

1. Define immutable policy context, operator receipts and authority enrollment/
   recovery in a separate design/schema PR; exercise crash/replay and cross-space
   binding first. Require explicit maintenance and reversible private backup
   for migration. Audit new and existing scope/identity semantics in the
   in-progress portability changes before selecting schema and manifest
   fields. No per-item endpoint goes live at this stage.
2. Add authoritative dependency indexing and backward-compatible validation
   to typed writes and supported fact/provenance stores, then backfill only
   from complete validated declared links. Version and bound dependency
   traversal; no provider is needed. Freeze ordinary disclosure on an
   uncompleted backfill. A retry must never create a new active ID for a
   withdrawn delivery.
3. Apply one mandatory, current withdrawal policy at the gate to all team
   content-reading paths, independent of historical effective time. Intersect
   eligible event candidates with the visibility/closure predicate before
   KNN, FTS, entity evidence and relevance floor/limit; exclude facts with
   withheld support and prevent revision metadata leaking hidden IDs.
   Alter the resolver's suppression semantics deliberately so that hiding a
   leaf does not resurrect family members. Exact scoped evidence, ordinary
   getters, response citations and artifact resolution must use the same
   policy, not a client-side second filter. Team HTTP, SDK, MCP, Slack output,
   future portable import/export and any direct team reader require coverage;
   existing private operator audit and maintenance are separate authorities.
   The team database must not offer a personal memory surface that bypasses
   the policy. Handbooks are external immutable source snapshots; do not
   promise item withdrawal for a Git document until its own supported identity
   and visibility contract exists.
4. Prevent generation races across ranking, provider reranking/embedding,
   write admission, artifact materialization and response. Internal exact
   delivery reconciliation and source validation require a distinct trusted
   path; a retry must not disclose content or republish a withdrawn closure.
   Use the same policy generation through each operation and an explicit
   serialization/fencing protocol with the offline operator. A new request
   after a committed withdrawal must see the new generation. Quiesce prior
   requests before acknowledging the stronger stop-disclosure boundary; if
   that cannot be proved, stop service during withdrawal and keep it closed
   until the new authority is verified. Merely checking a version before
   JSON serialization leaves a race. No mechanism can retract material
   already sent to a caller or model.
5. Make offline restore require the retained current authoritative withdrawal
   generation. Restored data might lack an affected event today and contain it
   tomorrow, so keep its binding and exclusion, including indexed dependencies
   rebuilt for the old snapshot. Reject lost or mismatched authority; restart
   and repeat ordinary read tests before resuming. The restored content must
   never replace or roll back disclosure policy. Audit and benchmark a realistic
   bound for large graphs and ranking under exclusions before release.

Implement as coordinated, separately reviewable changes, with the final integrated
acceptance gate spanning all five. A response-only filter is an unacceptable
intermediate release: the rank/floor/model might already have seen text and
dependent source records can still expose it. Core transactions, migration,
revision eligibility, operator authority and snapshot recovery are involved;
splitting them into independent released features would leave inconsistent
behavior. This record deliberately introduces no withdrawal API.

## Release acceptance (synthetic SQLite plus public permitted corpus where useful)

1. Prove original bytes remain unmodified in private storage; ordinary current
   recall, historical recall at pre-withdrawal cutoff and exact evidence for
   withdrawn IDs all omit content and references. Lexical/vector/hybrid,
   relevance-floor and reranker paths exclude before candidate limits;
   unaffected eligible matches still fill requested slots. Check the same
   results through HTTP, SDK/MCP and any Slack bridge without live service.
2. Include multiple corrections, siblings, a stale summary, two levels of typed
   derivation, a supported fact and unrelated same-space and foreign records.
   After withdrawal, no family resurrection or derived citation/text; unrelated
   IDs and contents remain bit-for-bit and ranking equals the eligible
   counterfactual. An unavailable/unsupported lineage is explicit and
   conservative. No false claim to discover undeclared copying.
3. Validate malformed/foreign IDs and request receipt replay, ordinary token
   denial, offline operator authorized preview/commit, storage permission,
   process restart, stale/unknown authority, and isolated crash points. Check
   memory text never grants authority. An old receipt cannot reopen access;
   migration failure does not permit ordinary reads.
4. Use an older matching snapshot of synthetic data, retain authoritative
   current withdrawal ledger, restore and restart, then verify every ordinary
   read and candidate-ranking path again. Refuse if ledger authority is
   missing, stale or from a different incarnation. Verify unaffected old IDs
   remain intact. Restore an unrelated space without changing its policy.
5. Exercise an overlapping recall/provider call and failed/retried publication
   while a reviewed withdrawal is prepared; require documented quiescence or
   fence completion before operator acknowledgment. A bounded fail-closed
   mode must not leak source text through logs, errors or model inputs.
   Use ordinary synthetic fixtures, no live provider credentials or private data.

Related contracts: [Team component boundary](team-memory-component-boundary.md),
[Prepared store / erasure generation](0010-prepared-store-erasure-generation.md),
[Fact key and forget](0001-fact-key-and-forget-reach.md),
[Import preview](import-preview.md). This design does not modify any existing
memory behavior or introduce destructive operations.

## Internal foundation (staged; no disclosure claim)

`morgan_brain/team_withdrawal.py` is an isolated operator-private SQLite
authority prototype. Explicit enrollment requires an independently selected
genesis bound to deployment and space incarnation; opening an existing authority
never initializes absent state. An exact reviewed receipt binds the opaque
record id and preview digest. Each append verifies the complete scoped chain
inside the write transaction and returns a **prospective** checkpoint. An
ordinary verification requires the exact current generation and hash supplied
from independently retained state, which this module neither stores nor reads.
It does not establish operator identity, source existence or preview contents.

An operator caller must independently retain the expected decision intent
before writing and the new checkpoint before acknowledging or permitting reads.
A crash after commit but before acknowledgement leaves ordinary verification
against the old anchor refused. Only exact replay of the last decision and its
exact predecessor can reconcile that uncertain append; a different receipt,
different decision or older predecessor refuses. Recovery returns the same
prospective anchor, not permission to disclose anything. If intent or independent
state is absent, review and recover under the separate trusted operator contract
instead of enrolling afresh. The entire chain is verified on every operation;
evaluate its bounded performance before any serving integration.

Synthetic tests cover exact replay, lost acknowledgement, scope/anchor
mismatch, old authority restore, missing file, malformed receipt, a foreign
SQLite database, and unchanged unrelated original content bytes. The prototype
is not wired to the CLI, HTTP, model, storage or retrieval. The dependency
backfill, pre-ranking gate, fact/lineage suppression, operator orchestration,
independent anchor persistence, write/read fencing and restore interlocks remain
mandatory, unimplemented release gates. No deletion or erasure occurs.

### Declared dependency foundation (staged)

`morgan_brain/team_withdrawal_graph.py` implements a pure bounded preview over
an explicitly supplied complete scoped inventory of existing raw `Memory`
events and `TemporalFact` rows. It uses the existing typed artifact schema to
read source IDs, explicit event revision parents/roots, and persisted fact
support and supersession links. For each withdrawal root, it conservatively
includes the complete revision family, linked fact versions and declared
transitive dependants, recursively including each affected family's members.
It rejects ambiguous identities, inconsistent family roots, missing or wrong
kind references, cycles, malformed typed declarations, projected/truncated
event metadata, unsupported facts without known intrinsic attribution, foreign
scope, mismatched counts and inventory bounds (50,000 rows / 300,000 links).
It never scans untyped prose for copied information or reconstructs history.

The deterministic preview hash binds the sorted declared graph, deployment,
immutable space incarnation, project, and exact requested/affected IDs.
It is a private declaration digest, not a full content digest or an assertion
that the inventory is complete or current. A future trusted storage adapter
must provide the raw inventory and independent counts from a coherent
operator-verified snapshot; the recorded identity and generation must be
fenced against concurrent writes/restores. Episodic support fields that are
not actually persisted are not silently treated as trustworthy lineage.
The helper cannot infer unknown edges from missing inventory rows; its caller
must establish completeness. Tests run against a synthetic persisted SQLite
history and fact, a bounded large synthetic declaration graph and invalid
inputs; no source bytes, indexes, records or ordinary recall are modified.
There is no migration/backfill, authorization or disclosure policy integration
yet. The complete serving and restore gates above remain open.

### Coherent source inventory preview (staged)

`morgan_brain/team_withdrawal_inventory.py::inspect_policy` joins the two
internal foundations for a **private metadata-only preview**. The caller
supplies the independently retained scoped authority anchor. The adapter
verifies it before consulting content storage and after reading the source
snapshot; invalid proposed IDs are rejected ahead of content reads. It opens
only an existing recorded active team incarnation, without reconstructing a
missing registry or creating a database. Both registry binding and the actual
database's identity inside its SQLite read transaction are checked against the
anchor. It requires the current fully migrated source schema and the actual
persisted revision and fact support columns; missing/future/incomplete state
does not silently default. It reads total and scoped counts and raw event/fact
rows from one SQLite snapshot via existing store readers, includes inactive and
superseded records, and refuses foreign rows, unknown required links or a
database over the conservative 64 MiB preview budget / 50,000 record bound.
It returns only the anchor, counts, selected and affected IDs and declaration
hashes; not source text or model output. Empty authority is explicit and still
validates the inventory. A retained item absent from an older snapshot fails
the preview closed rather than discarding its withdrawal.

Real synthetic SQLite tests establish coherent counts after a concurrent new
write (one consistent older snapshot, later preview observes the new row),
stale/changed authority refusal, unrecognized scope/registry/schema and size
refusal, original source file bytes unchanged, and older matching content
restore missing a retained item refused. Tests disable any provider work during
preview. The adapter neither proves that a preview remains current after it
returns nor effects restore or authorization. SQLite read-only mode does not
change source records; its normal WAL sidecar behavior remains as documented.

The operator workflow, independently durable latest-anchor retention, source
inventory enrollment/backfill and recovery, a production-scale streaming
adapter, pre-ranking visibility and family/fact/lineage enforcement throughout
all serving surfaces, provider dispatch and operation fencing, and restore
interlocks remain unresolved. No ordinary recall/evidence, raw retry, artifact
resolution, publication, command, model dispatch or live restore calls this
adapter. A preview hash must not be used as a disclosure permit, even if all
its tests pass. Older policy-retained content snapshots that lack required
withdrawal identities deliberately block this preliminary preview; an eventual
recovery implementation needs a retained dependency/identity ledger and
reviewed reconciliation before serving. No partial response filter is enabled.

### Private fenced exact-read experiment (staged)

`WithdrawalAuthority.hold` serializes one short trusted local operation with
other authority appends using SQLite's write transaction and the independently
retained anchor. The operation cannot reenter append/hold on the same object;
its entry and exit both verify the scoped chain. No provider or real asynchronous
I/O is permitted inside the authority lock. The new internal
`team_withdrawal_fence.local_exact_read` takes a bounded exact-ID request from a
local trusted caller, not an agent token or public HTTP route. It holds that
authority fence, reads and validates the complete source inventory and declared
closure in one read-only SQLite snapshot, refuses a request if any selected
record is missing or withheld (same refusal for both), and only then invokes
the existing evidence-only MemoryGate and ScopedEvidenceReader on that same
snapshot. It checks result cross-references before returning. This is a private
all-or-nothing exact read, not a filtered ordinary response, and it does not
return a partial set in a mixed allowed/withheld request.

The experiment detects an overlapping source commit through the connection's
`PRAGMA data_version` before/after the read transaction and detects the
current real restore implementation's same-directory file replacement through
the source inode and verified scope after the read. Current
`snapshot.restore` replaces the database file and does not maintain an
independent monotonically increasing restore generation; the restored content
DB can carry an older erasure generation. Neither a read transaction nor a
connection-local change counter establishes a durable restore epoch. An
ordinary writer or restore not bound to the authority can still begin after
the final source check. This local experiment cannot fence future changes or
external response serialization. The authority lock is not a serving lease and
the result must never be treated as one. To acknowledge a real withdrawal,
coordinate all serving and restore processes with a shared admission/operation
fence (or stop/quiesce them until an independently verified policy is installed).
The ordinary team service deliberately does not call this experiment.

Executable synthetic evidence: current and historical withdrawn source, revision
and declared derivative/fact IDs and mixed requests refuse before the existing
exact reader materializes results; allowed unrelated evidence remains readable;
stale authority refuses before source path access. Reentrant and separate
authority writer attempts refuse while held, then an append succeeds after
release. A normal synthetic source commit and the actual
`snapshot.restore` to a matching older SQLite copy during a local read both
cause it to refuse rather than return materialized content. No provider is
called, no production note is read, and no deletion or normal behavior change
is introduced.

#### Integration acceptance matrix (not enabled)

| Live call path | What remains mandatory before enabling |
| --- | --- |
| Team HTTP `_TeamRoutes.handle` and `TeamMemory.evidence`; SDK/MCP exact reads and CLI | Authenticate the caller and current grant, bind the policy scope, and integrate the same gate-level pre-materialization decision with a shared response/fencing protocol. Ordinary exact evidence currently returns inactive versions. Private experiment alone does not guard those routes. |
| `TeamMemory.recall`, `_recall_notes`, `MemoryModule._recall_once`, `RevisionResolver.ranked_candidates` | Intersect complete affected closure before FTS/KNN/entity/floor/limits, preserve suppression of old family members and filter facts with affected support, then fence model reranking and final response. Do not pass withdrawn text into provider inputs. |
| `TeamMemory.remember`, `_delivered`, `MemoryGate.store`, `MemoryModule` prepared-store/evidence basis | Separate exact internal retry reconciliation from caller disclosure; reject affected revision parents/declared sources before embeddings or writes; atomically bind closure, dependency index, grant and authority through publication/receipt. Do not let an exact retry or restore recreate active content. |
| `TeamArtifact.resolve_artifact`, MCP artifact inspection, Slack output/export and future transfer | Use a single authorized source observation, not separate uncoordinated exact reads; withhold declared transitive descendants and references, and ensure no stale or already materialized content crosses the response/transport boundary. Previously disclosed copies and undeclared prose remain outside the guarantee. |
| Fact support, consolidation and personal-memory entrypoints against team DB | Guard exact facts, supported facts, history/promotion and direct getters across the same team policy, or prohibit unsupported surfaces before data access. The team's separate database identity alone does not make personal/uncoordinated access safe. |
| `team_operator.restore` / `snapshot.restore`, deployment reload, creation and retirement | Require independently retained current withdrawal authority and complete recovery of known identity/dependency exclusions; use a durable independent generation/fence, reject old/lost authority, prevent live restore races and re-run admission before resuming. Current content-only snapshot restore and ordinary operator commands do not implement this. |

This stages a tested local exact-evidence boundary, not an integrated feature.
No serving configuration is exposed; the release remains blocked by the full
matrix above and the independent enrollment/retention, migration/backfill,
performance and complete cross-surface acceptance gates.


### Private authenticated exact-only ASGI experiment

The separate internal `surfaces.team_private_exact.build_private_exact_app` is
not the ordinary team service factory or a CLI/configuration option. A trusted local
operator supplies a complete map of every configured space to an independent
operator-private authority file outside the content directory and a separately
retained expected scoped anchor. It has no enrollment/recovery fallback. Each
request opens the authority anew, checks the ordinary token and read grant first,
and uses the current anchored private exact fence. Missing, foreign, withdrawn,
stale-authority, or incomplete evidence all receive a generic unavailability
response; a mixed selection never returns a partial payload.

The only registered route is exact evidence. Ranked recall, publication, handbook,
catalog, and all other routes are absent: this mode must not call any provider,
write content, or serve an accidental alternate disclosure route. The existing
ordinary team app remains unchanged. Response bytes are constructed synchronously
inside the authority and source read fences, and the source file and
connection-local data version are checked again before admission. No transport
I/O is awaited under those transactions. This improves the private read boundary,
but is **not** a delivery lease; an admitted response could reach a client later.

Synthetic two-space ASGI/SQLite regression exercises ordinary token/read-grant
denial, exact original bytes from unrelated allowed records, withheld originals and
declared derivatives, mixed/current/historical reads, missing and stale authority,
absent write/recall routes, and quiescent restore of an actual older content backup
without resetting authority. It verifies that those withheld IDs stay unavailable
and the independent space remains readable.

This prototype is deliberately not wire-enabled by the supported server. The
operator must stop and drain all serving processes before authority changes,
writes or restores, and must not run the legacy app against the protected
deployment simultaneously. Shared admission/transport lease, operator enrollment
and independently acknowledged authority retention, online restore/publication
fences, ranked filtering, ordinary client integration, and performance/large-space
validation remain release blockers. External copies are not recalled.
