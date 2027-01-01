# Memory guarantees and reader boundaries

Morgan can serve scoped, attributed source records to an external agent independently of its native
model-backed answers. This document describes the implemented memory core. The
[reader capability contract](READER_CAPABILITY.md) describes the additional
semantic requirements. Passing storage tests or a tokenizer calibration does not establish them.

- **Owner and project.** Exact `evidence` reads require a named owner/project and bound IDs to that
  scope. Caller identities are attribution, not authentication. The surrounding client must
  authenticate.

- **Exact versus ranked reads.** `evidence` returns requested IDs and lifecycle metadata; `recall`
  ranks a scope. A retrieved record can be historical. Ranking does not make it the current answer
  or complete evidence.

- **Single-record `get`.** The gate checks the owner. `get` has no project argument. Check the
  returned project, or use exact project-scoped `evidence`.

- **Corrections.** Immutable whole-event revisions validate parent scope, source, actor, chronology
  and family; expose active/inactive/conflicted state. Do not merge clauses from a superseded whole
  note unless explicitly retained. The reader must interpret what the words mean.

- **Effective time.** Aware cutoffs and exact half-open fact intervals determine effective state.
  Source family reads use a snapshot. Effective time is not recorded time or proof of an external
  observation. Receiving a historical source is not current permission.

- **Provenance.** Source IDs and origin/author/scope labels survive outward reads. Strict answers
  reject invalid or unavailable support IDs. Membership and exact text are not semantic entailment,
  correct adjacent attribution or truthful prose.

- **Turn atomicity.** Two matching events and history entries commit under one write lock. Supplied
  evidence basis is re-read and compared before commit. Basis completeness is the caller's
  responsibility. Chat appends to sessions; it has no occupied-session freshness guard.

- **Chat sessions.** Each MCP session has its own `ask_morgan` transcript, on stdio and HTTP alike.
  `morgan ask` continues one CLI conversation per project. Stored memories are shared: another
  session's exchange can be recalled as attributed evidence, never as conversation history.

- **Chat prompts.** The system message is constant. Recalled records and earlier turns enter the
  prompt as untrusted JSON data with source, author, dates and support state. That separates data
  from instructions; it does not prove that a model will ignore text written as an instruction.

- **Forget.** Registered project stores are erased atomically; erasure generation invalidates
  prepared work. File cleanup reports blocked checkpoint conditions. CLI snapshots preserve an undo
  copy. Erasure cannot recall external exports, earlier model inputs or other backups.

- **Permissions and revocation.** An explicit correction/revocation is retained with its source and
  revision state. Morgan is not a natural-language permission engine. An active event is not an
  executable authorization token.

- **Strict generation.** Complete native input counts, output caps, identity/usage checks, stop
  reasons and unsupported tool returns are validated. This path cannot execute returned tools; it
  can still produce false claims of sending, booking or verification.

These guarantees depend on callers using `MemoryGate` and the corresponding complete-basis options.
They are not promises about clients that bypass the gate, omit a basis or ignore lifecycle labels.
No real-memory migration, deployment or experimental answer-quality admission follows from these
boundaries.

## Exact evidence contract

CLI `morgan evidence ID ... --project NAME --json` and MCP `evidence(ids=[...], project=NAME)`
return `version: "morgan.evidence.v1"`, `requested_ids`, `missing_ids` and `results` for the
configured owner and one project. Input accepts 1–32 IDs of at most 256 characters each;
duplicates are removed in request order. Unknown and out-of-scope IDs both appear in
`missing_ids`. Cross-project lookup is refused: after cross-project recall, fetch each project's
evidence separately. Recalled fact IDs retain their persisted identity.

Evidence opens an existing database read-only, without initialization, migrations, model
construction or embedding-width checks. A missing database is an error and is not created.
Legacy rows may have unknown metadata. Fact results include confidence, validity intervals
and `support_event_ids`; fetch those IDs in a subsequent bounded call. No support roots are
expanded automatically. Legacy facts can have no support IDs; missing support remains uncertainty.
Event `created_at` and `recorded_at` distinguish asserted time from ingestion time.

In plain text, `morgan evidence` shows the requested `effective_at` when supplied. Each fact
shows its available `valid_from`, `valid_to` and quoted `superseded_by` ID. A successor
can be scheduled for later. A support warning describes source eligibility at the query
time, independently of the fact interval. Use `--json` for the full record and source IDs.
See the [display checks](measurements/2026-12-31-evidence-display/README.md).

### Closed historical fact imports

A fact asserted with explicit start and end timestamps and an end no later than the
ingestion clock is a historical interval, not a replacement of today's fact. The store
requires a positive interval that does not overlap any effective fact for the same
owner/project, subject and predicate; half-open adjacent boundaries are allowed. A
disjoint interval is appended without changing existing validity or supersession links.
Overlapping or empty intervals, and an end in the past without a start, are refused
transactionally with `HistoricalIntervalConflict`, and existing source-protection refusals still
take precedence.
This does not reconcile previously overlapping historical rows, change open-ended backdated
writes, or partition current facts by author/scope.

### Future-ended fact assertions

SDK writers should submit a finite fact only when its end is later than its effective
start. For an omitted start the store may advance the captured write clock to a
predecessor's start under the write lock. If that leaves no positive interval, or if
an explicit start is at or after the end, the store raises `ValueError` before changing
the predecessor. Earlier source, support and scheduled-head checks retain precedence.
This rule applies to new assertions. Explicitly cancelling a future fact with
`close_fact` can still leave an empty interval. Existing rows are unchanged.
See the [duration and atomicity checks](measurements/2027-01-01-finite-validity/README.md).

### Fact source protection

An unknown or inferred fact cannot close a user statement selected as a predecessor, overlap
its validity interval, or replace an unclosed user statement under the same owner/project,
subject and predicate. This includes backdated inferences and future user intervals. Ended user
history permits a new inference starting at or after its end. This guard does not provide general
historical interval reconciliation or independent author/scope timelines; see
[the fact-key decision](decisions/0001-fact-key-and-forget-reach.md).

## Historical regression evidence

The following existing tests exercise real SQLite and deterministic providers, without LAN model
calls. On main base `4f6a0cf`, the eight selected files passed **158 tests** on Python 3.14.6 /
macOS arm64. The complete correctly isolated main suite also passed **1185 tests, 4 skipped**.
These are historical totals, not the current suite count. See the
[November reliability audit](measurements/2026-11-reliability-recheck.md) for later verification.
To run the selected contract checks from a checkout with development dependencies:

```sh
python -m pytest -q \
  tests/unit/memory/test_recall_effective_clock.py \
  tests/unit/memory/store/test_effective_fact_clock.py \
  tests/unit/memory/test_event_revisions.py \
  tests/unit/memory/test_durable_evidence.py \
  tests/unit/memory/test_forget_prepared_store.py \
  tests/unit/memory/test_forget_reaches_every_project_keyed_table.py \
  tests/integration/test_forget_atomicity.py \
  tests/unit/app/test_strict_context.py
```

The suite includes exact temporal boundaries, scope refusal, immutable source replay, concurrent
revision forks and snapshot reads, forgetting every registered table without deleting another scope,
rollback after partial failure, prepared-write invalidation, invalid-citation refusal, correction or
fact expiration during generation, and atomic turn persistence. These are behavioral regression
checks of bounded code contracts, not formal security proofs or tests of semantic reader quality.

Safe current use is an authenticated client's scoped source storage and evidence inspection, with
visible provenance/current-state labels and review of consequential conclusions. Autonomous native
continuation, interpretation of permissions, completeness of life/project outputs and
claims about external actions remain reader-dependent and must meet the separate capability
contract.
