# Team withdrawal: authority and recovery acceptance

**Status: proposed design, not enforced.** Keep the ordinary service unchanged.
A withdrawal decision must survive content restore and must not depend on a
client remembering the latest policy. Do not release a decision store or a
private exact-only reader as a withdrawal feature. First prove the independent
authority and recovery protocol, then enable disclosure policy only after every
serving, write and restore path passes the integrated acceptance gate.

## Existing boundary

Main at `5a3a0cbd53ec96ba0cc7e44a3a66412cdd872a2a` has
[correction-history tests](team-correction-history.md) and a
[private declared-dependency audit](team-declared-dependency-audit.md).
Neither is withdrawal. Corrections retain original versions; an older
matching content snapshot can restore earlier data. The diagnostic returns
private declaration metadata, not a disclosure permit. Existing independent
space grants do not withdraw individual records.

The draft [PR #150](https://github.com/lazarevtill/Morgan/pull/150), exact head
`e04d5fbbd0cde327d52fa229cfb85fd6be4e290c`, stages an authority SQLite journal,
a local exact-read experiment and a separate authenticated exact-only ASGI app.
Those components are not in this baseline. The draft requires its caller to
retain the current checkpoint independently. The legacy service and normal
restore do not consult that journal. Do not run the two services concurrently
against the same protected deployment.

## Trust and lifecycle

- An independently authorized operator controls enrollment, reviewed intent,
  authority retention and service admission. Agent grants, remembered text,
  selected record IDs and model outputs confer no operator authority.
- Bind an enrollment to a deployment and an immutable space incarnation. Keep
  the enrollment and retirement ledger independent of content backups;
  creation of a new incarnation requires a new explicit enrollment. Never
  re-enroll an existing or retired incarnation because its journal is missing.
  An absent or inconsistent enrollment is an unavailable policy, not an empty
  one. Protect the authority directory and retained checkpoint separately from
  ordinary agents and content restore privileges.
- Define a trusted monotonic checkpoint store outside the rollback domain of
  content and the authority journal. It must atomically compare the prior
  generation and retain the next generation and chain digest, and detect a
  missing, foreign or older copy. A second file on the same restored volume is
  not independent retention. Select and document the actual retention mechanism,
  permissions, durability and recovery procedure before implementation. The
  guarantee cannot cover an administrator who can roll back every trusted copy,
  replace the verifier or bypass service admission.
- Keep original bytes privately; do not confuse withdrawal with erasure, legal
  retention or reclaiming disclosed copies. Cover supported record identities,
  revision families, fact support and declared transitive derivatives, not
  arbitrary copied prose, handbooks or external client/provider caches.

## Durable operation and recovery

The first implementation must use a quiescent, offline operator operation.
Stop and drain all serving and publishing processes, including provider work
and response delivery, and verify admission remains closed across restart.
If quiescence cannot be proved, do not acknowledge withdrawal. A preview must
name the exact complete source observation and authority generation. Recheck
its identities, declaration digest and affected closure before committing.
Separately bind and verify an exact content observation digest over the reviewed
source snapshot: the current declaration digest covers relationship metadata,
not exact content bytes, and is insufficient to detect content-only changes.
Bind the reviewed receipt to both digests, scope, predecessor and intent.

```mermaid
flowchart TD
    A[Close admission and drain] --> B[Verify enrollment and current checkpoint]
    B --> C[Review exact intent and source observation]
    C --> D[Durably retain pending intent]
    D --> E[Commit authority append]
    E --> F[Independently retain next checkpoint]
    F --> G[Verify journal and checkpoint]
    G --> H[Record acknowledgement]
    H --> I[Revalidate protected service admission]
```

Each step must have a tested durability boundary. Persist and flush reviewed
intent before appending. Commit the authority transaction with the specified
SQLite durability mode; flush new filesystem entries and directory updates
where required. Advance the independently retained checkpoint with a
compare-and-swap on the old value, then reread both stores. Record durable
acknowledgement only after they agree. Acknowledgement is not service
admission: the complete enabled policy and source/index identity must also
pass verification before any serving process resumes.

| Crash or mismatch | Recovery decision (admission remains closed) |
| --- | --- |
| Before durable intent | Do not infer an operation; require a new review. |
| Intent retained, append absent | Verify exact prior checkpoint and still-current preview; otherwise require operator reconciliation. |
| Append committed, checkpoint old | Reconcile only the exact pending intent and immediately preceding anchor; retain the already committed next checkpoint, not another append. |
| Checkpoint advanced, acknowledgement absent | Verify exact journal and retained receipt; record the same acknowledgement without repeating the decision. |
| Missing, inconsistent or rolled-back authority, intent, enrollment or checkpoint | Refuse; recover current independent records. Never enroll afresh or infer no withdrawals. |

The receipt ID plus exact intent is an idempotence key. Reusing it with changed
scope, predecessor, selected record, preview or operation must refuse. An older
receipt does not authorize another append or any disclosure. A past completed
receipt can reconcile its own outcome but must not roll back the current
checkpoint. Keep persisted receipts free of source text and model output.

## Bounded admission and restore

Before parsing an existing authority, validate private regular files, parent
directory and scope; refuse unexpected sidecars, symlinks, FIFO and ambiguous
paths. Apply explicit physical-file and logical-page budgets before SQLite
identity or schema reads. Bound schema objects, columns, entry bytes, total
entries and traversal before materializing them; validate exact canonical
types, chain continuity and scope. No unbounded recovery scan or silent
truncation. The existing graph limits do not automatically bound the
authority journal. Measure and set authority limits separately before release.

Admission must fail closed when policy, dependency index, generation or scope
cannot be proved. Access must subtract the complete affected closure from
otherwise eligible records before FTS, KNN, entity retrieval, limits, floors,
fact selection and provider work. The exclusion set must cover all retained
withdrawal decisions: selected identities, their revision/supersession
families and transitive declared dependants. For example, if otherwise eligible
records are `{a, b, c, d}` and the affected closure is `{a, b, c}`, only `{d}`
may proceed to retrieval; the closure is never an allowlist. Do not resurrect
a parent when a leaf is withheld. Apply the
same policy to exact and historical evidence, ordinary getters, artifacts,
publication, retries, SDK/MCP/HTTP/CLI and any Slack/export path. Reconciliation
must not return withdrawn bytes or create a new active delivery.

A live serving fence requires a shared admission and operation protocol with
the authority operator, all workers and restore. A final generation check
before JSON serialization is not a delivery fence. Until that protocol is
proved, use only verified stop-and-drain, not a live withdrawal API. No claim
retracts material already delivered to a caller or provider.

For restore, close and drain admission first. Verify the current independently
retained policy, check the matching content incarnation, restore content only,
and revalidate current authority plus complete dependency identity and index.
A restored snapshot may lack a withdrawn ID; retain its exclusion in the
independent policy. Do not drop an affected identity or reopen admission until
the reconciliation is complete. A missing or older authority or a foreign
incarnation refuses; successful restore of content does not authorize serving.
The current offline restore replaces a content file and does not establish a
durable independent policy epoch.

## Evidence and next proof

On 29 December 2026, the unmodified draft authority module and its original
seven tests were materialized in a disposable development checkout of the
main baseline above. No actual team data, server, model, or external authority
was used. All seven original tests passed. Additional synthetic observations:

| Probe | Observed on draft |
| --- | --- |
| Current journal, stale retained anchor | Refused. |
| Older journal, current retained anchor | Refused. |
| Older journal and older anchor restored together | Accepted; independent retention is essential. |
| Missing journal, caller explicitly re-enrolls the same scope with genesis | Accepted; lifecycle admission must forbid this. |
| Malformed 1 MiB synthetic entry (1,064,960 logical SQLite bytes) | Refused after reading the row; no authority preflight byte/page bound. |

These observations qualify only the draft, not a production deployment or a
security claim against an independently protected current checkpoint.
For reproduction, use an isolated, installed development checkout with both
exact commits present. Inspect the draft paths
`morgan_brain/team_withdrawal.py` and `tests/unit/test_team_withdrawal.py`; run
the latter on the exact draft, with its own synthetic fixtures:

```sh
python -m pytest -q tests/unit/test_team_withdrawal.py
```

To repeat the additional observations in a temporary private directory, use
the draft's `genesis`, `enroll`, `append` and `verify` with a fictional scope
and two decisions. Save the journal after generation 1, append generation 2,
then compare each retained anchor against both journal copies. Remove the
temporary journal and enroll the same fictional scope again. In another
disposable journal insert a malformed synthetic 1 MiB entry using SQLite and
verify refusal. Do not perform these probes on actual authority or content
files.

Before an implementation can claim authority readiness, test every crash row
above in separate processes, same-incarnation re-enrollment refusal, stale and
foreign checkpoints, concurrent exact replay, replaced files, all input
budgets and restore with a later valid checkpoint. Require unchanged private
original bytes and no source content in errors. Before enabling serving, test
all read/write/provider/transport paths with current and historical requests,
corrections, multi-level declared derivatives and supported facts. Assert
that the affected records never reach candidate ranking or providers, and
that unrelated eligible records remain available; compare unaffected ranking
with its eligible-only counterfactual. A content-only change that leaves
the declaration digest unchanged must invalidate the reviewed observation.
Test old content
restore, restart, mixed allowed/withdrawn requests and concurrent admission;
an unavailable policy must disclose nothing. Until both stages pass, keep
withdrawal disabled and retain the current correction and diagnostic contracts.
