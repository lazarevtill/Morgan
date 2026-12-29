# Team withdrawal admission: observed negative control and next gate

**Status: research evidence only. Protected serving remains unavailable.**
The [authority acceptance](team-withdrawal-authority-acceptance.md) requires an
independently retained policy and a stop/drain/restore interlock before serving.
The [source-bound journal experiment](team-source-bound-journal.md) reserves
ordinary SQLite writers while checking a reviewed intent. It does not close
admission or control delivery. This record tests that remaining gap on the actual
existing team service; it does not make the observed disclosure a desired behavior.

## Reproduced observation

Code basis: main `a8d68f9d6d9ee01763bda84f92f5e01ace707800`, tree
`989a532144a2ea05a2193715279b32e0ca256de2`, plus the opt-in example only.
Python 3.12.16 / SQLite 3.55.0, Linux local test environment. Two independent
synthetic agent identities use actual `TeamMemoryClient` and fresh loopback
service subprocesses. Writer has read/write in platform; reader has read in
platform and read/write in other. These are static agent credentials, not
verified human identities or a production identity provider.

The synthetic source has one declared derivative and one later revision. A third
unrelated platform note and a separately stored other-space note are positive
controls. A real operator backup predates the correction. In a stopped service,
the actual source-bound preview selects the closure of three affected IDs;
prepare, append and exact prepared-receipt replay succeed. Independently retained
checkpoint `verify` refuses while pending. The negative control deliberately
starts the legacy service in this unsupported state, then stops it before
advancing and acknowledging the synthetic exact committed receipt. The process
runs again with the completed receipt, then the offline operator restores the
same-incarnation older content copy. Journal/checkpoint verification still
reports generation 1. All directories and credentials are disposable; separate
local directories do **not** prove physically independent retention.

Two clients yielded the same per-client observations. `+` is returned, `−` is
not returned. Exact and recall triplets are selected / derivative / correction.
History is the historical selected ID. The three API calls returned HTTP 200
in each phase.

| Phase | Exact | Current recall | History | Platform control |
| --- | --- | --- | --- | --- |
| Before journal | + / + / + | − / + / + | + | + |
| Committed, retained pending | + / + / + | − / + / + | + | + |
| Retained acknowledged | + / + / + | − / + / + | + | + |
| After older content restore | + / + / − | + / + / − | + | + |

The other-space control returned for its authorized client (200) and the writer's
request remained denied (403) in all four phases. The actual restore changes
platform note count from four to three. Historical exact/source and current
retrieval are distinct, as the old corrected source is absent from current
recall before restore and returns after restore. No actual record-disclosure
filter or protected restore check is wired to the private receipt.

A second, separate disposable ASGI probe pauses `http.response.start` for an
exact evidence request using two synthetic agent identities. It observes the
response already being constructed; while paused it deliberately runs the
unsupported overlap of exact source-bound prepare and journal append. The
retained checkpoint refuses verification because the operation is pending.
Releasing the pause nevertheless produces HTTP 200 containing the selected ID.
This is an observable in-process ASGI send boundary, not a network delivery,
provider, multi-worker or real service quiescence test. It demonstrates why a
source writer lock alone is not a response-delivery fence. Do not reproduce
this overlap on an actual service.

```sh
python -m pytest -q -s -p no:cacheprovider \
  examples/team-memory/withdrawal_admission_negative_probe.py
```

Run from a development checkout with the pinned source and installed test
runtime, using only the temporary fixtures created by pytest. Disable external
HTTP proxies for local loopback (do not change machine configuration). No model
or external endpoint is configured. The example is outside normal testpaths
and prints status/boolean observations, not actual IDs, text, tokens, paths or
source hashes. It validates the synthetic setup, baseline controls and actual
receipt operations, but does not assert disclosure after the pending/ack/restore
phases or after releasing the ASGI response. A later secure implementation may
refuse service or suppress records; compare its recorded outcomes to the
positive acceptance below, not to these negative observations.

Original measured repeat: 2 probes passed in 3.03 s. The fixture-lifecycle-only
refactor at `bee6019fc01f4d9d60984926584e948e2b095ca3` (published as
`b257a57c748b2b00d91b8716da99e10b062a1941`) independently reproduced the same
normalized receipt; the local repeat passed 2 probes in 3.41 s. The actual two
observation records from that repeat are preserved in
[the measurement receipt](../measurements/2026-12-29-withdrawal-admission-negative-control.jsonl).
Only constant classification labels, integer counts/statuses and booleans are
present. The file is sorted compact JSON one record per line with terminal
newline, SHA-256 `84b8c4839460b86ba9be2be36d209f810ae675cc394c51a1b27ab0e23187278a`.
No timing or result is a production capacity or security guarantee.

## Next implementation gate: independent authority before protected admission

The existing retained JSON registry checks owner UID, private regular files,
nonblocking lock, atomic replace and fsync. Its absence or an unexpected scope
must refuse. It cannot prove that another provisioned registry or a joint
content/journal/registry restore is not an older world. Presently the operator
and content storage checks also trust the local filesystem owner. Merely
renaming the private paths, adding a process flag, or requiring a caller-provided
anchor does not establish an independent authority or an operator boundary.

Choose and document a real retention profile before writing serving integration.
For the first offline-only qualification, prefer an existing independently
administered retention domain with durable compare-and-swap, explicit enrolled
scope identity and separate restore credentials. It must remain available for
read verification while the ordinary service cannot provision, overwrite,
rollback or enroll its authority. If the existing POSIX primitive is retained,
prove the actual chosen filesystem's lock, flush, atomically replaced metadata
and ownership behavior under the intended access model. Otherwise design an
operator-controlled CAS interface in the already approved trust domain; do not
pretend a copied JSON file or an unqualified network mount is sufficient. Neither
profile, physical independence nor operator identity has been selected or
provisioned by this research. No external service, token, mount or privilege
change is requested or performed.

Before building a protected service mode, record the accepted deployment and
immutable space enrollment in that domain. Provision only a new scope under
reviewed operator authority; missing state and retired incarnations refuse
across restart or restore, not silently re-enroll. Keep admission state there
as well as the checkpoint; initial, missing, corrupt, pending, failed drain or
unknown verification state must be closed. A successful exact receipt verifies
an operation outcome, not permission to reopen.

The admission design must identify the ordinary service supervisor, all worker
processes and all callers using the protected store. The first qualification
uses cooperative stop-and-drain, disables automatic restart while closed, and
proves zero in-flight retrieval, writer, provider and response-delivery work.
The ASGI route boundary is `_TeamRoutes.handle` in
[`team_memory.py`](../../morgan_brain/surfaces/team_memory.py), which currently
checks static grants then calls `_team_operation`. Opening a single route or
checking the generation immediately before response construction is insufficient.
A later live protocol needs operation leases held through terminal response
send or confirmed cancellation, atomically fenced by operator closure; do not
release admission on an elapsed timer or a final generation check. Cover each
worker and publication/provider handoff. If external delivery cannot be fenced,
retain offline-only semantics and refuse acknowledgement unless drained.

The offline operator restore in
[`team_operator.py`](../../morgan_brain/surfaces/team_operator.py) currently checks
content ledger identity and calls snapshot restore. A protected restore must
require independently recorded closed/drained admission, preserve authority in
its separate domain, and validate the restored incarnation and dependency/index
identity before any reopen. Never drop excluded IDs because an older source
lacks them. An ordinary unprotected restore must not be allowed to bypass the
protected path. This needs an explicit supervisor and storage-permission design,
not a new caller-supplied flag alone. A compromised administrator who can restore
all domains, replace the verifier or bypass admission remains out of scope.

## Positive acceptance before protected serving

Reuse the two-client/two-space fixture with a selected source, correction family,
declared dependent and unrelated controls. Add a supported fact and transitive
second-level derivative, plus multiple decisions; compare surviving ranking to
an eligible-only counterfactual. Test real selected retention and restart logic,
not a fake signed flag. Require the following as independent gates:

- **Closed/pending/missing/foreign/stale authority, startup/restart:** no protected
  retrieval, writes, provider input, export or response content until independent
  verification and admission.
- **Paused request before retrieval and before ASGI response send:** close/drain
  cannot complete with the old operation still active; if canceled, no selected
  bytes delivered.
- **Actual reviewed withdrawal under closed/drained admission:** commit full
  scoped closure and verify actual journal plus independently retained checkpoint;
  no automatic reopen or duplicate receipt.
- **Reopen after accepted current policy:** authorized unrelated controls survive;
  exact, historical, candidate ranking, fact selection and provider receive zero
  affected identities before limits. Foreign scope stays denied.
- **Content-only restore and restart:** retain all decisions and current enrollment;
  original source and derivative remain excluded even if restored, absent affected
  IDs remain withdrawn; ordinary unrelated data survives.
- **One-domain rollback, lost or retired enrollment, unauthorized writer/restore:**
  refusal without creating new authority, silently enrolling, deleting private
  originals or opening service.

Add direct tests through all actual service/SDK/MCP/CLI/Slack/artifact and
publication paths after the protected mode meets these gates. Existing private
source/checkpoint/journal objects remain operator experiments; no serving-path
behavior or permissions changed by this evidence artifact.
