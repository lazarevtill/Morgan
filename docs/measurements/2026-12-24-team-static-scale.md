# Static team-identity capacity, 24 December 2026

Implementation basis: main `f47bb73b2281cdc2e5527f89d4f9427a12d9c1fe`
plus the roster/config change in this PR. Disposable synthetic identities and
SQLite storage only, local cloud AMD EPYC, Python 3.12. No private dataset,
external model, identity provider or shared account.

## Measured

The integration test expands an already populated instance to 10,000 distinct
static credentials, 2,048 configured spaces and 249,928 grant applications:
9,997 members × 25 inherited grants, plus three direct grants. It verifies
every inherited member's authorized catalog over ASGI HTTP (9,997 requests).
The process is rebuilt over the same database after rotation and revocation.

| Measurement | Result |
| --- | ---: |
| Reload, large roster | 732 ms |
| All 9,997 inherited catalog calls, elapsed | 1,376 ms |
| Fresh configuration/service instance | 678 ms |
| Whole single-test pytest process peak RSS | 220,900 KiB |
| Actual CLI service subprocess startup, separate run | 1,047 ms |
| Generated configuration file | 938,264 bytes |
| Reference full credential scan, median / p95 | 515.70 / 599.64 µs |
| Indexed principal lookup, median / p95 | 2.77 / 4.15 µs |

The last two measurements used 1,000 existing fixture credentials against the
same roster and checked identity/grant parity for every lookup. This is the
original per-credential comparison loop versus the new lookup, not an HTTP
load test. The integration suite includes the reference parity test.

The RSS is process high-water including test Python data, application and
temporary database overhead; not per-agent allocation. These timings are
single-run observations, not a throughput or tail-latency SLA.

## Invariants exercised

- A pre-existing note and its correction retain exact identity, text, active
  and inactive evidence, after the large reload, invalid reloads, credential
  rotation, revocation and reopening the same storage.
- A duplicate key, an inherited-grant expansion above the budget and an
  oversized configuration are each refused. The existing ledger is unchanged.
- Read/write separation and denied scope are enforced; a removed or rotated
  credential receives 401. A request body above the existing 64 KiB boundary
  still receives 413.
- A separate test starts the actual CLI/HTTP process with the large static
  configuration and 10,000 credential environment variables, writes a note,
  stops it, starts a new process over the same database and reads the same note
  ID and text. Credentials are random fixtures and are not persisted in reports.

A separate real CLI/SIGHUP regression removes a reader in a replacement that
also adds an identity whose credential was not in the process environment.
Reload is refused, the reader remains active, and the new identity cannot
authenticate. A valid removal-only reload denies the old reader, and rotation
to a key already present at process start denies the superseded credential;
the note's original ID and text remain readable by the authorized observer.
An ASGI test checks generation/attempt acknowledgements for a refused then
successful update and confirms fixture credentials are absent from the logs.
These expose the previous-policy behavior explicitly rather than attempting
partial permission updates.

A further real process test exercises the optional independent deny file.
An identity with read/write access creates two revision-related notes. The
operator denies it while an unrelated roster addition cannot validate; the
roster stays unchanged but the identity is denied on every HTTP route.
Exact evidence JSON for both notes is preserved, including after a process
restart with the retained deny file, and a changed key on the same revoked
slug remains denied. A newly reviewed slug with its own key can receive
explicit grants. During malformed/missing/reduced revocation state the service
refuses all new authentication and recovers only with the acknowledged
tombstones retained. A separate startup test covers missing, malformed
version/entries, duplicate keys and unknown schema keys without creating
storage. This supports local operator revocation, not fresh-policy proof
against restart rollback or an IdP-backed enterprise identity lifecycle.

These tests do not provision databases for every configured space; database
creation remains lazy. No destructive migration or external identity integration
is implied. A real enterprise rollout still requires a workload/load profile,
credential provisioning, rotation, and a storage/backup deployment review.

## Reproduce

From the repository root in Morgan's development environment:

```sh
python -m pytest -q -s tests/integration/test_team_enterprise_config.py
python -m pytest -q tests/unit/memory/test_snapshot.py \
  tests/integration/test_forget_snapshots_first.py
```
