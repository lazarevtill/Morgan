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

These tests do not provision databases for every configured space; database
creation remains lazy. No destructive migration or external identity integration
is implied. A real enterprise rollout still requires a workload/load profile,
credential provisioning, rotation, and a storage/backup deployment review.

## Reproduce

From the repository root in Morgan's development environment:

```sh
python -m pytest -q -s tests/integration/test_team_enterprise_config.py
/usr/bin/time -v python -m pytest -q \
  tests/integration/test_team_enterprise_config.py \
  -k test_enterprise_roster_reload_preserves_authorization_and_evidence
python -m pytest -q tests/unit/memory/test_snapshot.py \
  tests/integration/test_forget_snapshots_first.py
```

The first command prints every figure in the table except peak RSS, which the second
reports as "Maximum resident set size" (GNU time). The exact commands behind the original
RSS, p95 and file-size figures were not recorded; the test has printed the last two
since the pull requests were combined.

The grant budget was 250,000 applications when this was measured. It was then raised to
600,000, because files valid under the earlier 64 KiB limit could exceed it by repeating
the same grants in several teams. The timings above were not repeated at that size.
