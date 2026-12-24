# Static team-identity capacity, 24 December 2026

Implementation basis: main `f47bb73b2281cdc2e5527f89d4f9427a12d9c1fe`
plus the roster/config change in this PR. Disposable synthetic identities and
SQLite storage only, local cloud AMD EPYC, Python 3.12. No private dataset,
external model, identity provider or shared account.

## Historical measurements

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
single-run observations, not a throughput or tail-latency SLA. The table records
the earlier measurement run, not a claim that rerunning on any host yields
those exact values. The reproduction below now emits every corresponding metric.

### Reproduction check

A fresh Linux/Python 3.12 synthetic check of the same implementation with
the measurement-output changes below passed all three timed tests. It produced
reload 678.0 ms, catalog total 1,400.5 ms, fresh instance 580.1 ms,
CLI startup 774.3 ms, configuration 938,310 bytes, process peak 231,256 KiB,
reference scan median/p95 518.30/1,032.73 µs, and indexed lookup median/p95
3.19/65.02 µs. Configuration bytes can vary with the temporary storage path.
The higher p95s illustrate host/run variation; neither run establishes a
production latency bound.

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

### Dense legacy roster compatibility

The former reader allowed 64 KiB, 256 agents, 128 spaces and 128 teams, with
no grant application ceiling. A fixture of 44,470 bytes in the measured
scratch directory contains 256 agents × 128 spaces × eight repeated teams
(262,144 inherited applications, plus three direct entries). It started with
main `f47bb73b2281cdc2e5527f89d4f9427a12d9c1fe`, but the intermediate
`9bc2d96ebc065891ad7e17d921f6aff400e2137d` refused it. The compatibility
fix accepts the same file while retaining every prior grant; 32,768 distinct
agent/space pairs, with repeated applications still charged.

A disposable CLI/HTTP run writes two revision-related notes using the original
runtime, stops it, reads exact evidence JSON using the fixed runtime, stops
it, and reads the same JSON using the original runtime again. The reader
receives 128 spaces and is refused writes throughout. Measured process
start-to-ready: original 422.5 ms, fixed 356.0 ms, original rollback
356.0 ms (single warm-host run, synthetic data and keys, not a throughput
or environment-portability guarantee). No migration or original data
replacement occurred. Earlier software cannot use a larger roster or an
independent deny file and rollback must not revive revoked access.

The compatibility regression in `test_team_enterprise_config.py` reconstructs
the dense fixture, validates every inherited permission and denies an input
field claiming legacy admission, a mutated expanded shape, and an otherwise
identical >64 KiB file. For any former-valid team with m≤256, g≤128,
m*g ≤ 15*(3*m+12*g); membership strings take ≥3 serialized bytes each
and grant entries ≥12. Direct grants satisfy the same per-byte upper bound.
Thus a legacy file of at most 65,536 bytes can represent at most 983,040
applications, rather than an arbitrary expansion. The existing 10,000-agent
test still exercises the stricter expanded-roster limit.

To replay the three-runtime check from the fixed checkout with development
dependencies installed, extract the two trusted revisions into disposable
directories (the probe creates its own empty database and random keys):

```sh
scratch=$(mktemp -d)
mkdir "$scratch/legacy" "$scratch/intermediate"
git archive f47bb73b2281cdc2e5527f89d4f9427a12d9c1fe | tar -x -C "$scratch/legacy"
git archive 9bc2d96ebc065891ad7e17d921f6aff400e2137d | tar -x -C "$scratch/intermediate"
python -m tests.integration.legacy_roster_upgrade_probe \
  --legacy "$scratch/legacy" --intermediate "$scratch/intermediate"
```

These tests do not provision databases for every configured space; database
creation remains lazy. No destructive migration or external identity integration
is implied. A real enterprise rollout still requires a workload/load profile,
credential provisioning, rotation, and a storage/backup deployment review.

## Reproduce

From the repository root in Morgan's development environment, on Linux (where
`ru_maxrss` is in KiB), run each timed test in a fresh process. The first
command measures process high-water RSS for the large-roster test only, including
pytest and application overhead. Its printed config size is the exact on-disk
fixture size in bytes. The lookup test prints medians and nearest-rank p95
(the 950th sorted observation of 1,000). Values vary with host and workload.

```sh
python - <<'PYTEST'
import resource
import pytest

status = pytest.main([
    "-q", "-s",
    "tests/integration/test_team_enterprise_config.py::"
    "test_enterprise_roster_reload_preserves_authorization_and_evidence",
])
print(f"peak_rss_kib={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}")
raise SystemExit(status)
PYTEST
python -m pytest -q -s tests/integration/test_team_enterprise_config.py::test_cli_large_roster_restart_keeps_note
python -m pytest -q -s tests/integration/test_team_enterprise_config.py::test_index_matches_reference_scan_at_large_roster
```

Full functional regressions (not isolated RSS measurements):

```sh
python -m pytest -q -s tests/integration/test_team_enterprise_config.py
python -m pytest -q tests/unit/memory/test_snapshot.py \
  tests/integration/test_forget_snapshots_first.py
```
