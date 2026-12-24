# Static team-identity capacity, 24 December 2026

Implementation merge base: main
`f47bb73b2281cdc2e5527f89d4f9427a12d9c1fe` (not a measured candidate).
Disposable synthetic identities and SQLite storage only. No private dataset,
external model, identity provider or shared account.

## Exact measured reproduction

All three isolated timed tests were rerun against published #147 head
[`f8c0ed92d60ff8a70292619fdc0d490ebdfa3dd8`](https://github.com/lazarevtill/Morgan/tree/f8c0ed92d60ff8a70292619fdc0d490ebdfa3dd8),
tree `ccda8467b588ab13c924a5ef9dcb3ec6cc7a2458`. The local checkout was
reconstructed from the preceding verified tree and two changed remote blobs;
the computed full tree matched the published tree. The tested file was
`tests/integration/test_team_enterprise_config.py`, blob
`6a1babccb47b43710b18d564575e513f183bbcd4`. These are pre-documentation-change
revisions, so recording the results does not imply executing an unrun later
integrated tree.

The integration test expands an already populated instance to 10,000 distinct
static credentials, 2,048 configured spaces and 249,928 grant applications:
9,997 members × 25 inherited grants, plus three direct grants. It verifies
every inherited member's authorized catalog over ASGI HTTP (9,997 requests).
The process is rebuilt over the same database after rotation and revocation.
The separate CLI test starts a real local service; the reference lookup test
checks identity/grant parity for 1,000 existing fixture credentials.

| Measurement | Exact rerun result |
| --- | ---: |
| Reload, large roster | 628.8 ms |
| All 9,997 inherited catalog calls, elapsed | 1,544.3 ms |
| Fresh configuration/service instance | 804.7 ms |
| Whole single-test pytest process peak RSS | 222,124 KiB |
| Actual CLI service subprocess startup, separate run | 1,039.3 ms |
| Generated configuration file | 938,310 bytes |
| Reference full credential scan, median / p95 | 520.56 / 648.02 µs |
| Indexed principal lookup, median / p95 | 2.84 / 5.47 µs |

The RSS is process high-water including test Python data, application and
temporary database overhead; not per-agent allocation. Lookup timings compare
the original per-credential loop against the indexed lookup, not HTTP load.
The configuration size can vary with the temporary storage path. These are
single-host observations, not throughput or tail-latency SLAs.

### Captured metric receipt

The three commands in [Reproduce](#reproduce) ran in separate Python processes
on Linux/x86_64, AMD EPYC 9V45, Python 3.12.16, pytest 9.2.0. The following is
the retained metric-only output (exact metric lines; CPU metadata label
normalized; unrelated diagnostics and transient fixture logs excluded),
with exit statuses and revision metadata.
Complete per-command stdout/stderr were retained locally, not committed.
Metric receipt SHA-256: `e2cbdd0b7f84a06390ddbc3c603bddc74fdc99b91a89264723c64a4fbcc31075`.

```text
published_head=f8c0ed92d60ff8a70292619fdc0d490ebdfa3dd8
local_reconstructed_tree=ccda8467b588ab13c924a5ef9dcb3ec6cc7a2458
test_blob=6a1babccb47b43710b18d564575e513f183bbcd4
python=3.12.16
pytest=9.2.0
platform=Linux/x86_64
cpu_model=AMD EPYC 9V45 96-Core Processor
roster_exit=0
cli_exit=0
lookup_exit=0
roster=10000 spaces=2048 reload_ms=628.8 catalog_total_ms=1544.3 config_bytes=938310
cold_open_ms=804.7
1 passed in 4.51s
peak_rss_kib=222124
cli_start_ms=1039.3
1 passed in 2.44s
scan_median_us=520.56 scan_p95_us=648.02 indexed_median_us=2.84 indexed_p95_us=5.47
1 passed in 1.87s
```

### Earlier observations (not current acceptance evidence)

The earlier historical table in this report did not retain a revision-pinned
raw measurement receipt, so its numbers are not presented as verified
measurements. A later three-test reproduction with executable inputs
equivalent to the published
[`83ca4400c67022febd80601fde509221e6be2c91`](https://github.com/lazarevtill/Morgan/tree/83ca4400c67022febd80601fde509221e6be2c91)
(tree `88adfbdf591408e4eaa5ceed2f41772f6a4fe794`, test blob
`ac0254368d7e39f7db59738c63475a6cb36836d2`) was measured on the preceding
local checkout plus that exact test-output change, before the final report
text was committed. The recorded results were reload 678.0 ms, catalog total
1,400.5 ms, fresh instance 580.1 ms, CLI startup 774.3 ms, configuration
938,310 bytes, process peak 231,256 KiB, reference scan median/p95
518.30/1,032.73 µs, indexed median/p95 3.19/65.02 µs. No standalone raw
receipt of that run was retained; these are historical observations, not
proof of an exact-tree execution. Timing variation between runs is not a
production performance guarantee.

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
receives 128 spaces and is refused writes throughout. The historical local probe
retained the following metric-only output, but did not emit the exact tree
digest of its fixed checkout at measurement time. Treat its startup times as
unanchored historical observations, not current measured acceptance:

```text
bytes=44470 agents=256 spaces=128 teams=8
legacy startup_ms=422.5 exact_history=True
repo startup_ms=356.0 exact_history=True
legacy startup_ms=356.0 exact_history=True
before-compat rejected fixture: True
```

The three-runtime probe below and the regression exercise the relevant
compatibility behavior; neither establishes a throughput or
environment-portability guarantee. No migration or original data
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
