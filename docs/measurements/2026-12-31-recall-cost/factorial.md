# Final four-arm comparison

This is a new experiment after the single-change thresholds were missed. It lets maintainers
test whether doing less work on unrelated projects and spending less per selected timestamp
together justifies changing the shared resolver. The earlier misses stand.

## Arms and fresh histories

Use main (M), the project predicate (A), the exact clock constants (B), and exactly their union
(E). Reviewers should reject E if either simpler candidate is practically equivalent. There
is no new guard handling, JSON shortcut, caching, schema change or altered ranking policy.

- The new development panel uses 4,096 events in eight projects, seed 7217. The untouched
  confirmation panel uses 8,192 events in sixteen projects, seed 9613. Preserve the second
  owner, fork, merge, replacement, quarantine and guard layout from the original generator.
- Vary event times per group by round and project, plus seeded microseconds. Preserve the
  relative slot offsets. Cycle UTC, +05:30 and −03:30 for stored timestamps. Use distinct
  ticket, branch and area terms. Reuse some terms across projects and owners.
- For each of eight rounds select a nonpersonal project by seed. Ask a replacement, branch,
  miss and common area query around that group's time, balancing −2, −1, 0 and +1 microseconds.
  Keep k=8, 32 queries per panel, eight warmups, one pinned CPU, a shared baseline-seeded
  database per mode, and the same eligibility oracle and complete result digests.
- Preserve two-project, all-project, hash hybrid and single-project controls on confirmation.
  The single project concentrates all histories into one scope. The two primary panels vary
  the number of unrelated projects. This does not sample actual customer workloads.

## Stop and acceptance rules

Use these criteria to check whether both parts contribute. The 20% bar is unchanged.
An extra five percentage points of relative savings versus each simpler implementation,
repeated across blocks, is the minimum to justify maintaining both edits.

Run MAEB, ABME, BEAM and EMBA twice. This balances position and immediate predecessor.
Compute paired block total savings against M, A and B. For each comparison require at least
seven of eight wins, a positive 95% lower bootstrap bound and at least 20% median reduction
versus M or 5% versus each component. Resample eight paired blocks 10,000 times, seed 301.
Require these results on development before evaluating the new holdout and again on the
held-out named-project panel. No median block total or median block p95 loss above 10%
against any comparator in any panel. Enforce original exact output and lifecycle gates.
An independent engineer must repeat the experiment from the same revisions. No retuning,
additional combinations or reduced thresholds after this test.
