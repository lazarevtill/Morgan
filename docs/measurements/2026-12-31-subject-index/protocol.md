# Subject lookup as histories grow

Storage maintainers can test whether an ordinary [SQLite index][index] on
`facts(subject)` saves time for a named history after including evidence lookup.
The [earlier filter][prior] avoided most Python object construction. It still
scans unrelated rows. The existing [partial unique index][partial] constrains
open heads and cannot answer a query over closed intervals alone. [Direct SQL][go]
tied Morgan on 45 structured questions. This experiment does not try to replace
the gate with SQL or reuse a support judgment across reads.

[index]: https://www.sqlite.org/queryplanner.html
[partial]: https://www.sqlite.org/partialindex.html
[prior]: ../temporal-read-candidate-filter.md
[go]: https://github.com/lazarevtill/Morgan/pull/194

## Two arms, one database image

Benchmark engineers should compare clean `98c49391e0e689aca86d11352760b2f4be01a54f`
against the same code with just `CREATE INDEX idx_facts_subject_history ON facts(subject)`
on a private disposable copy. Leave the partial unique index, schema version,
query and scope checks unchanged. Create no persistent index on an existing
installation. A timing win permits further evaluation only.

Generate one closed file per split with 128 and 256 timelines respectively, 32
daily versions per timeline, 4,096 and 8,192 supported facts. Use development seed
8231 starting 2022-01-01 UTC and confirmation seed 17389 starting 2024-01-01 UTC.
Separate names and identities by seed. Shuffle timeline order within each day.
Use a fixed clock and deterministic IDs. Write each tool-observed event and
fact through MemoryGate. Keep one supported active version per key at each
day. Include mixed Unicode in generated subject names.

Half the keys have distinct subjects in the requested scope. A quarter are
distractors belonging to other owners or projects. The final quarter share a
subject across scopes, one key in the requested scope. Probe 20 distinct keys,
16 shared-subject queries and four absent keys, equally split among historical,
exact replacement, a microsecond before it and latest. Rotate the historical
cutoffs deterministically. Query frequency and row frequency differ intentionally.
Also report an approximation to a 90% shared, 10% selective mix by reweighting
the two per-query means. No traffic distribution is known.

## What the numbers include

Reviewers need separate measurements of selection and complete reads. The former
calls `gate.current_facts` with explicit subject, owner, project and instant.
The latter also resolves the exact fact and supporting event through `gate.evidence`
in that scope at the same instant for every hit. Time two unfiltered project
selections as a broad-read control outside the mix. Record query plans and
SQLite VM step counts separately for selective, shared, absent and broad reads.
Include full timestamps, evidence order, support state, provenance and misses
in correctness comparisons. An unexpected response invalidates the run.

Use eight pairs of fresh, byte-identical copies, alternating arm order.
Use separate connections. Include index creation in first open. Measure five
subsequent reopens per arm. Warm twice, then time four passes per operation.
Run a fixed sequence of 32 supported new-key writes and 32 replacements per
arm after reading. Time events plus facts together. Record closed database
bytes before and after, maximum observed sidecar size, and restart parity.
Keep fixture generation, copying and equality checks outside read timing.
Use monotonic nanoseconds and report p50, p95 and p99 in addition to block totals.

## Decision before timing

Implementers may advance to confirmation only after both development runs pass.
For selection and the full 40-query mix separately, require at least 20% median
paired saving, seven of eight wins and a positive lower bound. Use median of
`1 - indexed / original` at block level, resampling whole pairs 10,000 times
with seed 301 and sorted indices 249 and 9749. Require a full-read saving of
at least 50 microseconds per query at confirmation. Report reads needed to pay
for installation using median added first-open time and paired per-query savings.

Reject an increase above 10% in median paired ratios for primary p95, hot,
absent, unfiltered selection or the write batch. Allow added median first open
up to 100 ms and median reopen up to the larger of 1 ms and 10% over baseline.
Cap added closed-file size at 64 KiB plus 64 bytes per original fact. These caps
keep a narrow lookup benefit from imposing disproportionate cost on other users.
Reject any wrong identity, ordering, evidence, scope, temporal or recovery behavior.
A separate synthetic control checks identical subjects across users and projects,
skew, same-time order, rollback, withdrawal, restart and the team page limit.
Report skew and small-file costs even if the primary mix wins.

Rollout stays deferred if the owner distribution, interaction with team space
limits, old-reader support or upgrade safety is unresolved. A near-full space that
can no longer accept writes rules out automatic installation. Broader recall,
natural-language quality, model calls and absolute gains on real archives are
outside this pilot.

Run on Python 3.12.3, SQLite 3.45.1, sqlite-vec 0.1.9 under Ubuntu WSL2 on a
Ryzen AI Max+ 395, hash seed zero. Pin one process at a time to CPU 4 then CPU 9
for the separate reproduction. Cap each split at five minutes, 256 MiB RAM and
100 MiB temporary disk. No external services, private data or model downloads.
