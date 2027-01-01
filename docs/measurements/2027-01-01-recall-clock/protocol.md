# Can exact UTC checks cost less?

Storage maintainers can use this protocol to decide whether to change the cost of
revision eligibility in sustained recall. The primary comparison times whole
`MemoryGate.recall` calls. It covers neither model latency nor answer generation.
The [previous study](../2026-12-31-recall-cost/README.md) found that hoisting two
constants saved 17.30% on SciFact, short of 20%. Its 24.58% synthetic result
motivates a matched control. Neither workload can serve as new confirmation.

## Changes to screen

Benchmark authors should keep these four arms separate. Use the Morgan package at
`9226100f5596468749b3f58f12690eca59c704ae` throughout this initial screen.
A connection subclass shared by every arm only changes registration of
`morgan_effective_us`. It must retain arity, determinism, SQL, query cutoffs,
connection settings and per-resolver schema inspection.

- A uses Morgan unchanged.
- D registers the same function once per connection. This estimates potential
  savings on repeated calls, including avoided statement preparation. Count the
  actual registrations and SQLite SELECT preparation events separately from timing,
  with the default statement cache and with caching disabled, on warmed connections.
- B substitutes the earlier constants-only conversion for each timestamp.
- I uses the same fixed UTC epoch and converts the normalized interval with
  `(delta.days * 86400 + delta.seconds) * 1_000_000 + delta.microseconds`.
  Keep `instant(datetime.fromisoformat(value))` and the null check. No floats,
  timestamp-specific shortcuts, cached values or persisted columns.

B and I leave the once-per-query bound cutoff alone in this feasibility screen.
A native I implementation would use one exact conversion for both. Neither
screen alone qualifies a production change. Do not combine failed arms.

## Frozen workload

Reviewers should use the [family fixture][fixture] at `8b867cdcc733e386f52f1ce27e914e1a5bf7dfc6`
and [independent eligibility check][oracle] unchanged except for the declared
seeds, offsets and repeat count. Development uses seed 28411. Only a qualifying
native change can use 59743. In confirmation give each timestamp its equivalent
representation cycling through UTC, +05:30, −04:00 and +09:45 in corpus order.

At each of 64, 512 and 4,096 in-scope rows include 32 overlapping records in another
project and 32 from another owner. Each group of 32 includes a fork and merge,
supersession, future boundary, quarantine and procedural control. Submit all 16
seed-shuffled questions at eight slots in keyword and hybrid modes. Hybrid uses
Morgan's local 16-dimensional fake embedder. Use one gate-created database per size,
shared across arms within a run, query-only for measurement. Require identical
fixture and lineage digests, ordered returned records and abstentions, including
the eight warmups. Verify cardinality and eligibility independently.

Each of eight paired blocks runs each arm once in a fresh process. Use order
`ADBI DBIA BIAD IADB IBDA AIBD DAIB BDAI`. Each worker warms each cell with
the first eight requests, then times two full passes with `perf_counter_ns`.
Record every duration, including both lexical misses. CPU 4 measures first,
CPU 9 independently replays the exact committed driver on the same host in
a separate directory. No overlap between timing runs. Budget per run is
600 seconds, 512 MiB RAM and 100 MiB scratch. No GPU, downloaded model,
external provider, personal database, network service or inference cost.

## Acceptance and stopping

Reviewers should treat each CPU separately. D must save at least 20% versus A
across 64 and 512 rows in both modes. Repreparation is a fixed per-request cost.
I must save at least 20% versus A and at least 5% versus B across 512 and 4,096
rows in both modes. Timestamp work scales with rows. The 20% bar matches the
original recall experiment. The 5% increment must justify replacing standard
interval division with explicit arithmetic. B remains a control.

For each comparison use the unweighted mean of the four primary cell medians of
paired block savings, computed as one minus the ratio of block totals. Require every
primary cell median positive, at least seven of eight equal-weight blocks positive,
and a positive lower bound for the median of equal-weight block savings. Resample
eight whole paired blocks together 10,000 times with Python random seed 301.
Report the 250th and 9,750th sorted values. For all six cells, and separately
for the two lexical misses pooled within each size and mode, reject more than
10% growth in either median block total or median nearest-rank block p95 against
the required comparator. This guards against the earlier [miss regression][miss].

Require development success independently on both CPUs before native confirmation.
A failed arm can only be archived. A native candidate needs a new committed replay
plan and both CPUs on both splits, including separate opening, mixed burst,
unrelated-project and miss controls. Verify integer and SQL results, errors,
active and drained cursors, read-only bindings, restart, recovery, forks, facts,
actors, scope, hybrid eligibility and floor decisions. A discrepancy blocks release.
No provider or retrieval-quality claim follows from this experiment.

[fixture]: https://github.com/lazarevtill/Morgan/blob/8b867cdcc733e386f52f1ce27e914e1a5bf7dfc6/tests/benchmarks/family_cost.py
[oracle]: https://github.com/lazarevtill/Morgan/blob/9226100f5596468749b3f58f12690eca59c704ae/tests/benchmarks/scoped_recall.py
[miss]: https://github.com/lazarevtill/Morgan/blob/8b867cdcc733e386f52f1ce27e914e1a5bf7dfc6/docs/measurements/2027-01-01-recall-attribution/bounded.md
