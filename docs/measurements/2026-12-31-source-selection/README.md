# Keeping candidate IDs in SQLite missed the consolidation memory target

Storage maintainers should keep the existing selector. Passing the eligibility query
directly to SQLite saved about 377 KiB when selecting sources in a sparse project.
Once the same request also captured the evidence for consolidation, the peak saving
fell to **129 KiB**, below the [required 192 KiB](protocol.md) on both CPUs. Neither
development run qualified for confirmation. The 8,192-record split stayed unused.

| Hypothesis | Owner | Baseline | Candidate | Dataset | Quality delta | Cost delta | Security | Independent reproduction | Decision | Evidence | Next step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Z, avoid a Python list and JSON round trip | Storage | `cc91292` | `744840d` | Synthetic histories, seed 4523 | Identical ordered sources and basis | Sparse capture saved 26.78%, 129.00 KiB | Scope and failure controls matched | 26.83%, 129.23 KiB | Reject | [CPU 4](z-dev4.json), [CPU 9](z-dev9.json) | Retain the current path |

## What changed per operation

Benchmark engineers can compare selection alone with the full local read. Select returns
50 ordered IDs. Capture also reads the erasure generation and materializes the selected
evidence and 12 current facts through `MemoryGate`. Both large projects held 4,096 events.
All qualified in dense and only 64 qualified in sparse. The small control held 64 eligible
events. Sparse and small each returned 40 uncited sources followed by ten cited ones.

Each row covers eight alternating process pairs on one CPU. Each arm made 64 timed calls
after two warmups per process, plus 24 separate traced calls. Peaks are medians of the
eight within-process medians. Savings use paired differences and paired fractions before
taking medians. Intervals resample whole pairs 10,000 times. A win means a lower peak.
Time change uses the median paired ratio of eight-call totals. Positive values mean slower.
Latency percentiles use all 64 untraced calls per arm and cell. The p99 is the maximum.

| CPU | Cell | Peak KiB, main → patch | Saved KiB | Saved | 95% interval (%) | Wins / 8 | Time change | Main p50 / p95 / p99 ms | Patch p50 / p95 / p99 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | Dense select | 746.9 → 423.3 | 323.67 | 43.33% | 43.32 to 43.36 | 8 | -10.22% | 30.97 / 68.58 / 70.45 | 28.43 / 38.79 / 44.34 |
| 4 | Dense capture | 746.7 → 419.2 | 327.58 | 43.86% | 43.84 to 43.87 | 8 | -4.12% | 32.86 / 77.58 / 84.26 | 34.40 / 44.11 / 48.62 |
| 4 | Sparse select | 481.1 → 104.2 | 376.99 | 78.35% | 78.30 to 78.37 | 8 | -2.74% | 18.10 / 40.39 / 40.87 | 17.57 / 24.61 / 35.85 |
| 4 | Sparse capture | 481.7 → 352.7 | 129.00 | 26.78% | 26.76 to 26.83 | 8 | -3.03% | 21.84 / 51.61 / 54.54 | 21.95 / 28.74 / 29.98 |
| 4 | Small select | 108.7 → 104.1 | 4.57 | 4.20% | 4.00 to 4.63 | 8 | +1.39% | 3.93 / 9.69 / 10.08 | 4.15 / 4.48 / 4.55 |
| 4 | Small capture | 343.1 → 353.5 | -10.50 | -3.06% | -3.11 to -2.77 | 0 | -2.50% | 7.99 / 18.43 / 18.98 | 8.30 / 9.70 / 10.56 |
| 9 | Dense select | 747.0 → 423.4 | 323.70 | 43.33% | 43.31 to 43.35 | 8 | -12.97% | 37.37 / 66.06 / 68.09 | 33.14 / 63.87 / 65.91 |
| 9 | Dense capture | 746.7 → 419.0 | 327.63 | 43.88% | 43.87 to 43.90 | 8 | -7.44% | 45.53 / 77.04 / 77.78 | 41.12 / 74.47 / 77.86 |
| 9 | Sparse select | 481.1 → 104.3 | 376.79 | 78.31% | 78.31 to 78.36 | 8 | -8.44% | 21.93 / 39.10 / 40.03 | 22.27 / 35.88 / 36.54 |
| 9 | Sparse capture | 481.7 → 352.5 | 129.23 | 26.83% | 26.76 to 26.87 | 8 | -7.66% | 26.58 / 49.91 / 52.13 | 25.59 / 45.44 / 45.90 |
| 9 | Small select | 108.6 → 104.2 | 4.44 | 4.09% | 3.96 to 4.27 | 8 | +2.99% | 4.62 / 8.97 / 9.02 | 4.56 / 8.49 / 8.68 |
| 9 | Small capture | 343.2 → 353.7 | -10.40 | -3.03% | -3.22 to -2.87 | 0 | -1.55% | 8.91 / 17.98 / 18.89 | 9.48 / 18.12 / 24.33 |

Each large cell needed savings of at least 20% and 192 KiB, seven wins and a positive
lower bound. Sparse capture missed only the absolute threshold. Small capture used
about 3% more traced memory in both runs and lost all eight pairs each time. The small
controls had only a time limit. All cells stayed within the 10% median time growth cap.

## Scope and limits

Reviewers can check the [runner](../../../tests/benchmarks/consolidation_sources.py)
and [boundary tests](../../../tests/unit/test_consolidation_sources_benchmark.py).
Both runs matched input and output digests. Each arm read the same snapshot within a
run and left its hash unchanged. Supplemental checks matched on 36 ordering and basis
cases and 24 malformed-data controls. The [reference observations](z-guard-baseline.json)
summarize the separate fixture, whose SHA-256 was
`147b8717458134fbb36350bed034e20863439b0bfd459c6c81de966da39671be`.

Median process high-water RSS before tracing changed from 54,442 to 54,212 KiB on CPU 4
and 54,392 to 54,140 KiB on CPU 9. Neither tripped the joint 10% and 8 MiB growth guard.
Python tracing excludes native SQLite allocations. These observations on the same host
cannot establish general process savings, model quality or end-to-end latency. The study
used no models and did not change which sources could reach consolidation.

## Reproduce the development comparison

Engineers can apply the [archived change](candidate.diff) in a detached worktree.
The original candidate was `744840dd7dc1c99358854ec3262e8bf9b1eeeac3`.
The replay commit can have a different ID. Verify its tree before running either arm.

Use the [development dependencies](../../../CONTRIBUTING.md) with Python 3.12.3,
SQLite 3.45.1 and sqlite-vec 0.1.9. Both runs used Ubuntu on WSL2 on a Ryzen AI Max+ 395.
Run serially from the repository root with both CPU numbers available.

```bash
set -eu
record=$PWD/docs/measurements/2026-12-31-source-selection
work=$(mktemp -d)
git worktree add --detach "$work/main" cc91292269b1dabc168dab2a748d94d210746565
git worktree add --detach "$work/candidate" 3ff34053c1743fb6415eea6e96525e252ecbb7ce
git worktree add --detach "$work/runner" 3cf7b3cc8bb75ea23eebe2030282bb8fef57a21f
git -C "$work/candidate" apply --index "$record/candidate.diff"
test "$(git -C "$work/candidate" write-tree)" = 6ec9781e29df6ca236fee6b545146714002d843d
git -C "$work/candidate" -c user.name=Replay -c user.email=replay@example.test \
  commit -qm "Replay consolidation source selection"
head=$(git -C "$work/candidate" rev-parse HEAD)
program=$work/runner/tests/benchmarks/consolidation_sources.py
for cpu in 4 9; do
  taskset -c "$cpu" python -B "$program" --candidate-sha "$head" --dev \
    "$work/main" "$work/candidate" > "$work/dev$cpu.json"
done
for tree in main candidate runner; do git worktree remove "$work/$tree"; done
echo "$work"
```
