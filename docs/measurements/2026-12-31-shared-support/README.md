# Reusing support checks failed confirmation

Maintainers of exact evidence reads should keep the existing reader. On the
[development workload](k-dev.json), grouping 16 facts around four source lists made
the change look useful. With [eight facts and smaller groups](k-held.json) it lost
four of eight pairs. An [independent run](independent-k-dev.json) also missed a control
limit. The [frozen protocol](protocol.md) requires every gate to pass.

| Hypothesis | Owner | Baseline | Candidate | Dataset | Quality delta | Cost delta | Security | Independent reproduction | Decision | Evidence | Next step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| K, reuse identical ordered support lists within a read | Storage | `f2d8857` | `457b44a` | Two synthetic panels | Identical ordered evidence and context | 33.63% saved in development, 3.54% slower on confirmation | Scoped checks passed | Mixed control 14.13% slower in development | Reject | [Patch](candidate.diff) and [guards](guard.py) | Leave the reader unchanged |

## Time and uncertainty

Reviewers can separate the effect on clustered reads from costs on requests that have
no work to share. Each row covers eight alternating pairs of fresh processes on one
host. Each arm measured 1,920 requests per run, including 960 clustered calls, from
48 fixed requests repeated five times per process.

| Run | Median paired saving | 95% interval | Wins | Cluster p50, ms | Cluster p95, ms | Cluster p99, ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Development, CPU 4 | 33.63% | 24.63% to 45.40% | 7/8 | 3.985 → 2.410 | 5.867 → 3.801 | 6.851 → 6.057 |
| Confirmation, CPU 4 | −3.54% | −26.24% to 10.85% | 4/8 | 1.890 → 2.033 | 3.616 → 3.051 | 4.595 → 4.280 |
| Independent development, CPU 9 | 34.27% | 29.14% to 38.77% | 8/8 | 2.040 → 1.355 | 2.615 → 1.861 | 3.538 → 2.794 |

The primary statistic takes the median of eight fractional savings in clustered totals.
The interval resamples whole pairs 10,000 times with seed 301. Latency columns show the
median of each arm's block percentiles. Control limits compare the two medians of block
totals for each group. A positive control change means more time.

| Run | Unique | Partial overlap | Mixed | Single | All calls p95, ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Development | −12.60% | −5.53% | +3.36% | −9.74% | 6.663 → 6.137 |
| Confirmation | +33.50% | −25.91% | +32.61% | +36.26% | 3.529 → 3.689 |
| Independent development | −3.28% | −0.98% | +14.13% | −6.96% | 3.300 → 3.194 |

Even controls without repeated supports varied substantially. In independent development,
30 mixed requests went from 15.23 to 17.38 ms per median block, over the 10% limit.
That stopped independent testing before confirmation. Neither the cause of the variance
nor the frequency of this access pattern in real deployments is known. No observations
were trimmed. Results concern one warm read-only gate, without HTTP, embeddings or ranking.

## Integrity and scope

Engineers reviewing the rejected patch can replay the independent guard below. In its first
batch the reader resolved eight support states instead of ten. Across 28 complete reads
and six expected errors both trees produced the same digest
`298c055fc31d860d78a7b3f67559afa3286d391f8175a7b4a0c611721de4d2f0`.

| Boundary | Verified on both trees |
| --- | --- |
| Owner and project | Foreign or unknown IDs reported missing. Foreign support made the fact inactive. |
| Revision lineage | Corrections, forks and merges changed state at the recorded microsecond. Empty supports retained their source distinction. |
| Input and row validation | Checked the 32-ID cap, blank IDs, ambiguous identities, malformed later facts and events. |
| Transactions and restart | A caller's snapshot survived a concurrent commit. Rollback and reopening preserved ordered reads. |
| Scoped deletion | The other scopes survived. The undo copy still held the prior evidence. No full restore or external withdrawal was tested. |

The timing harness also checked context selection in untimed groups of four to stay below
16 KiB. Timed evidence calls used the full requested batch. The guard uses synthetic
fixtures only. Directly altered rows are deliberate tests of validation and rollback.

## Reproduce or rescore

Use a Linux checkout and the [development environment](../../../CONTRIBUTING.md) with the
[protocol versions](protocol.md). The [runner](../../../tests/benchmarks/shared_support.py)
was frozen at `72fc2b6ab5b2a504bff09d3f56ce03b770c50dc0`.
The archived patch reconstructs the complete tree of
`457b44a5b7c6f23677b8fcb77d8c4a80d13f0746`. Its local commit ID will differ.
Run from the repository root. Pick a single available processor for each run.

```bash
set -eu
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
record=$PWD/docs/measurements/2026-12-31-shared-support
work=$(mktemp -d)
git worktree add --detach "$work/main" f2d8857d41928d60f456461b61afdf7f076c91cc
git worktree add --detach "$work/candidate" 1f1390f729e0c5432550630c32701136a124c9b9
git -C "$work/candidate" apply --index "$record/candidate.diff"
test "$(git -C "$work/candidate" write-tree)" = 1052ad5456d0e0c7e6af0ea1f8487bafeff86521
git -C "$work/candidate" -c user.name=Replay -c user.email=replay@example.test commit -qm "Reproduce shared-support trial"
head=$(git -C "$work/candidate" rev-parse HEAD)
for tree in main candidate; do
  (cd "$work/$tree" && PYTHONPATH=$PWD python -B "$record/guard.py")
done
git worktree add --detach "$work/runner" 72fc2b6ab5b2a504bff09d3f56ce03b770c50dc0
program=$work/runner/tests/benchmarks/shared_support.py
taskset -c 4 python -B "$program" --dev --candidate-sha "$head" "$work/main" "$work/candidate" > "$work/dev.json"
if python -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["score"]["passed"])' "$work/dev.json"; then
  taskset -c 4 python -B "$program" --holdout "$work/dev.json" --candidate-sha "$head" "$work/main" "$work/candidate" > "$work/held.json"
fi
for tree in main candidate runner; do git worktree remove "$work/$tree"; done
echo "$work"
```

To verify the published decisions without running the timer, rescore the raw nanoseconds
from a checkout containing the receipts. Rows follow each run's 48 labels repeated five
times, grouped by arm and pair.

```bash
python -B - <<'PY'
import json
from pathlib import Path
from tests.benchmarks.shared_support import score
for path in Path("docs/measurements/2026-12-31-shared-support").glob("*.json"):
    run = json.loads(path.read_bytes())
    assert score(run["labels"], run["blocks_ns"]) == run["score"]
    print(path.name, run["score"])
PY
```
