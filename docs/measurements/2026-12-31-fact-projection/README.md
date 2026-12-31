# Peak Python allocations during fact recall

Use this report to decide whether recall should build a full memory for every current fact.
On the larger synthetic workload, building records only for the facts placed in the response
cut the median traced peak by **45.81%** in an independent run. Full results and exact
evidence matched main. The [protocol](protocol.md) fixes the workload and decision rules.

## Decision and scope

Maintainers can use this row to see what earned a change in the memory core. All comparisons
ran on local synthetic data. No model or external provider was involved.

| Hypothesis | Owner | Baseline | Candidate | Dataset | Quality delta | Cost delta | Security | Independent reproduction | Decision | Evidence | Next step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| F, defer full fact records | Memory core | `7fba46a` | `89cc3e8` | 24 probes, two sizes | Identical ordered output and exact evidence | 45.81% lower held-out peak | Scope and invalid-row checks passed | 45.81% lower, 7/7 wins | Accept for review | [First](f-holdout.json), [repeat](independent-f-holdout.json) | Check the integrated revision in CI |

The temporal store still reads and validates every current fact in scope. Matching uses
the same rendered text, including spaces in place of predicate underscores. It keeps
positive scores, sorts stably and checks support in the same order. After reserving slots
for episodic results, only placed facts become full `Memory` objects. For example, the
[budget regression](../../../tests/unit/memory/test_fact_budget.py) counts one projection
where main made seven. Exact evidence reads still use the same projection.

A simpler change could project up to k eligible matches before reserving episodic slots.
That would still build four unused records on the mixed k=8 probe. We measured the whole
change, including the smaller sort entries. The data cannot assign savings to each part.
The public interfaces, schema, scoring, evidence budget and configuration are unchanged.

## Paired measurements

Benchmark engineers can check the [runner](../../../tests/benchmarks/fact_projection.py)
against every raw block. Both runs used seven alternating pairs of fresh processes per split.
Each arm made 168 measured recalls with tracing and another 168 without tracing per split.
The two warmups per mode and two untimed controls per worker are excluded from the totals.

| Receipt | Main bytes | Candidate bytes | Paired saving | 95% bootstrap interval | Wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Development](f-dev.json) | 2,130,279 | 1,160,218 | 45.537% | 45.536–45.556% | 7/7 |
| [Held out](f-holdout.json) | 8,477,669 | 4,594,387 | 45.806% | 45.801–45.807% | 7/7 |
| [Independent development](independent-f-dev.json) | 2,131,706.5 | 1,160,218 | 45.573% | 45.534–45.574% | 7/7 |
| [Independent held out](independent-f-holdout.json) | 8,478,186 | 4,594,387 | 45.809% | 45.807–45.812% | 7/7 |

Bytes are medians of block medians. Savings are the median of the seven within-pair
reductions. Each interval resamples seven whole pairs 10,000 times with seed 301.

| Peak reduction | Named project | With personal | All projects | Broad | Unrelated |
| --- | ---: | ---: | ---: | ---: | ---: |
| Development | 39.63% | 45.54% | 39.90% | 45.79% | 45.50% |
| Held out | 40.06% | 45.81% | 39.26% | 45.95% | 45.79% |
| Independent development | 39.63% | 45.57% | 39.90% | 45.83% | 45.51% |
| Independent held out | 40.06% | 45.81% | 39.26% | 45.95% | 45.80% |

Untraced times below are milliseconds, main then candidate. We take the median of each
arm's seven block totals and nearest-rank percentiles. With 24 queries the block p99 is
the maximum. Block total and p95 both stayed within the allowed 10% regression.

| Split | Block total | p50 | p95 | p99 |
| --- | ---: | ---: | ---: | ---: |
| Development | 300.23 → 202.52 | 12.42 → 8.46 | 19.01 → 13.17 | 19.94 → 14.79 |
| Held out | 1,039.69 → 750.24 | 43.31 → 32.14 | 67.31 → 47.90 | 70.06 → 51.31 |
| Independent development | 315.52 → 217.94 | 12.63 → 8.66 | 20.56 → 14.14 | 21.57 → 14.28 |
| Independent held out | 1,252.54 → 817.42 | 47.79 → 34.16 | 77.86 → 50.20 | 86.43 → 53.77 |

## Integrity and limits

Reviewers should read the scope controls before extrapolating from the allocation savings.
Each split has two owners and three overlapping project names. There are 256 or 1,024
current facts per owner and project, plus a prior version, a future version and eight
events. Both arms query one baseline database at a fixed clock, in query-only mode.

The harness checks full ordered records, reasons, abstentions and exact evidence. It
rejects foreign IDs and inactive or conflicted support in recall, checks both sides of
a one-microsecond boundary and includes legacy unsupported facts. Exact evidence retains
history and distinguishes unsupported, inactive and conflicted sources. All four receipts
agree on the query hash. For each split, both runs agree on corpus, answer and evidence
hashes. A separate unit test requires malformed confidence to fail on a nonmatching row.

This is a size replication on one host. It reuses query templates and project structure.
Garbage collection, a fresh one-frame trace per query and a held response define the
endpoint. It excludes native SQLite allocations and does not measure resident memory or
sustained concurrency. Timings guard against regressions. No answer quality, embedding,
small-project speed or deployment claim follows. The number of temporal rows read is
still linear in the current facts in scope.

## Reproduce the gates

Use this checkout and a trusted [development environment](../../../CONTRIBUTING.md)
on Linux. The measured host used CPU 4 on a Ryzen AI Max+ 395 with Ubuntu 24.04.4 WSL2,
Python 3.12.3, SQLite 3.45.1, sqlite-vec 0.1.9, pydantic 2.14.4 and structlog 26.1.0.
Choose one available CPU on another host and record it. Do not run timings concurrently.

The original candidate was `89cc3e8d14e208c7113b04b8fd1ab41343247f89`. Verify its package
tree and the frozen script by content so the experiment also works after a squash merge.
The runner seeds a temporary database and emits one JSON object on stdout. Both
stages below must run in order. A failed development gate leaves confirmation untouched.

```bash
set -eu
base=7fba46a7cb65dfb284112edf94a7161494351449
run=tests/benchmarks/fact_projection.py
test "$(git rev-parse HEAD:morgan_brain)" = 4ee839cdb97cca503c9fce25164b857d9c13ceee
sha=1c50b25cf5ed6ddc6a08e73495c0faf6ccc615ed58206b652a866a0d302143dc
echo "$sha  $run" | sha256sum -c -
work=$(mktemp -d)
git worktree add --detach "$work/main" "$base"
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for split in dev holdout; do
  taskset -c 4 python -B "$run" "--$split" "$work/main" "$PWD" > "$work/$split.json"
  python -c 'import json,sys; sys.exit(not json.load(sys.stdin)["passed"])' < "$work/$split.json"
done
git worktree remove "$work/main"
echo "$work"
```

Run `python -m pytest -q tests/unit/memory/test_fact_budget.py` for the projection and
malformed-row regressions. The benchmark requires assertions and no existing allocation trace.
