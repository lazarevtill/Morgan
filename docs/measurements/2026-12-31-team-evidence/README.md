# One SQLite snapshot for team evidence

Service maintainers can assess how one SQLite snapshot affects small authenticated team
evidence reads and changes the visibility of concurrent commits.

## Decision ledger

Reviewers can compare this decision with the [frozen gates](protocol.md).

| Hypothesis | Owner | Baseline | Candidate | Dataset | Quality delta | Cost delta | Security | Independent reproduction | Decision | Evidence | Next step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S. Reuse one snapshot to cut small batch latency | Team evidence | Three opens | One open | Two synthetic spaces per split | No mismatched fixed responses | 31.47% less time on repeated confirmation | Scoped refusals passed | 31.94% less time, 8/8 pairs | ACCEPT for review | [Confirmation](s-final-held.json) and [repeat](independent-s-final-held.json) | Check integration and owner review before merge |

## Read boundary

Operators can locate the file checks outside each request's database snapshot.

```mermaid
flowchart TD
    A[Authenticate and check grants] --> B[Read ledger and check file permissions]
    B --> C[Open read-only SQLite transaction]
    subgraph Snapshot
        C --> D[Check space identity and schema]
        D --> E[Bind evidence gate for initialized space]
        E -->|Ordinary| G[Read exact IDs through MemoryGate]
        E -->|Portable| F[Verify identity again and set observation time]
        F --> G
    end
    L[Fresh ledger read for portable requests] --> F
    G --> H[Close connection and return evidence]
```

A controlled writer committed after the reader checked identity. Main saw the event during that
request. S first saw it on the following request. This is an intentional change to visibility.
Portable observation time follows identity validation and cannot guarantee inclusion of every
commit before that timestamp. The ledger and database have separate lifecycles.

## Measurements

Benchmark engineers can compare the same synthetic workload on fresh processes under the
[controlled UTC procedure](clock.md). The first runner stopped in warmup on an observation
window assertion. It produced no score. Separate sampling saw backwards clock steps, without
establishing the cause of that request's failure. Both replacement arms advanced UTC from a
startup anchor using monotonic elapsed time. The latency timer and acceptance gates stayed fixed.

- Baseline `f2d8857d41928d60f456461b61afdf7f076c91cc`
- Candidate `d68cc4a720c369dc56a36a7200e8a3d34f74e59f`
- Runner `3d0eee2a5d7597ddc7c67c7f4f2b4b7fbcb41648`

The validator reran both splits with matching workload hashes. Development used 64 notes per
space and seed 3461, confirmation 192 and seed 7057. Each deployment has its own namespace,
so responses are compared within each run.
The primary panel combines one and four IDs. Each run has eight pairs of 128 calls
per arm, or 1,024 calls including 512 primary.
Each arm repeats 64 requests twice per pair. Savings are the median of eight reductions
relative to paired baseline primary totals. All runs cleared 20%, won at least seven pairs
and had a positive lower bound across 10,000 bootstrap samples of whole pairs.

| Receipt | Wins | Primary saving | 95% bootstrap interval |
| --- | ---: | ---: | ---: |
| [Development](s-clock-dev.json) | 8/8 | 31.99% | 25.69% to 35.07% |
| [Held out](s-clock-held.json) | 8/8 | 31.92% | 31.23% to 32.58% |
| [Independent development](independent-s-dev.json) | 8/8 | 31.39% | 23.60% to 35.93% |
| [Independent held out](independent-s-held.json) | 8/8 | 34.05% | 31.23% to 34.70% |

## Latency by batch size

Service owners can use absolute times to judge how much small and large requests benefit.
Values show baseline → candidate milliseconds. Each percentile is the median of eight
block percentiles. Each arm contributes 64 primary calls, 32 calls at width 32 and 128
calls overall per block. The p95 guard allows up to 10% growth for primary and all calls.

| Run | IDs | p50 | p95 | p99 | p95 change |
| --- | --- | ---: | ---: | ---: | ---: |
| Development | primary | 2.839 → 2.113 | 3.531 → 2.886 | 4.046 → 3.581 | -18.26% |
| Development | 32 | 4.690 → 4.199 | 5.875 → 5.389 | 6.007 → 5.757 | -8.27% |
| Development | all | 3.099 → 2.457 | 5.341 → 4.789 | 5.875 → 5.389 | -10.33% |
| Held out | primary | 2.565 → 1.741 | 2.887 → 2.008 | 3.455 → 2.636 | -30.42% |
| Held out | 32 | 4.472 → 3.679 | 5.217 → 4.370 | 5.291 → 4.457 | -16.23% |
| Held out | all | 2.831 → 1.993 | 4.756 → 3.864 | 5.217 → 4.370 | -18.77% |
| Independent development | primary | 2.818 → 1.880 | 3.250 → 2.218 | 3.904 → 2.757 | -31.75% |
| Independent development | 32 | 4.660 → 3.827 | 6.041 → 5.105 | 6.591 → 5.229 | -15.50% |
| Independent development | all | 3.110 → 2.158 | 5.139 → 4.283 | 6.041 → 5.105 | -16.66% |
| Independent held out | primary | 2.503 → 1.719 | 2.913 → 2.053 | 3.357 → 2.464 | -29.51% |
| Independent held out | 32 | 4.445 → 3.719 | 5.096 → 4.354 | 5.330 → 4.651 | -14.55% |
| Independent held out | all | 2.789 → 1.999 | 4.658 → 3.996 | 5.112 → 4.387 | -14.22% |

For each workload, the change below divides the difference in median block totals by the
baseline median. It differs from the median paired saving above. Each width contributes
32 calls per arm per block, each mode 64. No width or mode exceeded the 10% growth limit.

| Run | 1 | 4 | 8 | 32 | Ordinary | Portable | All |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Development | -28.79% | -21.65% | -18.84% | -10.92% | -18.29% | -19.06% | -18.68% |
| Held out | -33.26% | -30.78% | -27.60% | -17.76% | -26.40% | -25.62% | -26.00% |
| Independent development | -35.42% | -30.71% | -27.64% | -18.17% | -27.52% | -26.22% | -26.97% |
| Independent held out | -32.82% | -30.23% | -29.84% | -15.28% | -23.44% | -25.90% | -24.56% |

## Integrity and limits

Reviewers can [check refusals](guard.py) separately from timing.
On the host clock, 17 fixed ASGI
responses matched and three more reads checked retry and concurrent visibility.

| Controlled case | Outcome |
| --- | --- |
| Anonymous, denied or revoked | No database open |
| New or provisioned empty | Missing IDs, portable refused, zero or one open respectively |
| Incomplete schema or nonzero version or application ID on identity-only file | Refused without repair |
| Missing, retired, foreign or wrong-space database, unsafe file or sidecar permissions | Refused |
| Retirement before portable ledger recheck | Refused |
| Exclusive lock or injected gate error | Sanitized 503, connections closed, subsequent request succeeded |
| Historical records, attribution, ordered IDs and namespace | Matched after checking and excluding only the portable observation timestamp |

These results cover serial, local, authenticated ASGI requests to a warm service. They leave
network latency, concurrent throughput, deployment clocks and ranked retrieval quality unmeasured.

## Reproduce the comparison

Use a Linux checkout and the [development dependencies](../../../CONTRIBUTING.md).
The [runner](../../../tests/benchmarks/team_evidence.py) receives the paths of two clean,
detached Git worktrees. Use the frozen revision below to reproduce the exact runner hash.
Later input validation also rejects boolean timings explicitly. It leaves all recorded
scores unchanged. CPU 4 ran the initial comparison, CPU 9 the independent comparison.

The commands use the latest candidate. Set `head` to the original candidate above to reproduce
the first comparison. Run each split serially. Confirm only after a local development pass.
No server, model, account or persistent key is needed. The temporary notes are synthetic.
The guard checks the 17 fixed responses against SHA-256
`79db3b4f3418c4767ca3b5918ba9b5d58b91718711ee2b8f0d43f127ee316fc6`.

```bash
set -eu
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
record=$PWD/docs/measurements/2026-12-31-team-evidence
work=$(mktemp -d)
base=f2d8857d41928d60f456461b61afdf7f076c91cc
head=620fc532419fe5f9e2f3ea532c4ee7a53b8a97aa
git worktree add --detach "$work/main" "$base"
git worktree add --detach "$work/one" "$head"
git worktree add --detach "$work/runner" 3d0eee2a5d7597ddc7c67c7f4f2b4b7fbcb41648
for tree in main one; do
  (cd "$work/$tree" && PYTHONPATH=$PWD python -B "$record/guard.py" "$tree")
done
export TMPDIR=$work
program=$work/runner/tests/benchmarks/team_evidence.py
taskset -c 4 python -B "$program" --dev --candidate-sha "$head" "$work/main" "$work/one" > "$work/dev.json"
if python -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["score"]["passed"])' "$work/dev.json"; then
  taskset -c 4 python -B "$program" --holdout "$work/dev.json" --candidate-sha "$head" "$work/main" "$work/one" > "$work/held.json"
fi
for tree in main one runner; do git worktree remove "$work/$tree"; done
echo "$work"
```

To check the reported gates without timing anything, recompute every statistic from
the eight raw observation files at the repository root.

```bash
python -B - <<'PY'
import json
from pathlib import Path
from tests.benchmarks.team_evidence import score
root = Path("docs/measurements/2026-12-31-team-evidence")
for path in sorted(root.glob("*-*.json")):
    report = json.loads(path.read_bytes())
    assert score(report["seed"], report["blocks_ns"]) == report["score"]
    print(path.name, report["score"]["passed"])
PY
```

## Integration check after review

Reviewers can distinguish the original confirmation from a repeat on the simplified
connection helper. Static analysis flagged the optional pair unpacked by the first version.
The revised helper yields only the connection or nothing. Repeat the frozen runner, seeds,
order, CPU assignments and thresholds above. Keep both sets of receipts. Stop each repeat
before confirmation if its development run fails. The repeated seeds check the revision and
do not add new held-out cases. Require the same fixed responses and visibility contract.

Revision `620fc532419fe5f9e2f3ea532c4ee7a53b8a97aa` passed all gates in both runs.
Each row reports the same eight pairs and 1,024 new requests per arm, including 512
primary calls. Each percentile is the median block percentile in milliseconds for
the primary calls. The last column gives the reduction in median total time at width 32.

| Receipt | Wins | Paired saving | 95% interval | p50 | p95 | p99 | 32 IDs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Development](s-final-dev.json) | 8/8 | 32.30% | 31.24–33.68% | 2.334 → 1.628 | 2.646 → 1.875 | 3.261 → 2.281 | 17.90% |
| [Confirmation](s-final-held.json) | 8/8 | 31.47% | 30.73–33.21% | 2.382 → 1.634 | 2.731 → 1.883 | 3.500 → 2.461 | 17.04% |
| [Independent development](independent-s-final-dev.json) | 8/8 | 32.12% | 31.04–35.58% | 2.380 → 1.602 | 2.764 → 1.838 | 3.257 → 2.357 | 19.45% |
| [Independent confirmation](independent-s-final-held.json) | 8/8 | 31.94% | 30.97–32.57% | 2.365 → 1.598 | 2.675 → 1.832 | 3.494 → 2.575 | 19.08% |

The unmodified-clock guard reproduced the fixed digest. The read during a concurrent
commit still returned the old snapshot and the next read still saw the new record.

## Local clock and test coverage

Reviewers checking recovery behavior should separate host-clock failures from the controlled
timing runs. In a local Linux run at `49fa314`, 2,851 tests passed, 15 failed, seven were
skipped and eight failed during setup. The scratch interpreter lacked pip and ensurepip.
One wheel test and eight bundle setup errors concerned packaging. Of the other 14 tests,
13 passed on each of main and `620fc53` in a paired rerun. The two failing cases differed.
[GitHub Linux](https://github.com/lazarevtill/Morgan/actions/runs/52993025013/job/164080148215)
passed 2,874 tests with seven skips on `49fa314`.

In a separate panel at `6cd0dd0`, 140 of 141 tests passed locally. The CLI revalidation
check refused a preview. A single isolated rerun passed on both main and this revision.
In a paired control, both refused observations one microsecond or six seconds earlier and
accepted equal or later observations. The failed run did not record those timestamps.
A backwards step is a possible explanation. Keep the original refusal and require clean CI.
