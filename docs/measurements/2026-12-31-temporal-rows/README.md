# Reject cursor iteration for temporal facts

Maintainers comparing recall costs can use this development result to see why reducing
temporary row storage did not justify a production change. Iteration lowered peak traced
Python allocation by **11.64%** and increased untraced p95 latency by **25.10%**.

| Hypothesis | Owner | Baseline | Candidate | Dataset | Quality delta | Cost delta | Security | Independent reproduction | Decision | Evidence | Next step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| G, release raw rows earlier | Storage | `6293b51` | `aecf967` | 384 active facts per owner and project | Identical ordered replies and exact evidence | 213,163.5 fewer peak bytes, p95 up 25.10% | No regression observed in focused checks | Receipt rescored only | Reject | [Raw blocks](g-dev.json) | Retain `fetchall()` |

## Development gates

Reviewers can compare the [frozen rules](protocol.md) with the eight alternating pairs of fresh
processes. Each arm measured 192 traced and 192 untraced recalls across 24 queries per block.
Two warmups per mode and two controls per process are outside the measurements. Seed 2081
generated synthetic rows for two owners across three projects. Retrieval was keyword-only at k=8.

| Measure | Required | Observed | Result |
| --- | --- | --- | --- |
| Median paired peak reduction | ≥15% | 11.638% | Fail |
| Wins and lower 95% bound | ≥7/8 and positive | 8/8, interval 11.636–11.640% | Pass |
| Named and all projects | ≥20% each | 20.68% and 21.24% | Pass |
| Named plus personal | Positive | 11.64% | Pass |
| Broad and unrelated | ≥15% each | 9.28% and 11.81% | Fail |
| Median untraced block total | ≤10% increase | 396.29 to 423.52 ms, up 6.87% | Pass |
| Median untraced block p95 | ≤10% increase | 24.51 to 30.66 ms, up 25.10% | Fail |

The median block peak fell from 1,831,548 to 1,618,384.5 bytes. The primary statistic compares
each pair's median per-query peak. The interval resamples whole pairs 10,000 times and describes
repeatability on one host. The combined scope retains one project's facts while fetching the
other. Both arms still build all validated facts before
matching. The trace excludes native SQLite allocations and cannot establish process RSS savings.

The focused panel passed 109 tests. Separate checks on both arms covered retained validation
errors, rollback and three checkpoints. The timing receipt records response and evidence hashes.
An independent reviewer rescored the receipt. Development failure stopped the experiment before
independent timing or confirmation. The confirmation-only 1 MiB gate remains untested.

## Reproduce the development comparison

Engineers auditing the decision can reconstruct the two trees from a Linux checkout in WSL2.
Use the [development environment](../../../CONTRIBUTING.md) and host settings in the protocol.
Run from the repository root on an idle CPU. The script assumes CPU 4 is available.
The protocol commit was `97d6442dd24cbbb4ea973e6d22e971c433b9c261`. The measured candidate
was `aecf967d6a2005a9f8b1b18c3c0b6037e50dc7cf`. The temporary commit will have a new ID.
Check its production and test trees against the original before timing.

```bash
set -eu
base=6293b51420f7e36554d40e276e5dc9274c2d8455
record=$PWD/docs/measurements/2026-12-31-temporal-rows
work=$(mktemp -d)
candidate=a87fe3d41a39c5344a46b9322757bc6e8caffb40c5a9397296c0b7b2bbccdb21
inputs=d5c06f0dc4a76208473215f7915edac55667c81e7553acd0df1c36d6347b3243
program=3ae1f5a7e655fb93932da91feb20c1332b35aab3e185955067fbc6a705845642
echo "$candidate  $record/candidate.diff" | sha256sum -c -
echo "$inputs  $record/workload.patch" | sha256sum -c -
git worktree add --detach "$work/main" "$base"
git worktree add --detach "$work/cursor" "$base"
git -C "$work/cursor" apply --index "$record/candidate.diff"
git -C "$work/cursor" -c user.name=Replay -c user.email=replay@example.test commit -qm "Reconstruct temporal cursor experiment"
test "$(git -C "$work/cursor" rev-parse HEAD:morgan_brain)" = 17a05900e4b40ec48e085fd88dd719267f5b7d3c
test "$(git -C "$work/cursor" rev-parse HEAD:tests)" = f7f289d452212c5642f008673e76a0a710ee5eae
runner=tests/benchmarks/fact_projection.py
mkdir -p "$work/tests/benchmarks"
cp "$work/main/$runner" "$work/$runner"
git -C "$work" apply --whitespace=error "$record/workload.patch"
echo "$program  $work/$runner" | sha256sum -c -
PYTHONHASHSEED=0 taskset -c 4 python -B "$work/$runner" --dev "$work/main" "$work/cursor" > "$work/g-dev.json"
git worktree remove "$work/cursor"
git worktree remove "$work/main"
echo "$work/g-dev.json"
```
