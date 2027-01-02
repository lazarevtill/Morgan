# Isolated revision lookups fell short of the recall cost threshold

Memory maintainers should keep the existing family lookup. On the four primary workloads,
first lookups of isolated roots accounted for **20.63%** of recall time on CPU 4 and
**20.70%** on CPU 9. Both missed the [required 30% mean](protocol.md). Both modes at
512 events also missed the 20% minimum per workload. We stopped before implementing
a fast path and left seed 10957 unused.

The next two studies tested [rowid reuse](reuse.md) and [bounded text IDs](bounded.md).
Both retained the original reader. See the [wave decisions](wave.md) for the common
baseline, other trials and ranked follow-ups.

| Hypothesis | Owner | Baseline | Candidate | Dataset | Quality delta | Cost delta | Security | Independent reproduction | Decision | Evidence | Next step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Isolated roots account for at least 30% of recall time | Memory | `9226100f` | Timed family calls, unchanged logic | Synthetic histories, seed 4199 | Ordered payloads and abstentions matched | 20.63% share, no speedup measured | Scoped eligibility and lineage checked | 20.70%, same three failures | Reject fast path | [CPU 4](cpu-4.json), [CPU 9](cpu-9.json) | Retain the resolver |

## Where recall spent time

Performance reviewers can compare complete `MemoryGate.recall` calls with the share spent
in uncached `RevisionResolver.family` lookups for a stored root with no parents or other
members. Membership includes future and inactive events in the same owner and project.
The runner subtracted the median cost of 10,001 adjacent clock readings per timed lookup,
flooring at zero. Share is the median of eight instrumented block fractions.

Each row gives nearest-rank latencies in milliseconds over all 384 plain calls, using
the ceiling of count times percentile. The last two columns divide instrumented by plain
medians of block totals and block p95s. All stayed under the 1.10 instrumentation limit.

| CPU | Scoped events | Mode | Share | p50 ms | p95 ms | p99 ms | Total ratio | p95 ratio |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 64 | keyword | 22.64% | 1.175 | 1.806 | 21.504 | 0.934 | 0.945 |
| 4 | 64 | hybrid | 28.52% | 2.274 | 2.847 | 3.531 | 0.971 | 0.967 |
| 4 | 512 | keyword | 15.70% | 2.417 | 3.126 | 3.391 | 0.993 | 0.976 |
| 4 | 512 | hybrid | 15.67% | 4.889 | 5.752 | 6.060 | 1.007 | 1.007 |
| 4 | 4096 | keyword | 3.58% | 12.540 | 15.985 | 18.416 | 0.987 | 0.972 |
| 4 | 4096 | hybrid | 3.13% | 25.966 | 31.118 | 34.865 | 1.011 | 1.028 |
| 9 | 64 | keyword | 22.52% | 1.165 | 1.704 | 18.189 | 1.056 | 1.035 |
| 9 | 64 | hybrid | 28.45% | 2.301 | 2.811 | 3.374 | 1.013 | 0.994 |
| 9 | 512 | keyword | 15.89% | 2.460 | 3.131 | 3.431 | 0.995 | 0.993 |
| 9 | 512 | hybrid | 15.94% | 4.907 | 5.995 | 6.815 | 1.003 | 1.010 |
| 9 | 4096 | keyword | 3.51% | 12.910 | 16.084 | 17.746 | 0.985 | 0.954 |
| 9 | 4096 | hybrid | 3.19% | 26.085 | 31.402 | 36.719 | 0.973 | 0.950 |

The 64-event keyword runs each included eight calls above 10 ms. We retained them,
including maxima of 36.911 and 27.428 ms. The cause of the long tail remains unknown.
The mean weights both modes at 64 and 512 events equally. At 4,096 events the separate
scale checks attributed less than 4% to these lookups. Even a successful shortcut
would spend time establishing that a root has no other members.

## Replay and limits

Benchmark engineers can use the [runner](../../../tests/benchmarks/family_cost.py)
to repeat the comparison on Linux. Each CPU alternated eight pairs of fresh workers.
Each worker warmed up eight times per row and repeated 16 queries three times, giving
768 warmups and 4,608 measured recalls per CPU. The top-eight queries cover broad,
selective, historical and absent terms with overlapping owner and project distractors.
Hybrid mode uses `FakeEmbedder(16)`. These repeated synthetic cases cannot estimate
semantic relevance, model latency or the distribution of real requests.

Use [development dependencies](../../../CONTRIBUTING.md), Python 3.12.3, SQLite
3.45.1 and sqlite-vec 0.1.9. Run from a full clone with the environment activated.
Both runs used Ubuntu on WSL on the same Ryzen AI Max+ 395. Whole-process measurements
from GNU time were 52.37 s and 62,740 KiB maximum RSS on CPU 4, then 53.52 s and
62,612 KiB on CPU 9. Compare answer and input digests across runs. Timings will vary.

```bash
set -eu
work=$(mktemp -d)
git worktree add --detach "$work/src" b393a4b540d3ecdb79eacd5a177d850e859d7557
(
  cd "$work/src"
  for cpu in 4 9; do
    run=$work/run-$cpu
    mkdir -p "$run"/{home,config,data,tmp}
    env -i PATH="$PATH" PYTHONPATH="$PWD" PYTHONHASHSEED=0 OMP_NUM_THREADS=1 \
      HOME="$run/home" XDG_CONFIG_HOME="$run/config" MORGAN_DATA_DIR="$run/data" \
      TMPDIR="$run/tmp" /usr/bin/time -v timeout 600 taskset -c "$cpu" \
      python -B -m tests.benchmarks.family_cost > "$work/cpu-$cpu.json"
  done
)
git worktree remove "$work/src"
echo "$work"
```

## Rebuilding after a squash

Maintainers with only the merged report can recreate all three runners on the recorded
base. From the full Git checkout containing this report, run the following instead of
the first three Bash lines above. The new local commit has its own identity. Its memory
package tree and four source files must match the measurements. Then continue at the
opening parenthesis, substituting the appropriate module and output name for each study.

```bash
set -eu
work=$(mktemp -d)
report=$(git rev-parse HEAD)
git worktree add --detach "$work/src" 9226100f5596468749b3f58f12690eca59c704ae
(
  cd "$work/src"
  git restore --staged --worktree --source="$report" -- \
    tests/benchmarks/{family_cost,eligibility_reuse,bounded_eligibility}.py
  git -c user.name=Replay -c user.email=replay@example.invalid \
    commit -qm 'Restore the measured recall runners'
  test "$(git rev-parse HEAD:morgan_brain)" = 5748509d27dc91e2bedda633afb2a0568148e0f2
  cd tests/benchmarks
  sha256sum --check <<'HASHES'
17dd96ec29f293dda399a945a39586c3e566fb74ef8558923f45e2670ea8b174  scoped_recall.py
e0386bf40560a26b533dbbb3f68376573eebad4af263475ce27676f084e34013  family_cost.py
a0073ce54859bd4a170218cc6d6ee1d5049e5f8d98aaf2c94b25aba9c069942d  eligibility_reuse.py
b9098c74dac4ee5ddcec2fedee4c5370850615cbec6916f51d3ff713fd82a994  bounded_eligibility.py
HASHES
)
```
