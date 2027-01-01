# Cost of annotating events after the eighth hit

Recall maintainers can use this result to decide whether to skip late revision annotations.
**Reject the optimization.** On the two original runs, even the upper estimates for all
annotations stayed below 2.5% against a [20% threshold](protocol.md). One subsequent
[replay](#a-replay-exceeded-the-overhead-limit) failed a timing check. We kept every
record check and made no runtime change. See the [wave report](wave.md) for related results.

| HYPOTHESIS | OWNER | BASELINE | CANDIDATE | DATASET | QUALITY DELTA | COST DELTA | SECURITY | INDEPENDENT REPRODUCTION | DECISION | EVIDENCE | NEXT STEP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Late annotations account for 20% of recall | Memory | Annotate eligible events | Measure calls after eight | Six synthetic workloads | Ordered answers matched | 1.13% primary time share | Scope, lineage and eligibility checked | Separate operator measured 1.14% | REJECT | [CPU 4](cpu-4.json) and [CPU 9](cpu-9.json) | Keep full validation and annotation |

## What the measurement covers

Engineers can use the [driver](annotate.py.txt) to distinguish reading records from attaching
revision metadata. Stopping reads after eight eligible hits could hide a later decoding or
validation error. The narrower proposal would skip only the final `RevisionResolver.annotate`
calls after the eighth on each resolver. Full ranking, reads, project checks, family lookups
and leaf checks would remain. The measurements estimate time spent, with no measured speedup.

Using [the family fixtures][family] at seed 4199, each workload included 32 other-user and
32 other-project distractors. Each worker ran eight warmups and three passes over 16 top-eight
requests per workload. Eight alternating pairs of plain and instrumented workers yielded
384 measured recalls per arm per row, 4,608 per CPU. Hybrid used `FakeEmbedder(16)`.
Both runs matched the original corpus, query, lineage and answer hashes, including ordered
records and abstentions. Rescoring reproduced both summaries.

## Time shares and latency

Reviewers can compare each CPU separately using the recorded block samples. Each share is
the median fraction of block recall time spent annotating. Each worker estimated clock cost
from 10,001 adjacent clock pairs and subtracted the median per invocation, flooring at zero.
The four 64- and 512-event medians carry equal weight. The 4,096-event rows test scale.
Each 95% interval uses 10,000 paired block draws shared across workloads, seed 301.

| CPU | All annotations | 95% interval | After eight | 95% interval |
| --- | --- | --- | --- | --- |
| 4 | 2.31% | 2.29–2.47% | 1.13% | 1.12–1.25% |
| 9 | 2.33% | 2.28–2.45% | 1.14% | 1.10–1.25% |

Counts and shares show all annotations / those after eight. Latencies show pooled p50, p95 and
p99. Instrumented to plain ratios of median block totals and block p95s stayed within 1.10.
We retained the long keyword p99 at 64 events.

| CPU | Events and mode | Calls | Share % | Plain ms | Instrumented ms | Total / p95 ratios |
| --- | --- | --- | --- | --- | --- | --- |
| 4 | 64 keyword | 3240 / 1536 | 2.24 / 0.86 | 1.118 / 1.671 / 17.350 | 1.068 / 1.676 / 16.841 | 1.006 / 1.017 |
| 4 | 64 hybrid | 8256 / 5184 | 3.49 / 2.03 | 2.099 / 2.565 / 2.778 | 2.120 / 2.552 / 2.694 | 1.021 / 1.027 |
| 4 | 512 keyword | 3384 / 1536 | 1.73 / 0.59 | 2.231 / 2.878 / 3.054 | 2.226 / 2.804 / 2.935 | 1.012 / 1.010 |
| 4 | 512 hybrid | 9456 / 6384 | 1.81 / 1.05 | 4.550 / 5.550 / 5.888 | 4.538 / 5.321 / 5.667 | 1.019 / 1.037 |
| 4 | 4096 keyword | 3936 / 1920 | 0.39 / 0.15 | 12.021 / 16.568 / 21.441 | 11.868 / 14.324 / 15.535 | 0.999 / 0.957 |
| 4 | 4096 hybrid | 10080 / 7008 | 0.47 / 0.27 | 24.378 / 30.690 / 34.615 | 25.422 / 30.577 / 33.582 | 1.031 / 1.023 |
| 9 | 64 keyword | 3240 / 1536 | 2.30 / 0.87 | 1.188 / 1.844 / 19.523 | 1.063 / 1.570 / 15.161 | 0.964 / 0.989 |
| 9 | 64 hybrid | 8256 / 5184 | 3.47 / 2.01 | 2.197 / 2.909 / 4.021 | 2.132 / 2.513 / 2.663 | 0.957 / 0.917 |
| 9 | 512 keyword | 3384 / 1536 | 1.70 / 0.58 | 2.350 / 3.267 / 4.577 | 2.231 / 2.714 / 2.808 | 0.956 / 0.952 |
| 9 | 512 hybrid | 9456 / 6384 | 1.84 / 1.09 | 4.715 / 6.109 / 6.531 | 4.411 / 5.031 / 5.137 | 0.939 / 0.932 |
| 9 | 4096 keyword | 3936 / 1920 | 0.39 / 0.15 | 11.911 / 15.391 / 22.568 | 11.167 / 13.031 / 13.379 | 0.934 / 0.926 |
| 9 | 4096 hybrid | 10080 / 7008 | 0.42 / 0.25 | 24.456 / 30.480 / 34.921 | 23.169 / 26.131 / 28.815 | 0.936 / 0.914 |

## A replay exceeded the overhead limit

Performance reviewers should exclude the extra run on [CPU 4](replay-4.json) from speed
estimates. While verifying the recipe, we observed a 1.152 ratio of median block p95s
at 4,096 events with keyword retrieval. This exceeds 1.10 and invalidates that run.
[CPU 9](replay-9.json) passed, with a 2.36% share for all annotations and 1.17% after eight.
All four runs matched the same answer hashes. We kept both replays separate and stopped
timing. The original screening decision stands. Reproducing timing within the overhead
limit on every run remains an open problem.

## Replay and limits

Reproducers need a Linux checkout containing the report and pinned [#202][pr] commit, active
[development dependencies](../../../CONTRIBUTING.md), CPython 3.12.3, SQLite 3.45.1 and
sqlite-vec 0.1.9. The memory package tree matches main at
`d046439ec52519357627ae08ec51989b933b0056`. Bash verifies the [hashes](files.sha256) first.

```bash
set -euo pipefail
umask 077
study=$PWD/docs/measurements/2027-01-01-annotation-cost
(cd "$study" && sha256sum -c files.sha256)
work=$(mktemp -d)
git worktree add --detach "$work/src" 8b867cdcc733e386f52f1ce27e914e1a5bf7dfc6
(
  cd "$work/src"
  test "$(git rev-parse HEAD:morgan_brain)" = 5748509d27dc91e2bedda633afb2a0568148e0f2
  for cpu in 4 9; do
    run=$work/run-$cpu
    mkdir -p "$run"/{home,config,data,tmp}
    run_annotation_trial() {
      env -i PATH="$PATH" PYTHONPATH="$PWD" PYTHONHASHSEED=0 PYTHONNOUSERSITE=1 \
        HOME="$run/home" XDG_CONFIG_HOME="$run/config" MORGAN_DATA_DIR="$run/data" \
        TMPDIR="$run/tmp" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
        /usr/bin/time -v timeout 600 taskset -c "$cpu" python -B "$study/annotate.py.txt" "$@"
    }
    run_annotation_trial --check
    run_annotation_trial > "$run/result.json"
  done
)
git worktree remove "$work/src"
echo "$work"
```

On one WSL2 Ryzen AI MAX+ 395 host, GNU time reported 58.65 s and 63,716 KiB peak RSS on
CPU 4, then 50.10 s and 63,660 KiB on CPU 9. The driver's `CLOCK_BOOTTIME` intervals were
longer at 62.804 and 54.713 s. The discrepancy remains unexplained. The decision uses
`perf_counter_ns` within calls. These repeated synthetic requests cannot establish performance
on production traffic, model latency or retrieval quality.

[family]: https://github.com/lazarevtill/Morgan/blob/8b867cdcc733e386f52f1ce27e914e1a5bf7dfc6/tests/benchmarks/family_cost.py
[pr]: https://github.com/lazarevtill/Morgan/pull/202
