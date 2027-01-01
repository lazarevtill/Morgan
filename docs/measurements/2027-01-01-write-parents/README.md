# Keep the current resolver setup for writes

Storage maintainers should keep the existing write path. Skipping SQL setup saved
49.60% of CPU time on exact keyword replays, or 34.39 µs per call. The same change
raised the median block p95 for fresh writes by 14.42% and for corrections by 11.47%.
Each increase exceeded the [registered 10% limit](protocol.md) by itself. **Reject**
the prototype here. No product change or confirmation run followed.

## What the screen measured

Engineers interpreting the result can use the [driver](screen.py.txt) to separate
schema inspection from SQLite function registration. A is [unchanged Morgan][base].
P skips only the schema read. S also skips registering `morgan_effective_us`.
These substitutions applied only to the writer's resolver inside the benchmark.
All three used the same parent validator. Evidence reads used the normal resolver.

The [workload](workload.py.txt) starts with 512 synthetic events for two owners and
four project names, seed 37057. Each cell uses its own file-backed copy. After eight
warmups per cell, one worker measured 64 fresh stores, 64 exact replays, 64 atomic
turns and 16 single-parent corrections in each mode. Half the turns revalidated
four evidence records. Timing covers the whole gate call, excluding input preparation
and result checks. The vector control uses a 16-dimensional fake embedder.

All 24 workers agreed on the starting state, return values and final table digests,
including history and indexes. Replays made zero changes. Corrections retained their
parents and revision roots. The separate advancing-clock checks matched across arms.
They counted one write resolver for replay, two for a fresh store or correction
and four per turn. A turn with evidence used one further resolver for reads.

## Why the replay win did not qualify

Performance reviewers can check both promotion routes below. Keyword fresh writes
and turns each needed a 25% CPU saving. Both missed. Exact keyword replay cleared
its separate 30% and 20 µs requirements. Each qualifying row also needed at least
seven wins in eight pairs and a positive lower confidence bound. An increase over
10% in either median block CPU total or median block CPU p95 in any row ruled out
both routes. P served only to attribute costs.

| Mode | Call | S CPU saved, 95% interval | Wins / 8 | S CPU p95 change | S elapsed saved | P CPU saved |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Keyword | Fresh | 19.85% [8.74, 26.02] | 8 | **+14.42%** | 7.98% | 4.38% |
| Keyword | Replay | 49.60% [47.51, 51.02] | 8 | −43.81% | 49.12% | 22.23% |
| Keyword | Turn | 17.22% [14.39, 20.33] | 8 | −25.44% | 12.99% | 6.67% |
| Keyword | Correction | 18.81% [10.44, 25.91] | 8 | **+11.47%** | 10.59% | 9.38% |
| Fake 16 | Fresh | 19.95% [12.21, 31.13] | 7 | −24.63% | 13.34% | 3.75% |
| Fake 16 | Replay | 50.60% [49.67, 52.27] | 8 | −48.18% | 50.16% | 18.35% |
| Fake 16 | Turn | 18.74% [15.45, 20.43] | 8 | −8.83% | 14.77% | 4.66% |
| Fake 16 | Correction | 18.04% [8.62, 23.77] | 7 | −32.55% | 11.57% | 6.28% |

Savings are median paired reductions from A. Intervals resample whole pairs
10,000 times with seed 301. The p95 column compares each arm's median of eight
nearest-rank block p95s. For keyword fresh stores this went from 1,198.78 to
1,371.67 µs and for corrections from 1,385.46 to 1,544.43 µs. With just 16
corrections, each block p95 is its slowest call. These results enforce the
stopping rule without establishing that tail costs will recur on other hosts.
The [receipt](wr4.json) also reports pooled p50, p95 and p99 for CPU and elapsed
time in nanoseconds. Pooled percentiles do not enter the veto.

## Recheck the decision or run a new screen

Reviewers can verify the [original receipt](wr4.json) with Python 3.12 alone.
From this directory, run the [independent verifier](verify.py.txt) on the files
with LF line endings. It checks the input file hashes, counts and digests and
recomputes every score from the raw timers. Expect `advance` to be false and
vetoes for `keyword/fresh` and `keyword/correction`. This independently checks
the arithmetic on one measurement run. No second operator repeated the timing.

```sh
python -I -B verify.py.txt wr4.json
```

The [frozen driver][driver] recorded 9,984 calls across eight triples of fresh
processes, 416 calls per process. The operator recorded 33.77 s and 58,388 KiB peak
resident memory on WSL Linux, AMD Ryzen AI Max+ 395, logical CPU 4, CPython 3.12.3,
SQLite 3.45.1 and sqlite-vec 0.1.9. A run allows one CPU, 512 MiB RAM, 100 MiB
scratch and ten minutes. It needs no GPU, model, user data or provider.

For a new timing, set `BASE` to a clean checkout of
`d046439ec52519357627ae08ec51989b933b0056` and activate an isolated environment
with [Morgan's development dependencies](../../../CONTRIBUTING.md). Start in this
report directory. The first command after setup uses the original scorer. The next
two generate and check a fresh receipt in a temporary directory. Times will vary.

```sh
(
set -eu
report="$PWD"
cd "${BASE:?Set BASE to the pinned checkout}"
export PYTHONPATH="$PWD" PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
HOME=$(mktemp -d)
export HOME XDG_CONFIG_HOME="$HOME/config" MORGAN_DATA_DIR="$HOME/data" TMPDIR="$HOME"
python -B -P "$report/screen.py.txt" --rescore "$report/wr4.json"
taskset -c 4 python -B -P "$report/screen.py.txt" --run > "$HOME/new.json"
python -B -P "$report/screen.py.txt" --rescore "$HOME/new.json"
printf 'Timing receipt in %s/new.json\n' "$HOME"
)
```

[base]: https://github.com/lazarevtill/Morgan/tree/d046439ec52519357627ae08ec51989b933b0056
[driver]: https://github.com/lazarevtill/Morgan/tree/aea93c50352a531f51af3a7cb779a4565a4ee7b6/docs/measurements/2027-01-01-write-parents
