# Seeking between re-embedding batches

Storage maintainers should **reject [B][candidate]**. Both operators saw faster offline
rebuilds. When all vectors were already present, CPU 9 exceeded both limits for a slowdown
on both clocks. That single control stopped the study under the [frozen protocol](protocol.md).
Confirmation stayed closed.

[A][base] includes [#239][repair], which handles concurrent erasure and model changes.
B builds on that repair. It seeks past the previous batch while the SQLite change counters
remain consistent and falls back to the original search. The final locked check remains.
This decision covers only the added cursor, archived on `lab/stage-seek-6488b863`.

## Rebuild and backfill

Operators estimating local maintenance costs can compare a forced rebuild (`all`) and a
first index (`backfill`), each with 8,192 synthetic records and 32-dimensional hash vectors.
Both totals run from the verified snapshot operation through database close. A and B are
median milliseconds. Changes are medians of paired differences and percentages relative
to A, calculated separately. Negative means faster. Intervals resample eight paired blocks
10,000 times.

| CPU | Workload | Clock | A (ms) | B (ms) | Change | 95% interval (%) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 4 | all | Elapsed | 859.24 | 328.60 | −530.67 ms / −62.14% | −64.60 to −56.44 |
| 4 | all | Process | 841.23 | 309.88 | −530.11 ms / −63.43% | −65.57 to −58.17 |
| 4 | backfill | Elapsed | 805.89 | 326.56 | −481.78 ms / −60.97% | −64.15 to −58.12 |
| 4 | backfill | Process | 790.60 | 309.17 | −482.13 ms / −62.53% | −65.27 to −59.48 |
| 9 | all | Elapsed | 1200.70 | 361.06 | −683.78 ms / −65.34% | −77.32 to −61.93 |
| 9 | all | Process | 1178.43 | 341.64 | −684.38 ms / −66.24% | −78.34 to −63.23 |
| 9 | backfill | Elapsed | 1106.08 | 346.01 | −772.83 ms / −70.13% | −74.59 to −64.30 |
| 9 | backfill | Process | 1086.34 | 326.48 | −772.06 ms / −71.11% | −75.53 to −65.66 |

Both clocks improved in all eight pairs per workload and operator. The diagnostic runs
counted 14,863,389 → 220,712 SQLite instructions attributed to batch selection in each
case. This count excludes work inside extension code. The [CPU 4](dev-4-score.json) and
[CPU 9](dev-9-score.json) scores also give the narrower time inside `reembed`, called core
below. With eight pairs, p95 and p99 both select the maximum.

## Why the controls stopped promotion

Reviewers can check the veto across four workloads. A total slowdown exceeding **both 10%
and 5 ms** on either clock is sufficient. Core times help locate the cost. The no-work
case (`noop`) still verifies the model and runs maintenance. It submits no documents.

| CPU | Control | Total elapsed | Total process | Core elapsed | Core process |
| --- | --- | ---: | ---: | ---: | ---: |
| 4 | small | +1.24 ms / +5.20% | +0.47 ms / +2.86% | +0.55 ms / +4.86% | +0.38 ms / +4.53% |
| 4 | sparse | −6.75 ms / −5.96% | −9.09 ms / −9.41% | −11.13 ms / −21.53% | −11.77 ms / −24.45% |
| 4 | noop | +0.83 ms / +0.91% | +0.18 ms / +0.08% | +0.53 ms / +2.37% | +0.73 ms / +3.99% |
| 4 | wide | −11.91 ms / −3.17% | −10.44 ms / −2.94% | −13.51 ms / −3.90% | −11.97 ms / −3.58% |
| 9 | small | +0.03 ms / +0.13% | +0.33 ms / +1.94% | +0.61 ms / +5.00% | +0.53 ms / +5.49% |
| 9 | sparse | −13.23 ms / −10.13% | −14.70 ms / −12.88% | −15.24 ms / −25.08% | −15.63 ms / −27.49% |
| 9 | noop | +10.93 ms / +12.08% | +9.68 ms / +13.26% | +4.83 ms / +19.53% | +4.73 ms / +22.42% |
| 9 | wide | −3.09 ms / −0.68% | +2.29 ms / +0.42% | −5.41 ms / −1.25% | +1.04 ms / +0.13% |

On CPU 9 the paired median change outside the core was +6.10 ms elapsed and +6.21 ms
process time, computed from each run's total minus core. Medians need not add. No-work
selection took the same 114,718 instructions in both arms. Total measured SQLite instructions
rose from 500,282 to 500,295. The intervals for the total changes spanned −3.24% to +88.52%
elapsed and −5.65% to +88.97% process time. The cause of the slowdown is uncertain.

Both operators checked the same inputs and results across arms. The five
[order and recovery checks](sequence.md) matched the [saved receipt](sequence.json) on B.
Two operators on one host give repeated observations of the same workload. These data cannot
predict provider latency, CLI startup costs or the frequency of maintenance in use.

## Recheck the decision without timing

Independent reviewers can rescore [CPU 4](dev-4.jsonl) and [CPU 9](dev-9.jsonl) from
the root of this report's checkout. The [drivers][drivers], [decision rules][protocol]
and [scorer][scorer] were pinned before the paired runs. Use Bash, Python 3.12.3 and
LF files with assertions enabled. Expect an empty failure list on CPU 4 and two no-work
failures on CPU 9. The scorer exits successfully when it reports a timing veto.

```bash
set -euo pipefail
d=$PWD/docs/measurements/2027-01-01-stage-cost
a=83579f02bea8a92e231df99f4bde61dfb7363764
b=6488b863c40ed1a881beae32a1a03f72cfbbd076
for cpu in 4 9; do
  python -B -I "$d/score.py.txt" dev "$cpu" "$b" "$d/dev-$cpu.jsonl" |
    cmp - "$d/dev-$cpu-score.json"
done
```

## Collect new development timings

Benchmark engineers can use the same shell with clean, detached checkouts `A` and `B`
at absolute paths. Use the [protocol environment](protocol.md#procedure-and-decision)
and run one operator at a time. Compare fixture hashes with the [first](dev-manifest-4.json)
and [second](dev-manifest-9.json) manifests. Timing and memory vary. Keep all blocks.

```bash
test "$(git -C "$A" rev-parse HEAD)" = "$a"
test "$(git -C "$B" rev-parse HEAD)" = "$b"
umask 077
for cpu in 4 9; do
  work=$(mktemp -d)
  run() (
    cd "$1"
    shift
    env -i PATH="$PATH" HOME="$work" TMPDIR="$work" XDG_CONFIG_HOME="$work/config" \
      MORGAN_DATA_DIR="$work/data" PYTHONPATH="$PWD" PYTHONHASHSEED=0 PYTHONNOUSERSITE=1 \
      OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
      taskset -c "$cpu" python -B -P "$d/bench.py.txt" "$1" dev "$work/dev" "${@:2}"
  )
  run "$A" prepare > "$work/manifest.json"
  cells=(all backfill small sparse noop wide)
  for i in -1 {0..7}; do
    mode=run
    block=$i
    if (( i < 0 )); then
      mode=steps
      block=0
    fi
    pos=$((block % 6))
    arms=("$A" "$B")
    if (( (block + (cpu == 9)) % 2 )); then
      arms=("$B" "$A")
    fi
    for arm in "${arms[@]}"; do
      run "$arm" "$mode" "${cells[@]:pos}" "${cells[@]:0:pos}" >> "$work/dev.jsonl"
    done
  done
  python -B -I "$d/score.py.txt" dev "$cpu" "$b" "$work/dev.jsonl" > "$work/score.json"
  echo "$work"
done
```

[base]: https://github.com/lazarevtill/Morgan/tree/83579f02bea8a92e231df99f4bde61dfb7363764
[candidate]: https://github.com/lazarevtill/Morgan/tree/6488b863c40ed1a881beae32a1a03f72cfbbd076
[repair]: https://github.com/lazarevtill/Morgan/pull/239
[drivers]: https://github.com/lazarevtill/Morgan/commit/bd5db63b8394a0e9a8ed9027383047bd50a1be14
[protocol]: https://github.com/lazarevtill/Morgan/commit/01e76907c1455e70864b5b8f55e17b139d232f44
[scorer]: https://github.com/lazarevtill/Morgan/commit/cbb8a3b6f93ccf1222e0bec9446b9ce95e6cfe44
