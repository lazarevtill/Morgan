# Should strict chat check history size before rendering?

Maintainers should **reject the early UTF-8 check** and keep the existing packer.
The candidate saved about 71% of peak traced Python allocation on large ASCII history and
73% on Cyrillic. All four short-history timing checks failed on CPU 4. The independent CPU 9
run passed those checks. The [frozen protocol][frozen] requires both operators to pass.
Confirmation stayed closed. Neither experimental branch is proposed for integration.

## Short-history cost

Reviewers can check the veto in the [CPU 4 scores](dev-4-score.json) and [CPU 9
scores](dev-9-score.json). [A][a] renders and measures the request. [B][b] discards
history first if the UTF-8 lengths of its contents alone exceed the byte limit.
Otherwise B keeps the exact request check. Empty history and ten messages totaling
960 ASCII bytes exercise the path where early rejection cannot help.

Each operator ran six blocks with all three arms in each block. Per arm and case,
each process timed 32 complete strict turns after three warmups, giving 192 observations
per operator. The p95 is the 31st smallest time in each process. Each row reports the
medians of six paired differences and ratios for B against A. Growth above **both
10% and 100 µs** in either statistic vetoes B.

| CPU | History | Statistic | B − A | Relative change | Six-block range | Veto |
| --- | --- | --- | ---: | ---: | ---: | --- |
| 4 | Empty | Mean | +364 µs | +10.80% | −21.61% to +94.14% | Yes |
| 4 | Empty | p95 | +637 µs | +16.89% | −18.97% to +179.96% | Yes |
| 4 | Short | Mean | +584 µs | +15.71% | −14.62% to +70.72% | Yes |
| 4 | Short | p95 | +462 µs | +10.65% | −11.24% to +177.93% | Yes |
| 9 | Empty | Mean | −167 µs | −6.04% | −21.04% to +24.46% | No |
| 9 | Empty | p95 | −247 µs | −8.20% | −13.66% to +50.90% | No |
| 9 | Short | Mean | −98 µs | −3.25% | −18.14% to +13.96% | No |
| 9 | Short | p95 | −216 µs | −5.64% | −13.90% to +12.91% | No |

Every range crosses zero. Leaving out one block at a time moved CPU 4's short-history
p95 median growth between 9.72% and 11.59%. These are sensitivity checks on one host.
The sample cannot attribute the slowdown to the encoding or justify overriding the veto.

## Peak Python allocation

Operators can compare the traced peak during `Chat.ask_evidence`, including persistence,
in the [first](dev-4.jsonl) and [independent](dev-9.jsonl) runs. Each process traced
one turn per large input. The table reports median paired reductions in bytes and
percentages. ASCII used 327,680 bytes and Cyrillic 393,216 bytes across ten rows.

| CPU | History | Bytes saved vs A | Saving vs A | Six-block range vs A | Saving vs C |
| --- | --- | ---: | ---: | ---: | ---: |
| 4 | ASCII | 1,030,142.5 | 70.89% | 70.87% to 70.90% | 0.07% |
| 4 | Cyrillic | 1,333,942 | 72.55% | 72.52% to 72.56% | 72.55% |
| 9 | ASCII | 1,030,064 | 70.88% | 70.87% to 70.91% | 0.02% |
| 9 | Cyrillic | 1,333,782 | 72.54% | 72.53% to 72.56% | 72.54% |

B cleared 20% and 262,144 bytes against A on both cases, plus 20% against the
[code point control C][c] on Cyrillic. C detected excess ASCII, but the Cyrillic
text had fewer characters than the byte limit. All arms still read the scoped history.
The trace excludes fixture creation and native SQLite memory. Median peak process RSS
rose from 67,180 to 68,110 KiB on CPU 4 and from 67,140 to 68,080 KiB on CPU 9.
The synthetic counter, fixed evidence and local SQLite fixture cannot measure model
costs, production workload frequency or answer quality.

## Correctness and malformed history

Storage reviewers can compare the [28 strict turns and restart checks](controls.md).
All three arms matched [the reference](controls.json), including overlapping evidence
and a malformed tail after the ten-row fixture. All 36 benchmark processes also agreed
on their 11 deterministic checks, including count requests and persisted state.

A supplemental in-memory test used a single long ASCII message followed by an
unpaired surrogate. A and B raised `UnicodeEncodeError` before another count.
C discarded the history without detecting the malformed text. The test driver
raised `ValueError` on that behavior. Character counting cannot replace validation.
This probe bypasses SQLite, which cannot store that malformed string.

## Replay

Reproducers can rescore the saved measurements first. Use Bash at this report's root
with the Python 3.12 environment in the [protocol](protocol.md). The [tool revision][tools]
pins the [driver](bench.py.txt), [scorer](score.py.txt) and [controls](controls.py.txt).
A successful scoring command means the data passed validation. The stored `passed`
values are false for CPU 4 and true for CPU 9.

```bash
set -euo pipefail
umask 077
d=$PWD/docs/measurements/2027-01-01-history-wire
for cpu in 4 9; do
  python -B -I "$d/score.py.txt" dev "$cpu" "$d/dev-$cpu.jsonl" |
    cmp - "$d/dev-$cpu-score.json"
done
```

To repeat the measurements, keep `d` set. Supply absolute paths `A`, `B` and `C` to
clean checkouts with LF files. The archived trial branches are `lab/history-utf8-de77b5c4`
and `lab/history-count-9419d7a7`. Run on the two logical CPUs separately. Timing varies.

```bash
test "$(git -C "$A" rev-parse HEAD)" = d046439ec52519357627ae08ec51989b933b0056
test "$(git -C "$B" rev-parse HEAD)" = de77b5c414b4ca11ab5e97e0304dd1eeb37c5034
test "$(git -C "$C" rev-parse HEAD)" = 9419d7a7a61638651f58a2950afa085a4683499d
out=$(mktemp -d)
trial() (
  cd "$1"
  shift
  tmp=$(mktemp -d "$out/run.XXXXXX")
  env -i HOME="$tmp" TMPDIR="$tmp" XDG_CONFIG_HOME="$tmp/config" \
    MORGAN_DATA_DIR="$tmp/data" PATH="$PATH" PYTHONPATH="$PWD" PYTHONHASHSEED=0 \
    PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    taskset -c "$cpu" python -B -P "$@"
)
for cpu in 4 9; do
  order=ABCACBBACBCACABCBA
  if [[ $cpu == 9 ]]; then order=ABCBACACBCABBCACBA; fi
  for ((i=0; i<18; i++)); do
    arm=${order:i:1}
    trial "${!arm}" "$d/bench.py.txt" dev "$arm"
  done > "$out/dev-$cpu.jsonl"
  python -B -I "$d/score.py.txt" dev "$cpu" "$out/dev-$cpu.jsonl" > "$out/score-$cpu.json"
done
echo "$out"
```

For the supplemental check, use the same shell and helper. The regular controls
must match on every arm. Only C should trigger the silent-drop assertion.

```bash
cpu=4
for arm in A B C; do
  trial "${!arm}" "$d/controls.py.txt" | cmp - "$d/controls.json"
  trial "${!arm}" - "$d/controls.py.txt" "$arm" <<'PY'
import asyncio, runpy, sys
driver = runpy.run_path(sys.argv[1])
overlap, histories = driver["overlap"], driver["histories"]
try:
    asyncio.run(overlap(histories()["single"], False))
except ValueError as error:
    assert sys.argv[2] == "C" and str(error) == "malformed history silently dropped"
else:
    assert sys.argv[2] in ("A", "B")
PY
done
```

[frozen]: https://github.com/lazarevtill/Morgan/blob/4f9010be606ba9407474cba062a7b06587e5e8c2/docs/measurements/2027-01-01-history-wire/protocol.md
[a]: https://github.com/lazarevtill/Morgan/tree/d046439ec52519357627ae08ec51989b933b0056
[b]: https://github.com/lazarevtill/Morgan/tree/de77b5c414b4ca11ab5e97e0304dd1eeb37c5034
[c]: https://github.com/lazarevtill/Morgan/tree/9419d7a7a61638651f58a2950afa085a4683499d
[tools]: https://github.com/lazarevtill/Morgan/tree/20ed70dbbe29089ed0601ff9977f09a7b8652447/docs/measurements/2027-01-01-history-wire
