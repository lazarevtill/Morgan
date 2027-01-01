# Detect a shorter replay without deleting evidence

Import maintainers can use this study to review [PR #232][pr]. **Accept D for review.**
On each synthetic panel, main silently skipped 72 shortened turns whose remaining pieces
all matched. D reported all 72 as content conflicts. Both kept the original evidence.
All 216 other cases per panel retained their expected behavior. This measures import
integrity on controlled examples. It gives no estimate of how often real exports change.

## What an importer can rely on

Operators can distinguish a shorter turn from a successful replay using the
[revised contract][contract]. After an exact match on every supplied piece, the importer
looks up the next deterministic piece ID through the gate for the same owner. A stored
import in the same project with a matching or empty legacy session triggers
`event identity conflict: content`. Earlier commits survive. No automatic erasure,
reattribution, migration or change to the split rules occurs.

A partial import can still resume. Without a completion marker an append looks like a
resumption. The check cannot see beyond a gap at the next ID or detect whitespace removed
by the splitter. Missing, empty and filtered turns do not request deletion or trigger
this check. A file preview counts eligible input and does not certify a successful import.

## What the controls caught

Reviewers can inspect the [protocol](protocol.md) and [fixture hashes](manifest.json).
Each seed crosses user and final assistant turns, two archive projects, three kinds of
piece boundary and immediate versus reopened storage. Each of those 24 groups has 12
cases. The two panels share structure. Their counts describe coverage.

| Panel | Main A | Final D | Silent prefix skips | Original tail pieces retained per arm |
| --- | ---: | ---: | ---: | ---: |
| Development 49721 | [216/288](A-dev.json) | [288/288](D-dev.json) | 72 → 0 | 144 |
| Confirmation 86143 | [216/288](A-confirmation.json) | [288/288](D-confirmation.json) | 72 → 0 | 144 |

Linux and Windows operators reproduced both panels at the final revision. The receipts
match those from timed D. In all 192 cases per arm that required no write, the serialized
database and change count stayed intact and there were no embedding or canary calls.
The 24 new turns and 72 resumptions accounted for all 240 synthetic embeddings and 96
canary calls per panel on each arm.

In the offline CLI, [main](A-guard.json) accepted a long turn followed by its shorter
duplicate and stored the next turn. [Final D](final-guard.json) stopped at the duplicate.
The original suffix remained searchable and a complete retry skipped both pieces.
The same guard checks legacy attribution, hidden turns and interruption by a committed
forget. A continuation under a different owner, project, origin or known session did
not cause a conflict.

The [hosted Linux run][ci] passed 2,934 tests and 10 subtests on CPython 3.12.16 in
665.05 seconds, with seven skips and two warnings. The focused local selection passed
333 tests on the final revision and again in combination with [PR #218][preview].
Broader local WSL runs had integration failures. The [local checks](local-checks.md)
retain the failures and clock observations. Their cause remains unproven.

## Why only D qualified

Storage maintainers can compare all three attempts against [main A][a]. [B](B-dev.json),
[C](C-dev.json) and [D](D-dev.json) each reached 288/288 on development. Only D reached
confirmation. A median paired increase in mean CPU or block p95 CPU rules out a
candidate if it exceeds both 10% and 100 µs per message.

- [B][b] added the continuation check. [Short exact replay](B-cost-4.json) on CPU 4
  cost 38.48% more, or 114.02 µs per message. **Reject.** A separate
  [collection trace](revision.md) suggests sensitivity to the measurement window. It does not
  establish the cause of every spike.
- [C][c] also skipped constructing a proposal on replay. Its short run rose by
  [41.47% and 107.98 µs](C-cost-4.json) on CPU 4 and [32.81% and 94.41 µs](C-cost-9.json)
  on CPU 9. Longer runs passed on [CPU 4](C-long-4.json) and [CPU 9](C-long-9.json).
  **Reject** on the short CPU 4 result. The [first CPU 9 long attempt](C-operator-9.json)
  aborted while starting a thread under a virtual address cap before scoring. The complete
  run monitored resident memory.
- [D][timed] kept B's check and [reused the erasure generation](one-read.md) verified
  in the same read transaction. It dropped C's change. The database still supplies
  the value. D does not cache generations across calls. **Accept** under the
  original CPU limits and the additional long controls.

For a one-piece exact replay, the [A](A-reads.json), [B](B-reads.json) and [D](D-reads.json)
SQL traces count 9, 10 and 9 statements. D adds one ID lookup and removes one of four
generation reads. The atomic pair went from 91 statements to 89. Unguarded storage kept
42. Stale generations still stopped before embedding or writing.

## How much time D added

Performance reviewers can inspect all process CPU and elapsed p50/p95/p99 values in
the linked receipts. Each row compares eight fresh process pairs in alternating order
after eight warmups per workload. Each long block replays the same 128 inputs three
times. Absolute and relative changes use separate medians across pairs. The 95% intervals
resample whole pairs 10,000 times with seed 301.

| CPU | Calls per block | Mean CPU change, 95% interval | Mean Δ µs | Block CPU p95 change | p95 Δ µs |
| --- | --- | ---: | ---: | ---: | ---: |
| 4 | [128 exact](D-cost-4.json) | +2.78% [−0.35, +12.38] | +7.38 | +7.11% | +26.08 |
| 9 | [128 exact](D-cost-9.json) | +0.26% [−2.87, +10.21] | +0.50 | +3.60% | +13.25 |
| 4 | [384 exact](D-long-4.json) | +1.91% [+1.31, +8.69] | +5.61 | +1.32% | +4.83 |
| 9 | [384 exact](D-long-9.json) | +4.46% [−8.34, +7.83] | +13.04 | +1.85% | +6.68 |
| 4 | [32 resumes](D-cost-4.json) | −0.94% [−1.78, +3.38] | −33.22 | +2.19% | +112.05 |
| 9 | [32 resumes](D-cost-9.json) | −1.77% [−4.79, +0.55] | −69.22 | −2.47% | −108.55 |

**Resumption wall time worsened on CPU 4.** Across 256 calls per arm, elapsed
p50/p95/p99 went from 4.769/16.468/24.978 to 4.797/21.077/45.304 ms. On CPU 9 the
same percentiles went from 5.200/7.708/9.453 to 5.005/8.202/9.326 ms. Both operators
used one shared AMD Ryzen AI MAX+ 395 host under WSL2. The [second operator](D-operator-9.json)
used a separate checkout and logical CPU. These results support neither a speedup
claim nor a bound on production latency.

## Reproduce the measurements

Independent engineers can replay the [panels](panel.py.txt), [offline guard](guard.py.txt)
and [statement counts](reads.py.txt) without a provider, model download or personal data.
Use clean checkouts with Morgan's [development dependencies](../../../CONTRIBUTING.md),
LF files and assertions enabled. The Linux receipts use CPython 3.12.3 and SQLite 3.45.1.
Run the following blocks in one Bash session from this report directory. Set `a`, `final`
and `timed` to absolute paths to separate checkouts at the indicated revisions.

```bash
set -euo pipefail
umask 077
d=$PWD
a=/path/to/main
final=/path/to/final
timed=/path/to/timed
test "$(git -C "$a" rev-parse HEAD)" = d046439ec52519357627ae08ec51989b933b0056
test "$(git -C "$final" rev-parse HEAD)" = 3a0f4ef324036df982932e6f09dcfd7628476e02
test "$(git -C "$timed" rev-parse HEAD)" = 7797aefda194597c3ef98eed2254b09bf5c622c8
scratch=$(mktemp -d)
export HOME="$scratch"
export TMPDIR="$HOME" XDG_CONFIG_HOME="$HOME" MORGAN_DATA_DIR="$HOME"
export PYTHONHASHSEED=0 PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for arm in A D; do
  root=$a
  if [ "$arm" = D ]; then root=$final; fi
  (
    cd "$root"
    export PYTHONPATH=$PWD
    python -B -P "$d/panel.py.txt" --manifest | cmp - "$d/manifest.json"
    for panel in dev confirmation; do
      python -B -P "$d/panel.py.txt" "$panel" | cmp - "$d/$arm-$panel.json"
    done
    python -B -P "$d/guard.py.txt" "$(git rev-parse HEAD)"
    python -B -P "$d/reads.py.txt" "$arm" | cmp - "$d/$arm-reads.json"
  )
done
```

The [final commit][final] changed only documentation and a test after timing.
Both D revisions have the same `morgan_brain` tree,
`48fb73fe681dd6820c1e9169ba6ad85bbcb31851`. In the [cost driver](cost.py.txt) and
[long variant](extend.py.txt), the worker key `B` means the candidate named in the
receipt filename. Recompute saved scores first. For new timings, run on each logical
CPU sequentially. Expect timing variation.

```bash
cd "$HOME"
cp "$d/cost.py.txt" cost.py
python -B "$d/extend.py.txt"
for kind in cost long; do
  for receipt in "$d"/*-"$kind"-?.json; do
    python -B "$kind.py" score "$receipt"
  done
done
for cpu in 4 9; do
  for kind in cost long; do
    python -B "$kind.py" run "$a" "$timed" "$(git -C "$timed" rev-parse HEAD)" "$cpu" > "D-$kind-$cpu.json"
    python -B "$kind.py" score "D-$kind-$cpu.json"
  done
done
```

For the rejected arms, substitute the corresponding checkout for `timed` in the
`run` command and use a fresh output file. B ran only the short driver on CPU 4.
C ran both lengths on each CPU. The [follow-up trace](trace.sh.txt) expects sibling
A and B checkouts named `dl-main` and `ir-b`. Copy it beside `cost.py` as `trace.sh`
and [the instrumenter](instrument.py.txt) as `instrument.py` for that diagnostic only.

[pr]: https://github.com/lazarevtill/Morgan/pull/232
[preview]: https://github.com/lazarevtill/Morgan/pull/218
[contract]: https://github.com/lazarevtill/Morgan/blob/3a0f4ef324036df982932e6f09dcfd7628476e02/docs/decisions/explicit-conversation-export.md#replay-and-search
[a]: https://github.com/lazarevtill/Morgan/commit/d046439ec52519357627ae08ec51989b933b0056
[b]: https://github.com/lazarevtill/Morgan/commit/5add6e1f98be92b02278e81a9a14fb5803f2144e
[c]: https://github.com/lazarevtill/Morgan/commit/51e7a18c3faa2cd3353ff16b5a2b55b254cb8a53
[timed]: https://github.com/lazarevtill/Morgan/commit/7797aefda194597c3ef98eed2254b09bf5c622c8
[final]: https://github.com/lazarevtill/Morgan/commit/3a0f4ef324036df982932e6f09dcfd7628476e02
[ci]: https://github.com/lazarevtill/Morgan/actions/runs/53189461488/job/164711215175
