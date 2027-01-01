# Replay the scoped keyword order trial

Reviewers can verify the stored decisions offline. Benchmark engineers can then
repeat the [screen](protocol.md) and [two-clock trial](order.md) using only
synthetic data. Run the Bash blocks in order from the repository root on Linux
with CPython 3.12.3 and assertions enabled. Keep each session's private directory
until the receipts have been checked.

## Prepare the drivers

Reviewers can extract the [frozen scripts][driver] and input hashes with the
following block. The rescore uses the standard library and the repository's
[benchmark helpers](../../../tests/benchmarks/scoped_recall.py).

```bash
set -euo pipefail
umask 077
study=$PWD/docs/measurements/2027-01-01-fts-order
work=$(mktemp -d /tmp/morgan-order.XXXXXXXX)
echo "$work"
export PYTHONPATH=$PWD PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=0
export HOME=$work/home TMPDIR=$work/tmp XDG_CONFIG_HOME=$work/config MORGAN_DATA_DIR=$work/data
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir "$HOME" "$TMPDIR" "$XDG_CONFIG_HOME"
for script in "$study"/*.py.txt
do
  name=$(basename "$script" .txt)
  cp "$script" "$work/$name"
done
cp "$study/manifest.json" "$work/"
python -B "$work/inputs.py" | cmp - "$work/manifest.json"
```

## Check the saved decisions

Reviewers can verify that each comparison consumed the correct screen, including
the original database and output digests. The drivers recompute both sets of
statistics and check them against the saved values.

```bash
rescore() {
  python -B "$work/screen.py" "$1/screen-$2.json"
  python -B "$work/compare.py" "$1/order-$2.json"
  python -B - "$1" "$2" <<'PY'
import json, sys
from hashlib import sha256
from pathlib import Path

folder, cpu = sys.argv[1:]
raw = (Path(folder) / f"screen-{cpu}.json").read_bytes()
screen = json.loads(raw)
trial = json.loads((Path(folder) / f"order-{cpu}.json").read_bytes())
assert screen["cpu"] == trial["cpu"] == [int(cpu)]
assert sha256(raw).hexdigest() == trial["source_sha256"]
assert trial["baseline"] == {
    cell: {k: v for k, v in row.items() if k != "ns"}
    for cell, row in screen["runs"][0]["A"].items()
}
PY
}
rescore "$study" 4
rescore "$study" 9
```

Expect `proceed: true` for each screen and `reject` for each trial.
A zero exit status means the saved scores reproduced. The printed failed
requirements explain why the second sort key was rejected.

## Reproduce the first error discrepancy

Storage maintainers can separately rerun the [correlation screen](correlation.md)
after the preparation block and before the timing work. Use the development
dependencies and SQLite 3.45.1. Start from the report checkout. The script builds
only in-memory databases. It stops at the first difference.

```bash
cp "$study/corpus.json" "$work/"
git worktree add --detach "$work/case" d046439ec52519357627ae08ec51989b933b0056
(
  cd "$work/case"
  export PYTHONPATH=$PWD
  python -B "$work/correlation.py" --manifest | cmp "$work/corpus.json" -
  timeout 240 taskset -c 4 python -B "$work/correlation.py" > "$work/correlation.json"
  cmp "$study/correlation.json" "$work/correlation.json"
)
git worktree remove "$work/case"
```

Both the first run and an independent run on CPU 9 returned `reject` after
271 comparisons. The receipt records the attempted case, returned values,
driver hashes and the digest of the full trace.

## Generate new receipts

Benchmark engineers need a clean environment with Morgan's [development
dependencies](../../../CONTRIBUTING.md), SQLite 3.45.1, `taskset`, `timeout`
and both commits, including the archived `lab/scoped-rank-rowid` branch.
Use CPU 4 first. For independent replication, a second engineer should repeat
the setup in a separate checkout and set `cpu=9` in the block below. Run one
measurement at a time. Complete both screens before timing the candidate.

```bash
cpu=4
A=$work/main
B=$work/candidate
git worktree add --detach "$A" d046439ec52519357627ae08ec51989b933b0056
git worktree add --detach "$B" e68bde987efaf2323d1df46a9eb676dc919143c0
cd "$A"
export PYTHONPATH=$A
db=$work/db-$cpu
screen=$work/screen-$cpu.json
timeout -k 10 720 taskset -c "$cpu" python -B "$work/screen.py" "$db" > "$screen"
python -B "$work/screen.py" "$screen"
```

Proceed only if both screens qualify B alone. Keep the original database directory
and screen receipt for each CPU. Run the next block once per session. Stop on any
correctness failure. Preserve both timing outcomes even when they disagree.

```bash
timeout -k 10 720 taskset -c "$cpu" python -B "$work/compare.py" \
  "$A" "$B" "$db" "$screen" > "$work/order-$cpu.json"
rescore "$work" "$cpu"
```

## Verify functional compatibility

Adapter maintainers can compare ordered results and full responses across
restart, index optimization and rank changes. The [Linux](linux.json) and
[Windows](windows.json) receipts record 432 calls per revision. Compare the phase
hashes separately from the Python and SQLite versions.

```bash
python -B "$work/controls.py" "$A" "$B" > "$work/linux.json"
cmp "$study/linux.json" "$work/linux.json"
cd "$study"
git worktree remove "$A"
git worktree remove "$B"
```

For native Windows use CPython 3.12.10 and SQLite 3.49.1. From the report
checkout root, set `$A` and `$B` to the absolute paths of clean Windows
checkouts at the same revisions. Use an isolated environment with the
dependencies available to the interpreter.

```powershell
$study = 'docs/measurements/2027-01-01-fts-order'
$actual = py -3.12 -B "$study/controls.py.txt" $A $B
if ($LASTEXITCODE -or $actual -cne (Get-Content "$study/windows.json" -Raw).Trim()) {
    throw 'Windows receipt differs'
}
```

[driver]: https://github.com/lazarevtill/Morgan/commit/eb678e1b43add2d429e1931acbe5cb4baaac45d5
