# Replay the preview buffer comparison

Reviewers can rescore archived calls offline. Benchmark engineers can also repeat the
[protocol](protocol.md) with synthetic exports. Run the blocks in order in one Bash
session at the root of a full Linux clone containing this report and the pinned commits.
If necessary, fetch the missing history from [#218][reader] and [#219][archive] first.

## Extract the frozen drivers

Reproducers need CPython 3.12 with assertions enabled. Use a clean environment without
live configuration. The measurement setup used WSL2, CPython 3.12.3 and SQLite 3.45.1.
Only a fresh run requires Morgan's [development dependencies](../../../CONTRIBUTING.md),
`taskset`, `timeout` and access to logical CPUs 4 and 9. See the [original setup][env].

```bash
set -euo pipefail
umask 077
study=docs/measurements/2027-01-01-preview-buffer
old=docs/measurements/2027-01-01-import-preview
archive=88eebec03da7ec0521482fa1aad0cc52d46105e6
driver=b1d6041ef680b1ee651b1f463ec7b3c3fa32d16b
work=$(mktemp -d /tmp/morgan-preview.XXXXXXXX)
echo "$work"
if test -f "$study/files.sha256"
then
  (cd "$study" && sha256sum -c files.sha256)
fi
for name in capacity guard timing hint_inputs hint_timing
do
  git show "$archive:$old/$name.py.txt" > "$work/$name.py"
done
for name in release_controls.py release_inputs.py release_timing.py verify.py run.sh
do
  git show "$driver:$study/$name.txt" > "$work/$name"
done
for seed in 44221 73513
do
  git show "$driver:$study/inputs-$seed.json" > "$work/inputs-$seed.json"
done
runs=(dev-4 dev-9 confirm-4 confirm-9 replay-4)
```

## Rescore existing receipts

Reviewers can check the input manifests, raw memory trials and latency decisions,
including both bootstraps. The verifier exits unsuccessfully on a veto. Keep the
printed decision and inspect the corresponding receipt before making any new run.

```bash
test -d "$study/dev-4"
for name in "${runs[@]}"
do
  panel="$study/$name"
  test -d "$panel" || continue
  seed=73513
  if [[ $name == dev-* ]]
  then
    seed=44221
  fi
  cmp "$panel/inputs.json" "$work/inputs-$seed.json"
  python -B - "$panel/A.json" "${name##*-}" <<'PY'
import json, sys
from pathlib import Path
assert json.loads(Path(sys.argv[1]).read_bytes())["cpu"] == [int(sys.argv[2])]
PY
  python -B "$work/verify.py" "$panel" --timed
done
```

## Measure again

Benchmark engineers should run one worker at a time. The runner checks the Git heads,
rebuilds each input and compares the manifest before starting the capacity and timing
trials. Stop at the first failure. Keep all receipts under the printed temporary path.
The loop below repeats the sequence on one host. For independent replication, hand
CPU 9 runs to a second engineer with a clean checkout and review each run before the next.

```bash
git worktree add --detach "$work/A" 9226100f5596468749b3f58f12690eca59c704ae
git worktree add --detach "$work/C" ae2b3fa9d2edbae854d1ae24daf8b770140cb227
git worktree add --detach "$work/E" 420b4a805f8485beebf4e449b648b223a0f9b56f
for name in "${runs[@]}"
do
  seed=73513
  if [[ $name == dev-* ]]
  then
    seed=44221
  fi
  timeout -k 10 600 bash "$work/run.sh" "$work/A" "$work/C" "$work/E" \
    "$seed" "${name##*-}" "$work/$name"
done
```

Reviewers can optionally compare preview counts with a synthetic import and replay
from E before releasing the clean checkouts. This separate check uses hash embeddings.
Retain any changed result. Host scheduling can affect the latency decision.

```bash
guide=$PWD/$study
(cd "$work/E" && PYTHONPATH=$PWD python -B "$guide/parity.py.txt") > "$work/parity.json"
for arm in A C E
do
  git worktree remove "$work/$arm"
done
```

[reader]: https://github.com/lazarevtill/Morgan/pull/218
[archive]: https://github.com/lazarevtill/Morgan/pull/219
[env]: https://github.com/lazarevtill/Morgan/blob/88eebec03da7ec0521482fa1aad0cc52d46105e6/docs/measurements/2027-01-01-import-preview/replay.md
