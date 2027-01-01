# Reproduce the revision clock screen

Reviewers can verify the two development receipts without preparing any database.
The [protocol](protocol.md) fixes the gates. Every source in this comparison comes
from this repository. The fixture is pinned to [the earlier study][family] so the
runtime and its SQL remain on the original base.

## Check the archived decisions

Run these commands from the repository root in a Linux development environment.
The original runs used an AMD Ryzen AI Max+ 395 under WSL, CPython 3.12.3, SQLite
3.45.1 and sqlite-vec 0.1.9. See the [contribution guide](../../../CONTRIBUTING.md)
for dependencies. This first check reads recorded times and never starts a provider.

```bash
set -euo pipefail
export ARCHIVE="$PWD/docs/measurements/2027-01-01-recall-clock"
python -B - "$ARCHIVE" <<'PY'
from pathlib import Path
import json,sys
from tests.benchmarks.effective_cost import decision
folder=Path(sys.argv[1])
d=[json.loads((folder/f'cpu{n}.json').read_text()) for n in (4,9)]
for key in ['inputs','answer_sha256','miss_indices','order','seed','warmups','passes','diagnostic']:
    assert d[0][key]==d[1][key],key
for cell in d:
    assert len(cell['blocks_ns'])==6
    assert {k:cell[k] for k in ('D_vs_A','I_vs_A','I_vs_B','passed')}==decision(cell['blocks_ns'],cell['miss_indices'])
    print(cell['source']['cpu'],cell['passed'],[(k,round(cell[k]['mean']*100,3),cell[k]['failed']) for k in ('D_vs_A','I_vs_A','I_vs_B')])
print('Answer hashes match across arms and CPUs')
PY
```

The [driver](../../../tests/benchmarks/effective_cost.py) also exposes `compare`.
For the descriptive B against A row, call it with the raw `blocks_ns`,
`miss_indices`, `"B"`, `"A"`, `(512, 4096)` and threshold `0`.
For the latency table, concatenate an arm's eight lists for each cell,
sort and take one-based ranks 128, 244 and 254. Divide by one million for ms.

## Repeat on a clean checkout

Use trusted commits in two detached worktrees to avoid importing a different Morgan
installation. The driver checks its package tree and file hashes and refuses disabled
assertions. Preserve the measured commit and the fixture in a clone before cleanup
or squashing. First inspect the squash option if the commits are absent.

```bash
set -euo pipefail
umask 077
export ARCHIVE="$PWD/docs/measurements/2027-01-01-recall-clock"
scratch=$(mktemp -d)
printf '%s\n' "$scratch"
runner=6efe2f0fb419435fc370b29ffd0dc6c84e792979
prior=8b867cdcc733e386f52f1ce27e914e1a5bf7dfc6
git worktree add --detach "$scratch/driver" "$runner"
git worktree add --detach "$scratch/fixture" "$prior"
fixture="$scratch/fixture/tests/benchmarks"
cd "$scratch/driver"
test "$(git rev-parse HEAD:morgan_brain)" = 5748509d27dc91e2bedda633afb2a0568148e0f2
test "$(git -C "$fixture" rev-parse HEAD)" = "$prior"
sha256sum -c <<'HASH'
5ff63e6d68458270709bbfde2c394edcf9cff5e918162741b4b3f2232a09cf8b  tests/benchmarks/effective_cost.py
17dd96ec29f293dda399a945a39586c3e566fb74ef8558923f45e2670ea8b174  tests/benchmarks/scoped_recall.py
HASH
echo "e0386bf40560a26b533dbbb3f68376573eebad4af263475ce27676f084e34013  $fixture/family_cost.py" | sha256sum -c -
for cpu in 4 9; do
    private="$scratch/run$cpu"
    mkdir -p "$private"/{config,data,tmp}
    /usr/bin/time -f '%e seconds %M KiB peak' timeout 600s env -i \
      PATH="$PATH" HOME="$private" XDG_CONFIG_HOME="$private/config" \
      MORGAN_DATA_DIR="$private/data" TMPDIR="$private/tmp" \
      PYTHONNOUSERSITE=1 PYTHONHASHSEED=0 PYTHONPATH="$PWD" \
      OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
      taskset -c "$cpu" python -B -m tests.benchmarks.effective_cost "$fixture" \
      > "$private/cpu$cpu.json"
done
```

If these commits were squashed, recreate the driver from the report checkout
instead of the original setup down to the package check. Use the same package and source pins above.
A rebuilt local commit gives a different `source.head`. If the fixture has changed
in a later checkout, use the pinned [original file][fixture] and check its hash
before use. It imports the scoped oracle from the driver checkout.

```bash
set -euo pipefail
umask 077
export ARCHIVE="$PWD/docs/measurements/2027-01-01-recall-clock"
scratch=$(mktemp -d)
printf '%s\n' "$scratch"
prior=8b867cdcc733e386f52f1ce27e914e1a5bf7dfc6
report=$(git rev-parse HEAD)
git worktree add --detach "$scratch/driver" 9226100f5596468749b3f58f12690eca59c704ae
git -C "$scratch/driver" restore --source="$report" --staged --worktree \
  tests/benchmarks/effective_cost.py
git -C "$scratch/driver" -c user.name=Replay -c user.email=replay@example.invalid \
  commit -qm 'Rebuild pinned recall screen'
fixture="$scratch/fixture"
mkdir "$fixture"
if git cat-file -e "$report:tests/benchmarks/family_cost.py" 2>/dev/null; then
    git show "$report:tests/benchmarks/family_cost.py" > "$fixture/family_cost.py"
else
    if ! git cat-file -e "$prior^{commit}" 2>/dev/null; then
        git fetch --no-tags origin refs/pull/202/head
    fi
    git show "$prior:tests/benchmarks/family_cost.py" > "$fixture/family_cost.py"
fi
cd "$scratch/driver"
```

Continue with the package and SHA-256 checks, skipping the fixture Git identity
check only for this standalone file. The [fixture PR][prior] holds the file
if it is absent from the report branch.

## Investigate the first cell after scoring

Benchmark reviewers can inspect one recurring outlier separately. In all 64 measured
workers, call 18 of the first 32 timed requests took more than 10 ms. No other call
in that cell did. The registered gate includes every call.

Check whether the slowest timed call in each fresh worker contains an automatic
generation-2 garbage collection occupying at least half the call. Use all four arms
once on CPU 4 and once on CPU 9, one at a time. Keep collection enabled with default
thresholds. Record every duration and overlap, even if instrumentation changes the
position. This post-hoc probe cannot identify a cause in an earlier uninstrumented
process or alter the adoption decision.

Use the driver directory and `fixture` above. Repeat this block with `cpu=9`.
The output file contains one JSON object per arm in measurement order.

```bash
cpu=4
export PYTHONPATH="$PWD" PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export HOME="$scratch/run$cpu" TMPDIR="$scratch/run$cpu/tmp"
export XDG_CONFIG_HOME="$HOME/config" MORGAN_DATA_DIR="$HOME/data"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
set -euo pipefail
trace="$ARCHIVE/collector.py.txt"
db=$(mktemp -d "$TMPDIR/check.XXXXXXXX")
taskset -c "$cpu" python -B "$trace" "$fixture" "$db" prepare
for arm in A D B I; do
    taskset -c "$cpu" python -B "$trace" "$fixture" "$db" "$arm"
done > "$db/trace.jsonl"
python -B - "$db/trace.jsonl" "$ARCHIVE/cpu$cpu.json" <<'PY'
import json,sys
from pathlib import Path
seen=json.loads(Path(sys.argv[2]).read_bytes())
for line in Path(sys.argv[1]).read_text().splitlines():
    record=json.loads(line)
    first=record["cell"]["block"]
    assert first["answer_sha256"]==seen["answer_sha256"]["64_keyword"]
    peak=max(first["ns"])
    print(record["arm"],first["ns"].index(peak) + 1,peak,record["overlap"])
PY
echo "$db/trace.jsonl"
```

All eight peaks occurred at call 28 in the instrumented replays. A generation-2
collection occupied 90.12–92.55% of those peaks on [CPU 4](trace4.jsonl) and
90.4–94.5% on [CPU 9](trace9.jsonl). The shifted position is consistent with sensitivity to process
allocation history. All eight response digests matched their original CPU.

## Review the preceding wave

Maintainers can use [the combined tree manifest](combined.json) to check which open
revisions ran together before this study. Each temporary commit had one parent,
`9226100f5596468749b3f58f12690eca59c704ae`. The change sets were combined with
`git merge-tree --write-tree`. Reversing the input order produced the same final
tree for the 20-change run. No PR was merged by these checks.

| Included PRs | Ubuntu tests passed | Skipped | GitHub Actions |
| --- | ---: | ---: | --- |
| 12 through #201 | 3,024 | 7 | [de7b78a0](https://github.com/lazarevtill/Morgan/actions/runs/53076106745) |
| 16 through #205 | 3,057 | 7 | [6dc1573c](https://github.com/lazarevtill/Morgan/actions/runs/53083147101) |
| 20 through #209 | 3,093 | 7 | [54ebf05c](https://github.com/lazarevtill/Morgan/actions/runs/53089130444) |

These runs exercised the earlier branches together, including a different
#201 revision in the first run. They did not run the later clock benchmark.
The counts include neither the ten subtests nor the two warnings in each log.
The manifest identifies historical inputs even if a temporary test branch is
retired. The branch checks do not confer owner approval.

[family]: https://github.com/lazarevtill/Morgan/tree/8b867cdcc733e386f52f1ce27e914e1a5bf7dfc6/docs/measurements/2027-01-01-recall-attribution
[fixture]: https://github.com/lazarevtill/Morgan/blob/8b867cdcc733e386f52f1ce27e914e1a5bf7dfc6/tests/benchmarks/family_cost.py
[prior]: https://github.com/lazarevtill/Morgan/pull/202
