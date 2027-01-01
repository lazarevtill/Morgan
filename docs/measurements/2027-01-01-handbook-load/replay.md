# Replay the pinned handbook load comparison

Auditors can use these commands to reproduce the [original comparison](protocol.md)
and the [revised path handling](revision.md) from a report checkout, including after
a squash. Use one Linux Bash session at the repository root with all three product
commits available locally. Activate an offline CPython 3.12.3 virtual environment
with Morgan's development dependencies, including pytest. Use Linux storage that
preserves executable bits and LF line endings.

## Verify the inputs

Reproducers can check the product trees and driver bytes before running any fixture.
Use the report's [driver](../../../tests/benchmarks/handbook_load.py), unchanged from
`8bc7bf730e9ea313efb180fc7566b45e76128aa4`. Each worker imports Morgan from its own
clean, detached checkout. The checks below pin the full trees and package subtrees.

```bash
set -euo pipefail
umask 077
report=$(git rev-parse --show-toplevel)
cd "$report"
evidence="$report/docs/measurements/2027-01-01-handbook-load"
driver="$report/tests/benchmarks/handbook_load.py"
bin="${VIRTUAL_ENV:?Activate the offline environment}/bin"
work=$(mktemp -d /tmp/morgan-load.XXXXXXXX)
printf 'Replay directory %s\n' "$work"
A=9226100f5596468749b3f58f12690eca59c704ae
B=813d3fdecda735d7b221d1baf117015a09863c0e
C=2241f01704cf9f04e4c357c4d459ed3e0ee1ee23

detach_product() {
  local path="$work/$1" sha=$2 tree=$3 package=$4
  git worktree add --detach "$path" "$sha"
  test "$(git -C "$path" rev-parse HEAD)" = "$sha"
  test "$(git -C "$path" rev-parse 'HEAD^{tree}')" = "$tree"
  test "$(git -C "$path" rev-parse HEAD:morgan_brain)" = "$package"
  test "$(git -C "$path" rev-parse --abbrev-ref HEAD)" = HEAD
  test -z "$(git -C "$path" status --porcelain --untracked-files=all)"
}
detach_product A "$A" c40a87c23e6c7670ff97699e6086af667bae0661 \
  5748509d27dc91e2bedda633afb2a0568148e0f2
detach_product B "$B" 2eb9ce08d21a31be7c4e1245275f74b1d895f29e \
  e2c2639e539f5bf0461e0662c6efb098e5020646
detach_product C "$C" 324ef3d17df4d92f11c6fdd63ae4298a43a7c4a7 \
  f7948d861aeb786af6a2958a053fe4e513898e1a

(
  cd "$report/tests/benchmarks"
  sha256sum --check <<'HASH'
db50871bd4757a329832a88d98a1e787f9677e4fa2b4bcb5b1913f620a065ccc  handbook_load.py
54fa1c25645464ebb3890df4a9dd0c4feedf26f5420c52264670b694281ce624  handbook_postings.py
b80be419b97d7f52b249bc819cee146e9ee129ba5fc1ae521376ffe2d3321a49  handbook_requests.py
HASH
)
cp "$evidence/verify.py.txt" "$work/verify.py"
cp "$evidence/boundary.py.txt" "$work/boundary.py"
(
  cd "$work"
  sha256sum --check <<'HASH'
811a8e38106db5fb25e11b591d7ddb485cbdd0d40bf63a19f4eaebb27c10bce0  verify.py
0f0c4cb7690847453766e2c4a9d733aaa2e9c83f5ff356b2b5fbbcd0b983ee1a  boundary.py
HASH
)

run_isolated() (
  cpu=$1
  cd "$2"
  shift 2
  home=$(mktemp -d "$work/env.XXXXXXXX")
  mkdir "$home/tmp" "$home/config" "$home/data"
  ulimit -v 524288
  env -i HOME="$home" TMPDIR="$home/tmp" XDG_CONFIG_HOME="$home/config" \
    MORGAN_DATA_DIR="$home/data" PATH="$bin:/usr/bin:/bin" PYTHONPATH="$PWD" \
    PYTHONNOUSERSITE=1 PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 timeout 600s taskset -c "$cpu" python -B "$@"
)
run_isolated 4 "$report" - <<'PY'
import platform, sqlite3, subprocess
from importlib.metadata import version
assert platform.python_implementation() == "CPython" and platform.python_version() == "3.12.3"
assert sqlite3.sqlite_version == "3.45.1"
assert subprocess.check_output(["git", "--version"], text=True).strip() == "git version 2.43.0"
for name, pin in {"starlette": "1.11.2", "httpx": "0.29.0", "pydantic": "2.14.4",
                  "sqlite-vec": "0.1.9", "structlog": "26.1.0"}.items():
    assert version(name) == pin, name
PY
```

## Check refusal order and reload behavior

Reviewers can match each JSON result against [the revised checks](guards.json)
and [the original diagnostics](rejected-guards.json). The boundary fixture applies
to A and C. B must reproduce its recorded diagnostic mismatch. The separate pytest counts
in the receipts are outside this comparison.

```bash
for arm in A B C
do
  run_isolated 4 "$work/$arm" "$work/verify.py" > "$work/$arm-verify.json"
done
for arm in A C
do
  run_isolated 4 "$work/$arm" "$work/boundary.py" > "$work/$arm-boundary.json"
done
run_isolated 4 "$report" - "$work" "$evidence" "$A" "$B" "$C" <<'PY'
import json, sys
from pathlib import Path
out, evidence = map(Path, sys.argv[1:3])
a, b, c = sys.argv[3:]
def read(path):
    return json.loads(path.read_bytes())
current = read(evidence / "guards.json")
original = read(evidence / "rejected-guards.json")
for name, sha in (("A", a), ("B", b)):
    assert read(out / f"{name}-verify.json") == original[sha]
for name, sha in (("A", a), ("C", c)):
    for script in ("verify", "boundary"):
        assert read(out / f"{name}-{script}.json") == current[sha][script + ".py"]
assert original[a]["refusals"] != original[b]["refusals"]
PY
```

## Collect paired runs

Benchmark engineers can reproduce the warm-cache comparison serially on CPUs 4 and 9.
The driver calls its second slot B even when testing revision C. Each invocation
creates one fresh synthetic repository and retains all 24 pairs in one JSON file.
Use the optional command only to reproduce B's archived CPU 4 development run.

```bash
# Optional historical comparison
# run_isolated 4 "$report" "$driver" --dev --candidate-sha "$B" \
#   "$work/A" "$work/B" > "$work/rejected4.json"

for stage in dev held
do
  for cpu in 4 9
  do
    run_isolated "$cpu" "$report" "$driver" "--$stage" --candidate-sha "$C" \
      "$work/A" "$work/C" > "$work/$stage$cpu.json"
  done
  run_isolated 4 "$report" - "$work" "$stage" "$A" "$C" <<'PY'
import json, sys
from pathlib import Path
out, stage, a, c = sys.argv[1:]
for cpu in (4, 9):
    data = json.loads((Path(out) / f"{stage}{cpu}.json").read_bytes())
    assert data["stage"] == stage and data["cpu"] == cpu
    assert data["heads"] == {"A": a, "B": c}
    assert data["score"]["passed"] is True, (stage, cpu)
PY
done
```

Stop on any mismatch or failed gate. Preserve the first results, including failures.
Timing differences describe these fixtures and host only. This cleanup removes the
three detached checkouts after inspection and keeps the JSON files under `$work`.

```bash
for arm in A B C
do
  git worktree remove "$work/$arm"
done
```
