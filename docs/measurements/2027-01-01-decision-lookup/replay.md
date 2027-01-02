# Reproduce the decision lookup rejection

Engineers can rerun this comparison from the research checkout on Linux.
Use Bash, Git, a CPU listed by `taskset -pc $$` and a [development environment][dev]
with CPython 3.12.3. The recorded runs used Pydantic 2.14.4, SQLite 3.45.1
and sqlite-vec 0.1.9 on WSL2 with a Ryzen AI Max+ 395. Run each block
from the repository root in the same shell. Review the [patch](candidate.patch.txt)
and drivers first. No service, model or private data is needed.

## Build the two product trees

Maintainers can verify the exact proposed files even though the runtime
change was rejected. The patch includes the proposed docs and focused
tests. Applying it to a disposable checkout must recreate both the full
Git tree and the package tree. The local commit ID will differ from
`42b69f21849797682009afae116d9ea069231065`.

```bash
set -euo pipefail
umask 077
folder=$PWD/docs/measurements/2027-01-01-decision-lookup
bench=$PWD/tests/benchmarks
work=$(mktemp -d)
echo "$work"
base=9226100f5596468749b3f58f12690eca59c704ae
test "$(git rev-parse "$base:morgan_brain")" = 5748509d27dc91e2bedda633afb2a0568148e0f2
echo "5cc1a2a3d22d705f99fac23c814c182b03a38b6743716ec75c1f4d865db96359  $folder/candidate.patch.txt" | sha256sum -c -
git worktree add --detach "$work/a" "$base"
git worktree add --detach "$work/c" "$base"
(
  cd "$work/c"
  git apply --index "$folder/candidate.patch.txt"
  tree=$(git write-tree)
  test "$tree" = cfae070ceaba9d5598c12726e51554cd8b3ce90c
  test "$(git rev-parse "$tree:morgan_brain")" = 13aac57661455e80a16ac882592d1b5e8635b87a
  local_commit=$(git -c user.name=Replay -c user.email=replay@example.test \
    commit-tree "$tree" -p "$base" -m 'Reconstruct the rejected ordering')
  git switch --detach "$local_commit"
)
```

## Choose a driver

Reviewers can reproduce both the historical run and the revision after
static review. The [first measurements][prior] used `decision_lookup.py`
at `2fe20bf76bbca51a7cc485f39451c86cf8620ab1`.
Static review prompted an [indexed call][intermediate], followed by an
explicit two-value unpack at `ac192013ffeb66711fd9518386d8159b69ad5515`.
Only the comparison call changed. The archived score and control JSON
files are from the **original** runs. The default below uses the reviewed
driver. Set `HISTORICAL=1` first to replay the original using its pinned
files. Review those files before running them.

```bash
expected=$folder/replay-observations.sha256
if [[ ${HISTORICAL:-0} == 1 ]]
then
  expected=$folder/observations.sha256
  bench=$work/original
  mkdir "$bench"
  hist=3faea62938b992bf4b4909666d77291581425120
  for name in decision_dev decision_hold decision_lookup decision_public
  do
    git show "$hist:tests/benchmarks/$name.py" > "$bench/$name.py"
  done
  digest=86b2c017730fd846cd548d1b4dee181366803229b464013bda3877c42f07e94c
else
  digest=4df8c572aba80c8833209d5e63215082cd307f17e9825c6d5c9826ef1a11656f
fi
echo "$digest  $bench/decision_lookup.py" | sha256sum -c -
```

## Replay the two synthetic panels

Benchmark maintainers should run the [ranking driver][rank] and
[service control](guard.py.txt) in both worktrees. Pin CPU 4 or supply
`CPU=9` for the second placement. All controls, metrics,
inputs, model calls, citation payloads and decisions must agree across
executions. Run the focused tests in the patched checkout too.

```bash
panel() (
  cd "$work/$1"
  shift
  test -z "$(git status --porcelain)"
  home=$(mktemp -d "$work/home.XXXXXXXX")
  mkdir "$home/tmp" "$home/config" "$home/data"
  ulimit -v 524288
  timeout 240s env -i HOME="$home" PATH="$PATH" TMPDIR="$home/tmp" \
    XDG_CONFIG_HOME="$home/config" MORGAN_DATA_DIR="$home/data" \
    PYTHONNOUSERSITE=1 PYTHONHASHSEED=0 PYTHONPATH="$PWD" \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    taskset -c "${CPU:-4}" python -B "$@"
)
pair() {
  label=$1
  script=$2
  shift 2
  for arm in a c
  do
    panel "$arm" "$script" "$@" > "$work/$arm-$label.json"
  done
  panel a "$script" --compare "$work/a-$label.json" "$work/c-$label.json" \
    > "$work/$label.json"
}
panel c -m pytest -q -p no:cacheprovider tests/unit/test_handbook_decisions.py
for stage in dev held
do
  pair "$stage" "$bench/decision_lookup.py" "--$stage"
done
for arm in a c
do
  panel "$arm" "$folder/guard.py.txt" > "$work/guard-$arm.json"
  cmp "$folder/guard-$arm.json" "$work/guard-$arm.json"
done
```

## Verify public inputs before scoring

Data reviewers can set `AIP_DIR` to the absolute directory containing
the 57 original Markdown files, or let this block retrieve only those
public files. [Source, attribution and transformation](public.md) and
[three missing requests](inventory.md) apply. The original inventory
used `94ba7cbc456991b31b8c73554a9f1a4f1f5e93f3`.
The [published-file driver][public] is from
`3dd2a54d9b738d8e47301a602deb27fbbc9a64a8`. Check the new inventory
against the frozen manifest before ranking. The public decision must fail.

```bash
data=${AIP_DIR:-$work/general}
if [[ -z ${AIP_DIR:-} ]]
then
  mkdir "$data"
  python -B - "$folder/manifest.json" "$data" <<'PY'
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen
import json, re, sys
m = json.loads(Path(sys.argv[1]).read_bytes())
pin = "dd07c58c295a41c22ac63acef9545298f8d56768"
assert m["source"] == pin and len(m["raw"]) == 57
assert sum(v["bytes"] for v in m["raw"].values()) == 362228
for name, v in m["raw"].items():
    assert re.fullmatch(r"[0-9]{4}\.md", name) and 0 < v["bytes"] <= 65536
    url = f"https://raw.githubusercontent.com/aip-dev/google.aip.dev/{pin}/aip/general/{name}"
    with urlopen(url, timeout=30) as response:
        raw = response.read(v["bytes"] + 1)
    assert sha256(raw).hexdigest() == v["sha256"]
    (Path(sys.argv[2]) / name).write_bytes(raw)
PY
fi
script=$bench/decision_public.py
panel a "$script" --inventory "$data" > "$work/manifest.json"
cmp "$folder/manifest.json" "$work/manifest.json"
pair public "$script" --score "$data" "$work/manifest.json"
```

## Check the receipts

Reviewers can compare the [original observations](observations.sha256)
and [reviewed replay](replay-observations.sha256). Both omit the commit
label, Python build string and derived checksum. They retain the package
tree, script and data digests, per-key orders and response hashes.
[Original files](original.sha256) and [rerun files](replay.sha256)
have separate full hashes for the two measured product revisions.

Both checkouts repeated every comparison with the reviewed driver.
Only script hashes and dependent checksums changed. Check every decision
field except commit labels and derived digests against the original.
Retain the output directory if any difference requires investigation.

```bash
python -B - "$work" <<'PY' > "$work/observations.sha256"
from hashlib import sha256
from pathlib import Path
import json, sys
work = Path(sys.argv[1])
for name in ("dev", "held", "public"):
    for arm in ("a", "c"):
        file = f"{arm}-{name}.json"
        record = json.loads((work / file).read_bytes())
        for k in ("head", "python", "sha256"):
            record.pop(k, None)
        payload = json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
        print(sha256(payload).hexdigest(), file)
PY
cmp "$expected" "$work/observations.sha256"
python -B - "$folder" "$work" <<'PY'
import json, sys
from pathlib import Path
for name in ("dev", "held", "public"):
    a, b = [json.loads((Path(p) / f"{name}.json").read_bytes()) for p in sys.argv[1:]]
    for key in ("heads", "sha256", "records"):
        a.pop(key, None)
        b.pop(key, None)
    assert a == b and a["passed"] == (name != "public")
    print(name, "decision matched")
PY
git worktree remove "$work/a"
git worktree remove "$work/c"
```

[rank]: ../../../tests/benchmarks/decision_lookup.py
[public]: ../../../tests/benchmarks/decision_public.py
[dev]: ../../../CONTRIBUTING.md
[prior]: https://github.com/lazarevtill/Morgan/tree/3faea62938b992bf4b4909666d77291581425120/docs/measurements/2027-01-01-decision-lookup
[intermediate]: https://github.com/lazarevtill/Morgan/tree/774ce1d4b9233618b79dc6e6bccc588b3db3ad57/docs/measurements/2027-01-01-decision-lookup
