# Repeat the preview checks

Engineers can run these blocks in order with Bash, Git and a Linux CPython 3.12
environment containing Morgan's [development dependencies](../../../CONTRIBUTING.md).
Work from the repository root at this report. Use a full clone with both measured
commits. Start with a writable temporary directory and no live configuration.

## Prepare two isolated checkouts

Benchmark operators should use a single available CPU. We used 4 and 9 on the same
32-thread Ryzen AI MAX+ 395 under WSL2 (Linux 6.18.58.1, 16 GiB guest memory),
CPython 3.12.3, SQLite 3.45.1, sqlite-vec 0.1.9, MCP 1.30.0, Pydantic 2.14.4
and openai 3.77.0. The guard ran on CPU 6. No endpoint is needed.

```bash
set -euo pipefail
umask 077
root=$PWD
study=$root/docs/measurements/2027-01-01-import-preview
work=$(mktemp -d)
echo "$work"
cpu=${CPU:-4}
base=9226100f5596468749b3f58f12690eca59c704ae
change=ae2b3fa9d2edbae854d1ae24daf8b770140cb227
git worktree add --detach "$work/A" "$base"
git worktree add --detach "$work/C" "$change"
export HOME=$work/home XDG_CONFIG_HOME=$work/config MORGAN_DATA_DIR=$work/data
export TMPDIR=$work/tmp PYTHONHASHSEED=0 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir "$HOME" "$XDG_CONFIG_HOME" "$TMPDIR"
(cd "$study" && sha256sum -c files.sha256)
execute() (
  cd "$work/$1"
  shift
  export PYTHONPATH=$PWD
  timeout -k 10 600 taskset -c "$cpu" python -B "$@"
)
```

The [protocol](protocol.md) preceded scoring at
`237f394827f495ae5841499d3b474c246873987d`. The [split manifest](split-manifest.json) was
frozen at `080785e18562ca518fb990853e399484ac48f63c`. Both capacity panels were fixed at
`442018931ccf4e15e83750410fb92cbd39a8ccf0`. Only the development seed entered the split screen.

## Verify the original split receipts

Reviewers can recover all five [original hashes](original-split.sha256) and rescore
the archived block medians without another timing run. The scanner mistook the
SHA-256 of a public source module for a key in the [first archive][archive].
The revised driver and JSON label each module and checksum separately. Every
archived `script` still identifies the measured driver. Only a fresh run uses
the revised driver's hash. This block verifies both and all generated inputs.

[archive]: https://github.com/lazarevtill/Morgan/blob/14f31c7e9681ef06e9fb98115a880f22c30e21e6/docs/measurements/2027-01-01-import-preview/files.sha256

```bash
execute A "$study/split.py.txt" --manifest > "$work/current.json"
execute A - "$study" "$work/current.json" <<'PY'
import hashlib, json, runpy, sys
from pathlib import Path
study, current = map(Path, sys.argv[1:])
historical = {n: h for h, n in (
    line.split() for line in (study / "original-split.sha256").read_text().splitlines()
)}
def digest(raw):
    return hashlib.sha256(raw).hexdigest()

driver = study / "split.py.txt"
frozen = json.loads((study / "split-manifest.json").read_bytes())
assert frozen["script"] == historical[driver.name]
assert json.loads(current.read_bytes()) == dict(frozen, script=digest(driver.read_bytes()))
original = driver.read_text().replace("sources = []", "sources = {}")
original = original.replace("for digest, module in", "for module, digest in")
original = original.replace('sources.append({"sha256": digest, "module": module.__name__})',
                            "sources[module.__name__] = digest")
for row, name in zip(frozen["sources"], ("app", "credentials"), strict=True):
    h = row["sha256"]
    original = original.replace(f'("{h}", {name})', f'({name}, "{h}")')
assert digest(original.encode()) == historical[driver.name]
m = runpy.run_path(str(driver))
summarize, decision = m["summarize"], m["decision"]
for name, expected in historical.items():
    if name == driver.name:
        continue
    item = json.loads((study / name).read_bytes())
    assert {k: item[k] for k in frozen} == frozen
    item["sources"] = {r["module"]: r["sha256"] for r in item["sources"]}
    raw = json.dumps(item, separators=(",", ":")) + "\n"
    assert digest(raw.encode()) == expected
    if "cases" in item:
        rows = [item["cases"][f"{f}-{m['PRIMARY']}"] for f in m["FORMS"]]
        score = summarize(rows)
        assert json.loads(json.dumps(score, default=float)) == item["primary"]
        assert decision(score) == item["decision"]
        print(name, item["decision"], item["primary"])
PY
```

## Check the guard and the rejected split optimization

Reviewers can compare the guard result directly and check timing decisions separately.
The splitter screen runs on the original Morgan package. A new timing run can differ
from the [recorded results](README.md). Preserve any changed decision.

```bash
execute C "$study/guard.py.txt" > "$work/guard.json"
cmp "$study/guard.json" "$work/guard.json"
execute A "$study/split.py.txt" > "$work/split-dev$cpu.json"
python - "$work/split-dev$cpu.json" "$work/current.json" <<'PY'
import json, sys
result, manifest = [json.load(open(p)) for p in sys.argv[1:]]
assert {key: result[key] for key in manifest} == manifest
print(result["decision"], result["primary"])
PY
```

## Check address space and time

Run A and the diagnostic cap B on main and C on the candidate. This block
requires the frozen manifests, the expected failure pattern and the correct CLI
reports. It checks allocation, both resident peaks and each latency limit.
Failure stops the run before the next panel. To repeat on another CPU, use
a new shell and set `CPU` before starting the first block.

```bash
for seed in 16711 57203
do
  driver=$study/capacity.py.txt
  execute A "$driver" --seed "$seed" --manifest | cmp "$study/capacity-$seed.json" -
  for arm in A B C
  do
    tree=A
    if [[ $arm == C ]]; then tree=C; fi
    execute "$tree" "$driver" --seed "$seed" --arm "$arm" > "$work/$arm-$seed-$cpu.json"
  done
  execute A "$study/timing.py.txt" "$work/A" "$work/C" "$seed" > "$work/time-$seed-$cpu.json"
  python - "$work" "$study" "$seed" "$cpu" "$base" "$change" <<'PY'
import json, sys
from pathlib import Path
work, study, seed, cpu, base, change = sys.argv[1:]
def read(name):
    return json.loads((Path(work) / f"{name}-{seed}-{cpu}.json").read_bytes())

expected = json.loads((Path(study) / f"capacity-{seed}.json").read_bytes())["manifest"]
a, b, c, time = map(read, ("A", "B", "C", "time"))
for arm, result in zip("ABC", (a, b, c), strict=True):
    assert result["manifest"] == expected and result["arm"] == arm
    assert result["capacity_passed"] and result["cpu"] == [int(cpu)]
    print(arm, result["memory_errors"], "allocation failures")

def samples(result, mode, key):
    return {t["case"]: t[key] for t in result["trials"] if t["mode"] == mode}

old, new = [samples(r, "trace", "peak_traced_bytes")["small"] for r in (a, c)]
assert old - new >= 128 * 1024**2 and 5 * new <= old
for key in ("rss_after_kib", "vmhwm_after_kib"):
    x, y = [samples(r, "rss", key) for r in (a, c)]
    assert x.keys() == y.keys() == expected.keys()
    assert all(y[k] - x[k] <= 4096 or y[k] <= x[k] * 1.10 for k in x)
assert time["heads"] == {"A": base, "C": change}
assert time["sha256"] == {k: v["sha256"] for k, v in expected.items()}
for k in expected:
    stats = time["results"][k]
    print(k, stats["paired_change"], stats["ci"], stats["veto"])
    assert not stats["veto"]
PY
done
test ! -e "$MORGAN_DATA_DIR"
git worktree remove "$work/A"
git worktree remove "$work/C"
```

The temporary directory retains the JSON observations. For the 119 related
Linux tests, use the candidate checkout and run `python -m pytest -q` on
`tests/integration/test_import*.py`, `tests/unit/app/test_*import*.py`,
`tests/unit/memory/test_credentials.py` and
`tests/unit/memory/test_resumable_import.py`. Test totals apply to the
measured revision only.
