# The first-read hint missed the latency target

Import maintainers should **defer D**. It avoided the original allocation failure but
could not demonstrate a reliable 3% reduction in 8 MiB p95 over the simpler bounded
reader C. The [earlier decision on C](README.md#additional-replay-changed-the-decision)
still stands. These trials cover a count-only preview on one host.

## Results on fresh inputs

Reviewers can use the [registered comparison](hint.md) to check all three runs.
[Candidate D][d] takes a size hint only from an already open regular file up to 8 MiB.
It retains the first bytes without a copy if they cover the whole file. Otherwise it
continues in 64 KiB blocks, using the same byte cap and checking the actual stream.

| Run | A p95, ms | C p95, ms | D p95, ms | D saving vs C | 95% interval | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| [Dev 4](time-27931-4.json) | 39.672 | 41.915 | 40.237 | 4.00% | −8.10 to 12.65% | Continue |
| [Dev 9](time-27931-9.json) | 40.078 | 41.660 | 41.323 | 0.81% | −7.33 to 7.79% | Continue |
| [Confirm 4](time-68447-4.json) | 46.324 | 47.592 | 46.950 | 1.35% | −8.13 to 6.16% | Defer |

Every run included 48 matched triplets and 5,616 timed calls. The table covers
the 144 per arm at 8 MiB under a reduced 8 MiB cap. We resampled whole triplets
10,000 times. No latency veto fired on any workload. Confirmation missed both
the minimum advantage and the positive lower bound. The stop rule prevented
the second confirmation CPU and final repetition. A separate validator verified
the confirmation statistics from raw samples. Only development had an independent
execution.

The worker logs record backward wall-clock steps of about 2.48 seconds relative
to monotonic elapsed time. These affected development block 24 D on CPU 4, block
25 D on CPU 9 and confirmation blocks 17 D and 44 A. Every observation remains
in the analysis. The measured calls used a monotonic clock.

## Capacity and integrity

Operators should compare these trials with the original [memory limits](protocol.md).
The 1 KiB traced peak was 268,440,294 bytes in A, 72,451 in C and 71,370 in D.
The largest untraced resident peak increase from A to D was 708 KiB. A stale
hint can reserve up to 8 MiB before the first read. All strategies still parse
the entire admitted export.

| Run | A | B, known size | C | D |
| --- | --- | --- | --- | --- |
| Dev 4 | [6/18](A-27931-4.json) | [18/18](B-27931-4.json) | [18/18](C-27931-4.json) | [18/18](D-27931-4.json) |
| Dev 9 | [6/18](A-27931-9.json) | [18/18](B-27931-9.json) | [18/18](C-27931-9.json) | [18/18](D-27931-9.json) |
| Confirm 4 | [6/18](A-68447-4.json) | [18/18](B-68447-4.json) | [18/18](C-68447-4.json) | [18/18](D-68447-4.json) |

All reports matched the [development](hint-27931.json) or
[confirmation](hint-68447.json) manifest when a preview succeeded.
[CPU 4](guard-4.json) and [CPU 9](guard-9.json) passed the original 19 controls
and 14 [descriptor checks](hint_guard.py.txt). The latter cover incorrect or
missing hints, short reads, a nonregular file, growth, overflow and malformed UTF-8.

[d]: https://github.com/lazarevtill/Morgan/commit/d732541cf25e822ce618ff61b23bee7e54d35cd7

## Rescore the original timing pairs

Engineers can audit all three decisions with Python 3.12 on Linux from the
checkout containing this report. The check below needs no model or new timing run.
Use the earlier [environment](replay.md) for the optional live replay on local fixtures.

```bash
set -euo pipefail
umask 077
study=$PWD/docs/measurements/2027-01-01-import-preview
(cd "$study" && sha256sum -c files.sha256)
work=$(mktemp -d)
echo "$work"
for name in capacity timing guard hint_guard hint_inputs hint_timing
do
  cp "$study/$name.py.txt" "$work/$name.py"
done
python -B - "$study" "$work" <<'PY'
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[2])
import hint_timing as h

root = Path(sys.argv[1])
for seed, cpu in [(27931, 4), (27931, 9), (68447, 4)]:
    def read(arm):
        return json.loads((root / f"{arm}-{seed}-{cpu}.json").read_bytes())

    report = read("time")
    assert report["heads"] == {"A": h.BASE, "C": h.BOUNDED, "D": "d732541cf25e822ce618ff61b23bee7e54d35cd7"}
    assert tuple(report["orders"]) == h.ORDERS and report["cpu"] == [cpu]
    expected = json.loads((root / f"hint-{seed}.json").read_bytes())["manifest"]
    assert report["sha256"] == {k: v["sha256"] for k, v in expected.items()}
    for arm in "ABCD":
        run = read(arm)
        assert run["arm"] == arm and run["manifest"] == expected and run["capacity_passed"]
    rows = report["triplets_ns_A_C_D"]
    assert all(len(rows[k]) == 48 for k in h.FLOOR_MS)
    results = {k: h.compare_case(rows[k], floor) for k, floor in h.FLOOR_MS.items()}
    tails = h.tail(rows["reduced"])
    assert report["results"] == results
    assert report["reduced_p95"] == json.loads(json.dumps(tails, default=float))
    assert h.decision(results, tails["CD"], seed) == report["decision"]
    print(seed, cpu, report["decision"], report["reduced_p95"]["CD"])
PY
```

## Repeat a measurement

Benchmark engineers can continue in the same shell. The script defaults to a
development run. Use the two development runs first and respect the [stop rules](hint.md).
To match our confirmation after checking development, start fresh with
`SEED=68447` and `CPU=4`. Use a full clone with the archived branches
`fix/bounded-import-preview` and `lab/preview-hint-read`.

```bash
cpu=${CPU:-4}
seed=${SEED:-27931}
A=$work/A
C=$work/C
D=$work/D
git worktree add --detach "$A" 9226100f5596468749b3f58f12690eca59c704ae
git worktree add --detach "$C" ae2b3fa9d2edbae854d1ae24daf8b770140cb227
git worktree add --detach "$D" d732541cf25e822ce618ff61b23bee7e54d35cd7
export HOME=$work/home TMPDIR=$work/tmp XDG_CONFIG_HOME=$work/config MORGAN_DATA_DIR=$work/data
mkdir "$HOME" "$TMPDIR" "$XDG_CONFIG_HOME"
export PYTHONHASHSEED=0 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
scripts=$work
run=$work
execute() (
  cd "$1"
  shift
  export PYTHONPATH=$PWD
  timeout -k 10 600 taskset -c "$cpu" python -B "$@"
)
cp "$study/hint-$seed.json" "$scripts/"
execute "$D" "$scripts/hint_guard.py" | cmp "$study/guard-4.json" -
execute "$A" "$scripts/hint_inputs.py" "$seed" | cmp "$scripts/hint-$seed.json" -
for arm in A B C D; do
  case $arm in
    A|B) tree="$A" ;;
    C) tree="$C" ;;
    D) tree="$D" ;;
  esac
  out="$run/$arm-$seed-$cpu.json"
  test ! -e "$out"
  execute "$tree" "$scripts/hint_inputs.py" "$seed" "$arm" > "$out"
done
python - "$scripts" "$run" "$seed" "$cpu" <<'PY'
import json, sys
from pathlib import Path
drivers, run, seed, cpu=sys.argv[1:]
m=json.loads((Path(drivers)/f'hint-{seed}.json').read_bytes())['manifest']
a,b,c,d=[json.loads((Path(run)/f'{arm}-{seed}-{cpu}.json').read_bytes())for arm in "ABCD"]
for arm,panel in zip('ABCD',(a,b,c,d),strict=True):
    print(arm,panel['memory_errors'],panel['capacity_passed'])
    assert panel['manifest']==m and panel['arm']==arm
    assert panel['capacity_passed'] and panel['cpu']==[int(cpu)]
for mode,key in [('trace','peak_traced_bytes'),('rss','rss_after_kib'),('rss','vmhwm_after_kib')]:
    x,y,z=[{t["case"]:t[key] for t in arm['trials'] if t['mode']==mode} for arm in (a,c,d)]
    assert x.keys()==y.keys()==z.keys()==m.keys()
    for name in m:
        print(key,name,x[name],y[name],z[name])
        if mode=='rss':
            assert z[name]-x[name]<=4096 or z[name]<=x[name]*1.10
        elif name=='small':
            assert x[name]-z[name]>=128*1024**2 and 5*z[name]<=x[name]
PY
test ! -e "$MORGAN_DATA_DIR"
out="$run/time-$seed-$cpu.json"
test ! -e "$out"
execute "$A" "$scripts/hint_timing.py" "$A" "$C" "$D" "$seed" > "$out"
python - "$scripts" "$run" "$seed" "$cpu" <<'PY'
import json, sys
from pathlib import Path
drivers, run, seed, cpu = sys.argv[1:]
m=json.loads((Path(drivers)/f'hint-{seed}.json').read_bytes())['manifest']
r=json.loads((Path(run)/f'time-{seed}-{cpu}.json').read_bytes())
assert r['heads']['D']=='d732541cf25e822ce618ff61b23bee7e54d35cd7'
assert r['sha256']=={k:v['sha256'] for k,v in m.items()}
assert r['cpu']==[int(cpu)]
print(r['decision'],r['reduced_p95'])
for k,v in r['results'].items():
 print(k,[(p,t['veto'],round(100*t['paired_change'],2),t['ns']['p95']) for p,t in v.items()])
PY
test ! -e "$MORGAN_DATA_DIR"
git worktree remove "$A"
git worktree remove "$C"
git worktree remove "$D"
```

Retain any changed decision with the new receipts. The rescore above covers the
recorded samples. Timings on another system need not match them.
