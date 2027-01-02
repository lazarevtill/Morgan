# Repeat the atomic turn cost screen

Engineers can verify the results on a Linux checkout with the
[test dependencies][setup]. The recorded environment used CPython 3.12.3,
SQLite 3.45.1 and sqlite-vec 0.1.9. Use an offline virtual environment and
a filesystem supporting WAL. Review the [protocol](protocol.md) before timing.

## Check the recorded decision

A reviewer can recompute the fractions without a database. These commands
check the runner hash, raw timings and agreement of the workload and final
row checks. Both executions stopped after attribution.

```bash
set -euo pipefail
umask 077
folder=docs/measurements/2027-01-01-turn-write
driver=$PWD/tests/benchmarks/turn_write.py
hash=6368204062fc311c32c3fb92d8a8a08d57fee76c9eb627be26e71d68dc50af03
echo "$hash  $driver" | sha256sum -c -
python -B - "$folder" "$hash" <<'PY'
from pathlib import Path
import json, sys
from tests.benchmarks.turn_write import BASE, TREE, score
a, b = (json.loads((Path(sys.argv[1]) / f"turn{cpu}.json").read_bytes()) for cpu in (4, 9))
for cpu, report in [(4, a), (9, b)]:
    assert (report["base"], report["tree"], report["cpu"]) == (BASE, TREE, cpu)
    assert report["runner_sha256"] == sys.argv[2]
    assert report["decision"] == "stop" and len(report["cells"]) == 6
    for key, data in report["cells"].items():
        summary = score(data["blocks"])
        assert summary == data["summary"]
        if data["events"] == 4096:
            assert summary["valid"] and not summary["opportunity"]
            print(cpu, key, summary)
        for k, v in data.items():
            if k not in {"blocks", "summary"}:
                assert a["cells"][key][k] == b["cells"][key][k]
PY
```

## Measure on a private copy

Benchmark maintainers can run the same code after a squash using the report's
driver and a detached product tree. Use the same shell at the report root.
The command below records the baseline as the checkout head. The archived runs
used the driver commit as the checkout head. Both use the same package tree.
Compare the fixture and final-row digests before studying the timings.

```bash
out=$(mktemp -d)
echo "$out"
git worktree add --detach "$out/src" 9226100f5596468749b3f58f12690eca59c704ae
(
  cd "$out/src"
  test "$(git rev-parse HEAD:morgan_brain)" = 5748509d27dc91e2bedda633afb2a0568148e0f2
  test -z "$(git status --porcelain)"
  ulimit -v 524288
  for cpu in 4 9
  do
    home=$out/cpu$cpu
    mkdir -p "$home/tmp" "$home/config" "$home/data"
    env -i HOME="$home" TMPDIR="$home/tmp" XDG_CONFIG_HOME="$home/config" \
      MORGAN_DATA_DIR="$home/data" PATH="$PATH" PYTHONPATH="$PWD" PYTHONHASHSEED=0 \
      PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
      timeout 240s taskset -c "$cpu" python -B "$driver" > "$out/turn$cpu.json"
  done
)
git worktree remove "$out/src"
```

[setup]: ../../../CONTRIBUTING.md
