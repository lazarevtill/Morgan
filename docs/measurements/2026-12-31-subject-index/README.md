# Keep the existing fact indexes

Storage maintainers should reject automatic installation of an index on
`facts(subject)`. The index reduced work for selective reads but missed the
[full-read target](protocol.md) in one of two development runs. Both near-capacity
fixtures also lost the ability to open for normal team use under the page limit.
No schema change was applied to Morgan. See the [wave decisions](wave.md).

## Read and write cost

Benchmark engineers can compare [CPU 4](v2-dev4.json) and the
[independent CPU 9 run](v2-dev9.json). Each used the same 4,096 synthetic
versions of 128 keys on one host. The 40 weighted requests include 37 distinct
subject and cutoff combinations. Each pair contained 160 timed requests per arm
for selection, then another 160 per arm for selection plus scoped evidence
on hits. All four comparisons won eight of eight alternating pairs.

| CPU | Operation | Median paired saving | 95% paired interval | Median block p50 / p95 / p99 in µs, original → indexed |
| --- | --- | ---: | ---: | --- |
| 4 | Selection | 39.99% | 32.64–46.11% | 566 / 717 / 758 → 368 / 560 / 622 |
| 4 | Full | 24.53% | 13.07–32.74% | 908 / 1,065 / 1,166 → 687 / 904 / 1,002 |
| 9 | Selection | 34.32% | 29.77–40.16% | 641 / 849 / 1,030 → 436 / 645 / 771 |
| 9 | Full | **19.56%** | 8.57–29.22% | 1,033 / 1,356 / 1,569 → 797 / 1,128 / 1,289 |

The decision uses paired totals. The latency percentiles are descriptive.
On CPU 9 the full saving was 28.22% when the original ran first and 18.87%
when it ran second. Reweighting the full reads to 90% shared subjects gave
estimated savings of 14.08% and 10.51%. These observations cannot determine
a deployment's traffic or a hardware-independent effect. No confirmation ran.

| CPU | Extra first open | Extra reopen | Full reads to recover first open | Event and fact writes/s, original → indexed |
| --- | ---: | ---: | ---: | ---: |
| 4 | 5.82 ms | 27.77 µs | 28 | 207 → 221 |
| 9 | 6.65 ms | 18.85 µs | 34 | 171 → 172 |

Throughput divides 64 by median total write seconds. Installation excludes
migration preparation. The closed file grew by 104 KiB before writes and 108 KiB
after them. Maximum sampled sidecars grew from 4,078,640 to 4,173,400 bytes.
Both runs used under 58 MiB peak process RSS and under 11 MiB sampled disk.
The whole harness took 24.84 s and 28.78 s. It called no models.

## Correctness and capacity

Operators can inspect [the lifecycle control](v2-safe4.json) before considering
any future index. Both arms returned the same scoped records, author, support,
revision and interval fields. Same-time ordering, failed writes, withdrawn support,
restart, active-file erasure, snapshot retention and restore checks passed.
The original and indexed runs also matched on hashes of reads and writes.
No conclusion about other deployments or previously delivered content follows.

A selective lookup fell from 23,401 to 1,040 SQLite VM steps. A broad selection
stayed at 59,152. On the seven-fact control the cost rose from 720 to 724 steps.
After adding 256 owners with the same subject it rose from 1,489 to 2,005.
The index contains no owner or project key.

| Synthetic team space | Pages under 2,048-page cap | Control short write | Index under cap | Uncapped build then cap check |
| --- | ---: | --- | --- | --- |
| Zero facts | 2,048 | Accepted | SQLITE_FULL | 2,049 pages, refused |
| 128 facts | 2,046 | Accepted | SQLITE_FULL | 2,052 pages, refused |

A synthetic occupancy table fills space in 4,096-byte pages. The limited build
rolled back and preserved all facts. The second path simulates installing the
index before enforcing the limit. No operator database was opened.

## Reproduce the decision

Reviewers can rescore the receipts without new timings. Use a full Git checkout,
the [development dependencies](../../../CONTRIBUTING.md) and the environment
in the [protocol](protocol.md). The scored [runner][runner] and [control][guard]
are pinned separately. Keep assertions enabled. Compare the digests and criteria
when replaying on other hardware. Timing values may vary.

```bash
set -eu
record="$PWD/docs/measurements/2026-12-31-subject-index"
python -B -m pytest -q tests/unit/test_subject_index.py
python -B - "$record" <<'PY'
import json, pathlib, sys
from tests.benchmarks.subject_index import score
root = pathlib.Path(sys.argv[1])
for cpu in (4, 9):
    data = json.loads((root / f"v2-dev{cpu}.json").read_bytes())
    decision = score(data)
    if decision != data["decision"]:
        raise SystemExit("Score differs")
    print(cpu, decision["primary"]["full"]["median"], decision["failed"])
PY
```

For a new measurement, run from the recorded base. The final comparison also
checks that the safety control reproduces exactly on the recorded stack.
The runner requires CPUs 4 and 9 on Linux. Do not advance to confirmation.

```bash
set -eu
work=$(mktemp -d)
record="$PWD/docs/measurements/2026-12-31-subject-index"
git show 45f4feaa0fa08c7d9b1d426e4eaf253b9a8c246e:tests/benchmarks/subject_index.py > "$work/run.py"
git show c21148f5e01ce085d99ae5499b78438cffa057fd:tests/benchmarks/subject_safety.py > "$work/safety.py"
git worktree add --detach "$work/base" 98c49391e0e689aca86d11352760b2f4be01a54f
(
  cd "$work/base"
  export HOME=$work XDG_CONFIG_HOME=$work/config MORGAN_DATA_DIR=$work/data TMPDIR=$work
  export PYTHONPATH=$PWD PYTHONHASHSEED=0 PYTHONNOUSERSITE=1
  export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
  for cpu in 4 9; do
    timeout 300 taskset -c "$cpu" python -B "$work/run.py" --dev > "$work/dev$cpu.json"
  done
  taskset -c 4 python -B "$work/safety.py" > "$work/safe.json"
  cmp "$record/v2-safe4.json" "$work/safe.json"
)
git worktree remove "$work/base"
echo "$work"
```

[runner]: https://github.com/lazarevtill/Morgan/blob/45f4feaa0fa08c7d9b1d426e4eaf253b9a8c246e/tests/benchmarks/subject_index.py
[guard]: https://github.com/lazarevtill/Morgan/blob/c21148f5e01ce085d99ae5499b78438cffa057fd/tests/benchmarks/subject_safety.py
