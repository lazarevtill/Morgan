# Re-embedding after an import reuses an ID

For maintainers reviewing [#239][pr], **accept the repair for review**. In each of two
synthetic panels, main installed six stale vectors and left four replacements without a
vector. All ten mismatches survived reopening. The [candidate][head] matched a fresh index
on all 52 schedules in each panel. The cost was up to one extra pass after erasure.

## What changed in the index

Storage reviewers can use these [paired schedules](protocol.md) to distinguish a stale
vector from a missing one. Each run used a temporary SQLite database and a second
connection. A write could arrive during the first document batch or the first closing
fingerprint check. The reference indexed only the surviving events.

| Panel | Starting events | [Main][base] correct | Candidate correct |
| --- | ---: | ---: | ---: |
| Development | 17 | [42/52](main-dev.json) | [52/52](candidate-dev.json) |
| Confirmation | 33 | [42/52](main-confirmation.json) | [52/52](candidate-confirmation.json) |

The panels used disjoint IDs and text, with the same schedule design. In each panel
the ten failures all followed a forget and reimport under the same ID.

- In six cases, the replacement inherited a vector computed from the earlier text.
  The vector order and scores changed. The fused top-eight result still matched.
- In four cases, Morgan planned to keep the original vector. Forget removed that
  vector. The replacement had none, even in two cases with identical text. The
  reported counts and fused result also differed from the reference.

The repair in `morgan_brain/memory/reembed.py` reads the generation and space before the
opening fingerprint. It checks the generation again under the final write lock.
After a change with the same space, Morgan discards prepared vectors and the list
of retained IDs. It rebuilds staging from current rows outside the lock, keeping
the original fingerprint as the reference. A second detected change stops the run.
If the generation advanced and the space changed, the interrupted operation refuses
to replace the competing index. First registration alone does not advance the
generation. Check the active model before retrying a refusal.

## How much work repeated

Operators can use these totals to estimate extra requests for these schedules. Each
cell gives main → candidate. Document counts include repeat submissions. One fingerprint
request sends five fixed strings. The totals exclude setup, reference indexing and probes.

| Panel | Action | Runs | Documents | Document batches | Fingerprint requests |
| --- | --- | ---: | ---: | ---: | ---: |
| Development | Stable | 4 | 66 → 66 | 6 → 6 | 8 → 8 |
| Development | Append | 8 | 140 → 140 | 18 → 18 | 20 → 20 |
| Development | Forget with or without reimport | 40 | 676 → 1,330 | 72 → 128 | 88 → 120 |
| Confirmation | Stable | 4 | 130 → 130 | 10 → 10 | 8 → 8 |
| Confirmation | Append | 8 | 268 → 268 | 26 → 26 | 20 → 20 |
| Confirmation | Forget with or without reimport | 40 | 1,316 → 2,610 | 112 → 208 | 88 → 120 |

All twelve stable and append receipts per panel were unchanged. Each stable run had
two fingerprint requests. An append during the closing check required a third.
Each candidate run crossing erasure had three. The largest such run submitted 35
documents in development and 67 in confirmation. Neither arm submitted text absent
from the live set at the observed request boundaries. An erasure cannot recall an
in-flight request. Continuous additions alone can still keep the command running.

## Competing models and repeated interruptions

Recovery reviewers can use the [12 model controls](controls.md) to compare the reported
model with the durable index. [Main](main-controls.json) passed 11. In the remaining
case, Bravo replaced Alpha while an Alpha backfill waited. That backfill reported five
retained Alpha vectors although Bravo was active. The [candidate](candidate-controls.json)
refused the interrupted backfill, preserved Bravo and passed all 12. The other eleven
receipts matched. The checks included reopening, snapshot restore and restoring the
safety copy.

The [six supplemental controls](repeat.md) test the proposed retry policy separately.
The [candidate](candidate-repeat.json) passed all six. Even erasing an empty project
repeated all three documents. A second interruption or a conflicting fingerprint
under the same model name, width and space ID caused a refusal. Cancellation and
model drift during the second pass left prior commits intact. Explicit retries
succeeded. Two successive additions required batches of three, one and one.

Only the append case on [main](main-repeat.json) met this supplemental policy.
Main never started the second pass needed to inject cancellation, drift or another
erasure. Counting those differences as additional observed data losses would
overstate the evidence.

## What happens during the opening fingerprint

Operators checking the limits of the guard can replay three further schedules on
the [candidate][head]. These follow-up probes were added after the decision.
They do not enter the 52-case panels.

- A [competing rebuild](opening.py.txt) commits while the first command waits for
  its opening fingerprint. The second model has width 8 or 16. In [both cases](opening.json)
  the first command refuses to commit. After reopening, a fresh retry with the new model
  keeps all five vectors. The wider rebuild causes five extra submissions to the old
  embedder before the refusal. Earlier requests cannot be recalled.
- A second connection makes only a [first registration](registration.py.txt) in a
  database with no active model. The generation stays at zero.
  The [forced rebuild](registration.json) then installs its requested model and five vectors.
  Reopening preserves the result.
  This case does not test concurrent writes by the newly registered model.

## Replay the comparisons

Independent engineers can reproduce the stored JSON with the [original environment][env]
and LF checkouts. Use the [frozen panel and model drivers][frozen] and the
[supplemental driver][repeat]. Start at this report's root. Set `A` and `B` to absolute
paths of clean main and candidate checkouts. Choose an available logical CPU.
The model and repeat drivers exit 1 on the recorded main outcomes. Compare their
complete output as well as their status.

```bash
set -euo pipefail
umask 077
d=$PWD/docs/measurements/2027-01-01-restage
test "$(git -C "$A" rev-parse HEAD)" = d046439ec52519357627ae08ec51989b933b0056
test "$(git -C "$B" rev-parse HEAD)" = 83579f02bea8a92e231df99f4bde61dfb7363764
out=$(mktemp -d)
run() (
  cd "$1" || exit 2
  shift
  tmp=$(mktemp -d "$out/run.XXXXXX") || exit 2
  env -i PATH="$PATH" HOME="$tmp" TMPDIR="$tmp" XDG_CONFIG_HOME="$tmp/config" \
    MORGAN_DATA_DIR="$tmp/data" PYTHONPATH="$PWD" PYTHONHASHSEED=0 PYTHONNOUSERSITE=1 \
    OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    timeout 120 taskset -c "${CPU:-4}" python -B -P "$@"
)
run "$A" "$d/stage.py.txt" --manifest | cmp - "$d/inputs.json"
for panel in dev confirmation
do
  for arm in main candidate
  do
    checkout=$A
    if [[ $arm == candidate ]]
    then
      checkout=$B
    fi
    for n in 1 2 3
    do
      run "$checkout" "$d/stage.py.txt" "$panel" | cmp - "$d/$arm-$panel.json"
    done
  done
done
for driver in controls repeat
do
  status=0
  run "$A" "$d/$driver.py.txt" > "$out/$driver.json" || status=$?
  test "$status" = 1
  cmp "$out/$driver.json" "$d/main-$driver.json"
  run "$B" "$d/$driver.py.txt" | cmp - "$d/candidate-$driver.json"
done
for driver in opening registration
do
  run "$B" "$d/$driver.py.txt" "$d" | cmp - "$d/$driver.json"
done
```

To check the paired outcomes and cost table directly from the receipts, keep `d`
set as above. Each printed tuple gives documents, document batches and fingerprint
requests for one arm.

```bash
python -B -I - "$d" <<'PY'
import json
import sys
from pathlib import Path

def read(name):
    return json.loads((Path(sys.argv[1]) / (name + ".json")).read_bytes())

def cost(rows):
    calls = [size for row in rows for size in row["calls"]]
    batches = [size for size in calls if size != "F"]
    return sum(batches), len(batches), calls.count("F")

for panel in ("dev", "confirmation"):
    a, b = [read(f"{arm}-{panel}")["cases"] for arm in ("main", "candidate")]
    assert len(a) == len(b) == 52
    bad = [row for row in a if row["issues"]]
    assert len(bad) == 10 and sum(row["old"] for row in bad) == 6
    assert sum(bool(row["missing"]) for row in bad) == 4
    assert sum("fused" in row["issues"] for row in bad) == 4
    for x, y in zip(a, b, strict=True):
        assert x["schedule"] == y["schedule"] and x["actual"] == x["reopened"]
        assert not y["issues"] and not x["obsolete"] and not y["obsolete"]
        assert x["expected"] == y["expected"] == y["actual"] == y["reopened"]
        if x["schedule"][1] in ("stable", "append"):
            assert x == y
    for action in ("stable", "append", "forget"):
        def select(row):
            label = row["schedule"][1]
            return (label if label in ("stable", "append") else "forget") == action
        print(panel, action, cost(filter(select, a)), cost(filter(select, b)))

a, b = [read(f"{arm}-controls")["cases"] for arm in ("main", "candidate")]
assert len(a) == len(b) == 12 and all(row["passed"] for row in b)
assert not a[0]["passed"] and a[1:] == b[1:]
assert b[0]["first"]["outcome"] == "refused" and b[0]["final"] == b[0]["intermediate"]
assert [r["case"] for r in read("main-repeat") if not r["issues"]] == ["append"]
assert len(read("candidate-repeat")) == 6
assert all(not r["issues"] for r in read("candidate-repeat"))
PY
```

## Evidence limits

Reviewers assessing replication should count each schedule once. Two operators each
ran three fresh processes per arm and panel on the same host. The first used CPU 4
for main and CPU 6 for the candidate. The second used CPU 9, running main first on
development and the candidate first on confirmation. The receipts matched across
repetitions and operators. Both sets of controls also matched across operators.

The [first candidate][first] passed. Only the registration explanation in
`docs/ARCHITECTURE.md` changed before the final revision. The checks passed again
on that revision, including 777 focused local tests, Ruff lint and formatting,
strict mypy and Bandit.

These deterministic fixtures use fake embeddings, synthetic events and local
SQLite connections. They bypass export parsing. They cannot estimate production
interruption rates, retrieval quality on real questions, latency or provider costs.

[pr]: https://github.com/lazarevtill/Morgan/pull/239
[base]: https://github.com/lazarevtill/Morgan/tree/d046439ec52519357627ae08ec51989b933b0056
[head]: https://github.com/lazarevtill/Morgan/tree/83579f02bea8a92e231df99f4bde61dfb7363764
[env]: protocol.md#reproduce
[frozen]: https://github.com/lazarevtill/Morgan/commit/314a24063c62a264216ff96fbb4c5b5bff6aa7e3
[repeat]: https://github.com/lazarevtill/Morgan/commit/e9f34bcd562d1152c2fa63bc163826e13a28ae44
[first]: https://github.com/lazarevtill/Morgan/commit/58333f4d701c77aec1e536f3374143fcd0e2fec0
