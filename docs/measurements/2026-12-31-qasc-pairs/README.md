# QASC cannot supply two disjoint pools of 4,096 statements

Retrieval engineers can rule out the [planned comparison](protocol.md) before building
an index. The 9,060 labelled rows contain **7,671 distinct normalized statements**.
Two disjoint pools require 8,192. The shortfall is 521 even before filtering.
There are also only 193 disjoint question components for two panels requiring at
least 100 each. The largest joins 6,388 questions.

| Hypothesis | Owner | Baseline | Candidate | Dataset | Quality delta | Cost delta | Security | Independent reproduction | Decision | Evidence | Next step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A2, prefer a pair sharing a nonquestion term | Retrieval | Keyword and coverage controls | Linked pairs | QASC train and validation | Unmeasured | Unmeasured | Public input screen only | Independent grouping confirmed both capacity failures | Defer | [Receipt](a2-screen.json) | Check unique sources and component counts before selecting a corpus |

## Where the capacity went

Reviewers can trace every exclusion in the [preflight](../../../tests/benchmarks/qasc_pairs.py).
The lexical screen excluded 349 training and 31 validation rows. To separate related
questions we then excluded 5,871 training rows in components touching validation. The
remaining 1,914 training rows supplied development and distractors for both panels.
The 895 retained validation questions clear the 80% retention gate.

| Split | Questions | Components | Distinct gold sources | Sources with distractors |
| --- | ---: | ---: | ---: | ---: |
| Development | 512 | 68 | 538 | 888 |
| Confirmation | 895 | 52 | 823 | 1,683 |

The [independent grouping](a2-independent.json) identified components by the smallest
surviving question ID. One component lost its smallest ID during filtering. This changed
assignment to the two inventories, giving 875 and 1,696 notes. With the minimum fixed
before screening, as in the runner, the [replay](a2-independent-replay.json) matched all
four ordered question and note hashes. Both choices fail the same gates. We ran no
retrieval, generated no answers and drew no new split.

## Reproduce the capacity check

Engineers can run the check from Linux with the [development setup](../../../CONTRIBUTING.md)
plus PyArrow 24.0.0 in an isolated environment. The two [public files][data] are from
the Allen Institute. The [protocol](protocol.md) lists the paper, CC BY 4.0 attribution,
transformations and exact hashes. We projected the four columns on Windows and ran the
screen on Linux. A failed preflight followed by a successful byte comparison is expected.

[data]: https://huggingface.co/datasets/allenai/qasc/tree/a34ba204eb9a33b919c10cc08f4f1c8dae5ec070/data

```bash
set -eu
record=$PWD/docs/measurements/2026-12-31-qasc-pairs
work=$(mktemp -d)
git worktree add --detach "$work/run" 492b55379cb96b92eb5b2ded6c175b548f174200
(
  cd "$work"
  base=https://huggingface.co/datasets/allenai/qasc/resolve/a34ba204eb9a33b919c10cc08f4f1c8dae5ec070/data
  for split in train validation; do
    file=$split-00000-of-00001.parquet
    curl -fsSL "$base/$file" -o "$file"
  done
  python -I -B - <<'PY'
import hashlib, json, pathlib
import pyarrow, pyarrow.parquet as pq
assert pyarrow.__version__=="24.0.0"
checks={"train":"b9a297b5ab55f1605c7682ffbb7042c26d7ecb9ff1e1aa5a820d4e791c8302d1","validation":"d1ae34ae13c5fce2c55305372c203c6cdb789728d0d7e5ea2956d55bc33f40ae"}
dest=pathlib.Path(".")
for split,digest in checks.items():
    source=dest/(split+"-00000-of-00001.parquet")
    if hashlib.sha256(source.read_bytes()).hexdigest()!=digest:
        raise ValueError("input hash mismatch")
    table=pq.ParquetFile(source).read(columns=["id","question","fact1","fact2"],use_threads=False)
    path=dest/(split+".jsonl")
    with path.open("xb") as out:
        for row in table.to_pylist():
            line=json.dumps(row,ensure_ascii=False,separators=(",",":"))+"\n"
            out.write(line.encode("utf-8"))
    print(split,table.num_rows,hashlib.sha256(path.read_bytes()).hexdigest())
PY
  cd run
  PYTHONPATH=$PWD python -B - "$work" <<'PY'
from pathlib import Path
import sys
from tests.benchmarks.qasc_pairs import load, normalize
pools = load(Path(sys.argv[1]))
keys = {normalize(f) for rows in pools.values() for r in rows for f in (r.fact1, r.fact2)}
if len(keys) != 7671:
    raise SystemExit("Distinct statement count changed")
PY
  if PYTHONPATH=$PWD python -B tests/benchmarks/qasc_pairs.py "$work" preflight \
    > "$work/check.json"; then
    echo "Expected a failed preflight" >&2
    exit 1
  fi
  cmp "$work/check.json" "$record/a2-screen.json"
)
git worktree remove "$work/run"
echo "$work"
```
