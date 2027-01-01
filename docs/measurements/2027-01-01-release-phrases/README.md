# A Go version lookup needs no new Morgan syntax

For a structured release catalog, use indexed SQLite equality. It returned
the correct source or nothing on every query and had the lowest median among the
complete methods. For clients already storing notes in Morgan, the two phrases below
tied SQLite on delivery using one scoped recall. **Reject a core parser change**
for this task. No model, embedding, migration or new option is needed.

## One call for either spelling

Client developers can search both `1.17.8` and `go1.17.8` through one authorized gate.
Supply a bare three-part version. The stored text must contain a separate
whitespace-delimited version field.

```python
import re

from morgan_brain.models import MemoryQuery


async def find_release(gate, user_id, project, version):
    if not re.fullmatch(r"1\.[0-9]+\.[0-9]+", version):
        raise ValueError("Expected a three-part Go 1 version")
    phrase = version.replace(".", "_")
    result = await gate.recall(
        MemoryQuery(
            user_id=user_id, project=project, text=f"{phrase} go{phrase}",
            keyword_only=True, top_k=8,
        )
    )
    expected = {version, "go" + version}
    matches = [m for m in result.memories if expected.intersection(m.content.split())]
    return matches[0] if matches else None
```

The [compiler and tokenizer](protocol.md#nine-retrieval-policies) explain the difference.
A bare number or a user-quoted number becomes a search for any component. With
underscores, Morgan passes one quoted string per spelling and FTS5 looks for adjacent
tokens in order. If all rows use one spelling, the corresponding single phrase
sufficed. The other single phrase missed every positive in that layout.

The field check matters. Spaces, slashes, hyphens and the start of a longer dotted
sequence all matched the token phrase in synthetic controls. The check rejected
all four. A corrected row stopped delivering the old version and returned the new
one before and after reopening. Neither another owner nor another project contributed
a hit. A version next to a comma can fail this check. A valid row below rank eight
is unreachable. This example assumes one authoritative row per release.

## First hits and delivered evidence

Reviewers can compare rank and delivery on [122 releases](protocol.md#fixed-input-and-query-panels).
The same questions cover both layouts. Branch uses a version field after a branch
token. Prefixed uses `go1.17.8`. Each positive has one relevant source line. Both
CPU runs reproduced every ordered list and delivery.

| Panel and layout | Raw first | Dual first | Gain in points (95% interval) | Raw MRR@8 / nDCG@8 | Raw exact delivery | Dual exact delivery |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dev, branch | 41/75 | 75/75 | +45.33 (28.57–58.51) | .717 / .784 | 74/75 | 75/75 |
| Dev, prefixed | 11/75 | 75/75 | +85.33 (80.49–90.00) | .403 / .512 | 63/75 | 75/75 |
| Confirmation, branch | 22/38 | 38/38 | +42.11 (37.50–46.67) | .739 / .804 | 38/38 | 38/38 |
| Confirmation, prefixed | 6/38 | 38/38 | +84.21 (75.00–86.67) | .466 / .591 | 37/38 | 38/38 |

Exact delivery on positives equaled Recall@8. On confirmation the field check alone
recovered all 38 branch rows from Raw's eight candidates. Dual improved first hits by
16 there without improving delivery. In the prefixed layout it recovered one extra
delivery. Dual, direct FTS phrases and indexed SQL had identical lists, MRR@8 and
nDCG@8 of 1, and no hits on the six development and three confirmation misses.

Quoted matched Raw exactly. Mixed combined Raw and Dual and kept all positive
first hits. All three returned candidates on **every** absent query. The field
check withheld them all. No arm delivered a wrong source. Empty missed every
positive. The [intervals](protocol.md#quality-and-integrity-decision) resample
six development or three confirmation branches. These derived identifiers tell
us little about natural questions or other corpora.

## Latency and storage

Operators can compare pooled p50 / p95 / p99 in microseconds including the
field check. The ratios give the median and range of eight block p95s for Dual
divided by Raw. Each arm ran 648 timed queries per development layout and 328 per
confirmation layout per CPU. All medians stayed below 1.10, though one block reached 1.775.

| Panel, CPU, layout | Raw | Dual | SQL | Paired p95 ratio (range) |
| --- | ---: | ---: | ---: | ---: |
| Dev 4 branch | 4160.9 / 13736.1 / 15105.4 | 2269.6 / 9450.2 / 12774.7 | 8.9 / 12.2 / 38.0 | 0.674 (0.608–1.524) |
| Dev 4 prefixed | 1969.5 / 2994.5 / 3452.7 | 1236.2 / 2387.4 / 3178.0 | 6.1 / 9.0 / 23.8 | 0.726 (0.593–1.434) |
| Dev 9 branch | 2151.1 / 4765.0 / 7815.3 | 1157.2 / 1737.8 / 2200.8 | 6.3 / 9.0 / 23.4 | 0.505 (0.251–0.887) |
| Dev 9 prefixed | 2054.1 / 3063.5 / 3502.4 | 1254.8 / 2273.8 / 3296.8 | 6.2 / 8.4 / 24.1 | 0.707 (0.417–1.080) |
| Confirmation 4 branch | 1884.6 / 2088.9 / 2187.1 | 1047.1 / 1193.0 / 1247.9 | 5.8 / 7.0 / 15.8 | 0.583 (0.540–0.610) |
| Confirmation 4 prefixed | 1980.3 / 5013.4 / 7301.9 | 1429.3 / 3295.9 / 5958.2 | 6.3 / 11.2 / 64.6 | 0.654 (0.345–1.775) |
| Confirmation 9 branch | 4164.3 / 10520.0 / 13002.5 | 2358.3 / 5780.4 / 9342.7 | 8.4 / 16.3 / 73.7 | 0.685 (0.109–1.366) |
| Confirmation 9 prefixed | 1943.4 / 2842.3 / 3411.7 | 1190.5 / 1387.5 / 1731.4 | 6.1 / 7.5 / 13.5 | 0.620 (0.486–0.676) |

Raw returned eight candidates on every query. Dual returned one for every positive
and none for every miss. Timings therefore include different amounts of work
to load records and check fields.

SQLite stored both direct indexes in 64 KiB and ingested 122 rows in 213–886 ms.
Morgan used 300 KiB for branch and 296 KiB for prefixed, ingesting in 264–847 ms.
Each release had its own transaction. The SQL control filters owner and project
on static rows. Its task omits revision checks and lineage. Peak process RSS ranged
from 54,160 to 55,072 KiB. Both operators used the same host.

## Reproduce and check the receipts

Independent engineers can rerun the [frozen driver][freeze] and inspect [its inputs](manifest.json).
The [protocol][design] fixes source licensing, the split, hardware and gates. Use
Ubuntu WSL2 with Python 3.12.3, SQLite 3.45.1, sqlite-vec 0.1.9 and the
[development dependencies](../../../CONTRIBUTING.md). Download the linked Go table
as text. Set absolute paths `GO_FILE`, `REPORT` (this directory) and `BASE` (a clean
checkout at `d046439ec52519357627ae08ec51989b933b0056`). Run from an empty scratch
directory outside both checkouts with the isolated environment active.

```bash
set -euo pipefail
out=$PWD
export HOME="$out" XDG_CONFIG_HOME="$out/config" MORGAN_DATA_DIR="$out/data"
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$BASE"
export PYTHONPATH=$PWD
f=$REPORT/lookup.py.txt
python -B -P "$f" --manifest "$GO_FILE" | cmp - "$REPORT/manifest.json"
for panel in dev confirmation; do
    for cpu in 4 9; do
        file=$out/$panel-$cpu.json
        taskset -c "$cpu" python -B -P "$f" "$panel" "$GO_FILE" --timing > "$file"
        python -I -c 'import json,sys; assert json.load(open(sys.argv[1]))["quality_pass"]' "$file"
    done
done
```

The [first development run](dev-4.json) took 25.12 s and [confirmation](confirmation-4.json)
9.80 s. The [second development run](dev-9.json) took 17.51 s and
[confirmation](confirmation-9.json) 14.76 s. To compare either set of four files,
run this check in their directory. It recomputes first hits and delivery from source
line labels, checks all nine lists across operators and tests the paired cost limit.

```python
import json
from pathlib import Path
from statistics import median

for panel, count, missing in (("dev", 75, 6), ("confirmation", 38, 3)):
    a, b = [json.loads(Path(f"{panel}-{cpu}.json").read_bytes()) for cpu in (4, 9)]
    assert a["manifest"] == b["manifest"] and a["questions"] == b["questions"]
    for layout in ("branch", "prefixed"):
        x, y = (run["layouts"][layout] for run in (a, b))
        labels = x["labels"]
        assert labels == y["labels"] and labels.count(None) == missing
        assert len(labels) == count + missing
        rows = x["ranked_and_delivered_lines"]
        assert rows == y["ranked_and_delivered_lines"] and len(rows) == 9
        assert all(len(r) == 8 for r, _ in rows["Raw"])
        assert x["scores"] == y["scores"] and x["quality_pass"] and y["quality_pass"]
        for arm, hits in rows.items():
            pairs = list(zip(hits, labels, strict=True))
            first = sum(r[:1] == [target] for (r, _), target in pairs if target)
            exact = sum(pick == target for (_, pick), target in pairs if target)
            assert exact == x["scores"][arm]["exact_positive"]
            assert first / count == x["scores"][arm]["hit1"]
            assert all(pick is None or pick == target for (_, pick), target in pairs)
            if arm in ("Dual", "FTS", "SQL"):
                assert first == count and [pick for _, pick in hits] == labels
        for run in (x, y):
            blocks = run["cost"]["elapsed_ns"]
            i = (len(labels) * 95 - 1) // 100
            ratios = [sorted(d)[i] / sorted(r)[i]
                      for d, r in zip(blocks["Dual"], blocks["Raw"], strict=True)]
            assert len(ratios) == 8 and median(ratios) <= 1.10
```

[design]: https://github.com/lazarevtill/Morgan/commit/df0cc7edf205767a33ae81fa05c2f2742ff7be14
[freeze]: https://github.com/lazarevtill/Morgan/commit/829886f8b3bf5b58e1fa726141a4f0e2e5ed5b5a
