# Two dated citations for a known browser API

**Prefer exact SQL when the full key is known.** Engineers retrieving published
browser compatibility records can use an index on the key and release date.
It returned the correct pair for all 799 confirmation keys. [Morgan][base] and
date-filtered SQLite FTS5 returned identical IDs and got 628 pairs right.
Only the exact lookup abstained correctly on all 51 missing earlier records
while also finding their later citations. This study changes no runtime behavior.

## What counted as a pair

Reviewers can use the [protocol](protocol.md) to check how each reader handled
the same synthetic query. The key supplies the full case-sensitive API path and
desktop browser. Each of two release cutoffs allows one complete record. Both
source IDs must match, even for unchanged values. A missing earlier record
requires abstention. The exact SQL reader required key equality
and chose the latest eligible observation. Both FTS readers used BM25. The cutoffs
date the documentation. They cannot establish when browsers implemented a feature.

The [admission screen](admission.md) sampled 160 small API files present in both
MDN browser compatibility data releases, v5.0.0 and v6.0.0, under CC0 1.0.
Of 2,535 candidate keys, [983 were excluded](admission.json) for ambiguous or
missing URLs (312), unmatched identities (333), uncertain absences (129) or
ineligible support statements in the newer (163) or older (46) release.
Files sharing an interface name or URL stayed together. Seven components
had no remaining cases. Separate corpora held 1,491 and 1,547 records.

## Complete pairs and uncertainty

Retrieval maintainers can compare exact pair counts and the percentages in
parentheses. Each percentage averages within a component first, then weights
each component equally. Larger interfaces therefore have less influence than
they would in the raw success fraction.

| Reader | Development, 77 components | Confirmation, 76 components |
| --- | ---: | ---: |
| Empty | 0/753 (0%) | 0/799 (0%) |
| Exact SQL | 753/753 (100%) | 799/799 (100%) |
| Undated FTS | 0/753 (0%) | 0/799 (0%) |
| Dated FTS | 617/753 (83.58%) | 628/799 (81.17%) |
| Morgan | 617/753 (83.58%) | 628/799 (81.17%) |

The next table gives Morgan minus each control in percentage points with 95%
paired intervals from 10,000 bootstrap samples of components, seed 9381.

| Control | Development | Confirmation |
| --- | ---: | ---: |
| Empty | 83.58 (78.77 to 88.17) | 81.17 (76.41 to 85.71) |
| Exact SQL | −16.42 (−21.23 to −11.83) | −18.83 (−23.59 to −14.29) |
| Undated FTS | 83.58 (78.77 to 88.17) | 81.17 (76.41 to 85.71) |
| Dated FTS | 0 (0 to 0) | 0 (0 to 0) |

The [gain rule](protocol.md#decision-and-uncertainty) required five points on each
panel, positive lower bounds and no new false returns on missing observations or
wrong-date hits on the requested key. Morgan cleared it only against undated FTS.
That reader ignores the cutoff and repeats the same answer, so it cannot
supply two distinct citations or abstain only at the earlier date. Empty correctly
abstained on all missing records. Morgan made extra errors there, failing that
comparison despite the positive difference in complete pairs.

## Where the readers missed

Engineers investigating stale evidence can separate wrong keys from wrong dates.
Morgan used keyword-only `MemoryGate.recall` with an effective cutoff and explicit
revision links. Dated FTS used the corresponding active intervals. Both returned
1,261 and 1,323 correct citations and no wrong-date hits on the requested key.

| Category | Development pairs, both readers | Confirmation pairs, both readers |
| --- | ---: | ---: |
| Changed | 31/50 (69.61%) | 59/90 (58.10%) |
| Unchanged | 586/688 (85.86%) | 569/658 (86.81%) |
| Absent earlier | 0/15 (0%) | 0/51 (0%) |

Each of the two dated readers returned 245 wrong keys in development and 275 in
confirmation. These counts **include** all 15 and 51 false returns on missing
records. Earlier absences came from only four and nine components.

Undated FTS returned 644 and 695 correct citations, 630 and 640 stale hits,
14 and 55 future hits and 218 and 208 wrong keys across the same two panels.
Its false returns on missing records overlap those errors.

## Lookup cost

Operators can compare p50 / p95 / p99 in microseconds for two passes in opposite
reader orders. Each operator timed 3,012 development and 3,196 confirmation
lookups per reader. Measurements include result construction and exclude scoring.

| Reader | Dev CPU 11 | Dev CPU 9 | Confirm CPU 11 | Confirm CPU 9 |
| --- | ---: | ---: | ---: | ---: |
| Empty | 0.22 / 0.30 / 0.41 | 0.17 / 0.19 / 0.23 | 0.22 / 0.39 / 0.62 | 0.27 / 0.30 / 0.33 |
| Exact SQL | 5.69 / 9.61 / 42.91 | 3.14 / 5.29 / 12.54 | 5.79 / 9.87 / 43.18 | 6.02 / 8.21 / 22.21 |
| Undated FTS | 984.87 / 2372.12 / 5087.92 | 616.61 / 1186.08 / 1487.24 | 816.87 / 1557.25 / 1702.33 | 869.72 / 1338.31 / 1530.65 |
| Dated FTS | 1012.52 / 1965.04 / 4075.51 | 619.06 / 1154.66 / 1945.22 | 718.47 / 1038.71 / 1362.98 | 967.70 / 1697.71 / 4570.37 |
| Morgan | 12253.35 / 24948.88 / 30702.60 | 8479.78 / 13889.83 / 17948.09 | 11057.72 / 23109.51 / 31144.55 | 10587.76 / 18803.55 / 25684.83 |

Cold and warm reads share each distribution. SQL and Morgan perform different
scope and lineage checks. The tests used in-memory SQLite on one host, one
synthetic owner and one project. No model, embeddings or inference calls were
used. These results cannot establish deployment latency, multi-user isolation,
natural-language answer quality or performance on arbitrary date ranges.

## Reproduction

Independent operators can replay the [frozen driver][driver] in a clean checkout
of [the measured revision][base]. Use LF files, Linux on WSL2, CPython 3.12.3,
SQLite 3.45.1 with FTS5, sqlite-vec 0.1.9 and Pydantic 2.14.4. The reference host
was a Ryzen AI Max+ 395. CPU 11 ran the primary tests. An independent operator
on CPU 9 used a separate checkout. Both repeated each panel with identical
outputs apart from the `measurement` field.

| Panel | Primary | Independent |
| --- | --- | --- |
| Development | [CPU 11](primary-dev.json) | [CPU 9](replica-dev.json) |
| Confirmation | [CPU 11](primary-confirm.json) | [CPU 9](replica-confirm.json) |

Start in this study directory with the development environment active. Set
`checkout` to an absolute path to the clean product checkout. Run the
[admission commands](admission.md#replay) first and retain `corpus`. The data
fetch needs network access. The Bash commands below run offline. Use `cpu=9`
on the independent checkout. Compare the inputs, output digests and scores
before interpreting timings.

```bash
set -euo pipefail
umask 077
study=$PWD
cmp "$corpus/receipt.json" admission.json
cpu=11
out=$(mktemp -d)
export HOME="$out" TMPDIR="$out/tmp" XDG_CONFIG_HOME="$out/config" MORGAN_DATA_DIR="$out/data"
mkdir "$TMPDIR" "$XDG_CONFIG_HOME" "$MORGAN_DATA_DIR"
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$checkout"
export PYTHONPATH="$PWD"
for panel in dev confirm; do
  taskset -c "$cpu" timeout 300 python -B -P "$study/bench.py.txt" "$panel" "$corpus" > "$out/$panel.json"
  python -B -I - "$out/$panel.json" "$study/primary-$panel.json" "$study/replica-$panel.json" <<'PY'
import json, sys
from pathlib import Path
rows = [json.loads(Path(name).read_bytes()) for name in sys.argv[1:]]
for row in rows:
    print(row["panel"], row.pop("measurement"))
assert rows[0] == rows[1] == rows[2]
PY
done
```

[base]: https://github.com/lazarevtill/Morgan/commit/d046439ec52519357627ae08ec51989b933b0056
[driver]: https://github.com/lazarevtill/Morgan/blob/f3110dec9d96e504084fbe4e2a2f3a7366569421/docs/measurements/2027-01-02-browser-observations/bench.py.txt
