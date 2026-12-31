# Go release lookup tied indexed SQL on 45 dated questions

Developers choosing a store for a known branch and date should start with indexed SQL.
It answered every question with the correct source or abstention. Morgan and keyword
search ordered by date tied it. In a separate confirmation run, median warm lookup took
5.40 microseconds for SQL and 552 for Morgan. Morgan checked validity and support and
returned the full fact and source. The SQL query read one prejoined release row.

| Hypothesis | Owner | Baseline | Candidate | Dataset | Quality delta | Cost delta | Security | Independent reproduction | Decision | Evidence | Next step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| V, reproduce an indexed as-of lookup with source checks | Memory gate | Indexed SQLite | `98c4939` | Public Go releases, 30 + 15 questions | Zero, 45/45 each | Confirmation p50 5.21 → 526.74 µs | Reopen and separate withdrawal control passed | CPU 9 reproduced all labels, sources and intervals | Accept parity only | [Protocol](protocol.md), [confirmation](v-holdout9.json) | Use direct SQL for this standalone lookup |

## Results by retrieval policy

Reviewers can inspect all [development labels](v-dev.csv) and [confirmation labels](v-holdout.csv).
An exact result requires the intended version with its source ID and text, or an empty
answer before the branch exists. The 36 positive cases refer to 34 distinct source lines.
The [runner][runner] retains returned versions, the source catalog, validity intervals
and failure indices for every policy.

| Policy | Exact / 30 development | Exact / 15 confirmation | Sourced / 36 | Correctly empty / 9 | Future | Stale |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| No memory, always empty | 6 | 3 | 0 | 9 | 0 | 0 |
| Latest release ignoring cutoff | 6 | 5 | 11 | 0 | 34 | 0 |
| Date-filtered BM25 | 12 | 6 | 9 | 9 | 0 | 27 |
| Date-filtered keyword, latest first | 30 | 15 | 36 | 9 | 0 | 0 |
| Indexed SQL | 30 | 15 | 36 | 9 | 0 | 0 |
| Morgan fact plus evidence | 30 | 15 | 36 | 9 | 0 | 0 |

Each query supplies the branch key and date. BM25 ranks documents with the same branch
token by relevance, breaking ties by source ID. It has no reason to prefer the latest
date. Adding chronological order to the keyword control closes the gap. Direct SQL
also handles same-day releases by numeric patch. Nothing here measures general RAG,
historical extraction, semantic relevance or answer generation.

The three confirmation branches span 11 query dates. April 7, 2022 also occurs in
development. Eight release dates occur on both sides. Branches are disjoint. Every
branch contributes the same difference against SQL and date-ordered keyword lookup.
Their paired 95% branch bootstrap intervals are therefore zero to zero in each split.
These fixed cases provide no estimate of the error rate on other projects.

[runner]: ../../../tests/benchmarks/release_history.py

## What the separate costs include

Operators can use these paired runs to estimate the cost of retrieving a single
structured record on this machine. Ingestion excludes schema creation. File sizes
are after closing both connections. The SQL file also contains FTS5. Morgan stores
each observation, its private project metadata, evidence indexes and derived facts.
Ingestion uses separate gate operations to record the source and the fact.

Each arm completed eight warm blocks per run in alternating order, 240 individual
reads per development arm and 120 per confirmation arm. Times below are microseconds
per query. Traced Python peaks are medians of three separate full panels with all
results retained. Native SQLite allocations are outside these peaks.

| Split / CPU | Reader | Ingest ms | File KiB | p50 / p95 / p99 µs | Traced KiB |
| --- | --- | ---: | ---: | ---: | ---: |
| [Dev 4](v-dev4.json) | SQL | 101.73 | 64 | 5.17 / 6.73 / 17.57 | 16.62 |
| Dev 4 | Morgan | 362.20 | 304 | 509.64 / 741.59 / 829.39 | 287.51 |
| [Dev 9](v-dev9.json) | SQL | 100.45 | 64 | 5.37 / 8.86 / 18.18 | 16.62 |
| Dev 9 | Morgan | 281.78 | 304 | 608.77 / 829.29 / 889.95 | 288.09 |
| [Confirmation 4](v-holdout4.json) | SQL | 54.53 | 44 | 5.21 / 7.54 / 10.34 | 9.15 |
| Confirmation 4 | Morgan | 152.92 | 252 | 526.74 / 700.78 / 759.31 | 162.62 |
| [Confirmation 9](v-holdout9.json) | SQL | 62.34 | 44 | 5.40 / 9.69 / 12.60 | 9.15 |
| Confirmation 9 | Morgan | 175.54 | 252 | 551.87 / 713.63 / 800.75 | 162.08 |

The CPU 9 process ran on the same host. Both implementations returned identical
observations after reopening their databases. The [synthetic withdrawal test][guard]
also checks that a revised source cannot revive a superseded fact. It verifies
scope, original provenance and exact read behavior across restart. Those checks are
separate from the public results. SQL did not implement the same lifecycle policies.

[guard]: ../../../tests/unit/memory/test_release_support.py

## Repeat the observations

Engineers can replay all non-timing outcomes from the checkout with this report,
using Bash, [development dependencies](../../../CONTRIBUTING.md) and the
[recorded environment and input hashes](protocol.md). Raw release code remains
outside the checkout and is read as text. The Go Authors' [release table][source]
uses a [BSD license][license]. The labels were hand-transcribed from their
[published history](https://go.dev/doc/devel/release).

The source has 134 dated version rows. Two marked future are excluded. Branches
1.9 to 1.14 provide 81 events, yielding 79 daily facts. On October 17, 2019, both
1.12 and 1.13 published two patches. The later numeric patch defines the day, with
both events still readable. Branches 1.15 to 1.17 provide 41 events and 41 facts.
These dates define a simulated history at day precision.

An independent parser verified source line numbers, dates and intervals on both splits.
The auxiliary parser's SHA-256 was
`1e11093a3bdfdf230913a34ea3b05d996d5979146d9c0ad0c0cff9cdddc16cc9`.
The following replay uses the published runner. Expect costs to vary.

[source]: https://raw.githubusercontent.com/golang/website/f68e91e4c93d31a0aaf99926b4897c77571e6e81/internal/history/release.go
[license]: https://go.googlesource.com/website/+/f68e91e4c93d31a0aaf99926b4897c77571e6e81/LICENSE

```bash
set -eu
record=$PWD/docs/measurements/2026-12-31-release-history
work=$(mktemp -d)
runner=$work/release_history.py
git show 6991a67c76c1870419eb198dcda96d3287e034dd:tests/benchmarks/release_history.py > "$runner"
git worktree add --detach "$work/base" 98c49391e0e689aca86d11352760b2f4be01a54f
curl -fsSL 'https://raw.githubusercontent.com/golang/website/f68e91e4c93d31a0aaf99926b4897c77571e6e81/internal/history/release.go' -o "$work/go.txt"
(
  cd "$work/base"
  export HOME=$work XDG_CONFIG_HOME=$work/config MORGAN_DATA_DIR=$work/data TMPDIR=$work
  export PYTHONPATH=$PWD PYTHONHASHSEED=0 PYTHONNOUSERSITE=1
  export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
  for split in dev holdout; do
    for cpu in 4 9; do
      name=v-$split$cpu.json
      timeout 300 taskset -c "$cpu" python -B "$runner" "--$split" \
        "$work/go.txt" "$record/v-$split.csv" > "$work/$name"
      python -B - "$record/$name" "$work/$name" <<'PY'
import json, pathlib, sys
def stable(path):
    data = json.loads(pathlib.Path(path).read_bytes())
    for field in ("blocks_ns", "ingestion_ns", "p50_p95_p99_ns", "python_peak_bytes"):
        data.pop(field)
    return data
if stable(sys.argv[1]) != stable(sys.argv[2]):
    raise SystemExit("Replay differs")
PY
    done
  done
)
git worktree remove "$work/base"
python -B -m pytest -q tests/unit/test_release_history.py tests/unit/memory/test_release_support.py
echo "$work"
```
