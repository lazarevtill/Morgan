# No tie break cleared the stronger phrase control

Retrieval maintainers can stop testing tie breaks on this development collection.
When a question contained the complete subject of a matching fact, giving that
fact priority over other BM25 matches scored **0.90300 nDCG@8**. Even placing the
gold fact first in every tied group would score at most 0.92077 with Morgan's
current primary scores and eligibility. The remaining 0.01777 falls short of the
[required 0.020](subject-protocol.md) on this fixed panel.

| Hypothesis | Owner | Baseline | Candidate | Dataset | Quality delta | Cost delta | Security | Independent reproduction | Decision | Evidence | Next step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Count exact subject terms to break ties | Retrieval | Whole subject then BM25 | Optimistic stable bound | Same 965 questions | At most −0.05370 nDCG@8 | Eight slots, no inference | Public records only | CPU 9 matched | Reject | [First](subject-4.json), [repeat](subject-9.json) | Leave evaluation unscored |

## Why the comparison changed

Benchmark authors should compare methods that can all see the subject field. The
[original screen](README.md) used flat text. Here the contenders also receive field
boundaries. Weighting the subject twice helped BM25. Testing a contiguous subject phrase
before using BM25 order did better still. We checked every matching row before limiting.
All original list hashes matched. Unit column weights reproduced every flat BM25 list.

| Method | Hit@1 | Hit@8 | MRR@8 | nDCG@8 |
| --- | ---: | ---: | ---: | ---: |
| Current gate | 0.65026 | 0.82902 | 0.70748 | 0.73671 |
| BM25, unit weights | 0.68342 | 0.87979 | 0.75444 | 0.78537 |
| BM25, double subject weight | 0.72435 | 0.89326 | 0.78755 | 0.81369 |
| BM25, quadruple subject weight | 0.72280 | 0.88705 | 0.78409 | 0.80960 |
| Complete subject first, then BM25 | 0.86736 | 0.93316 | 0.89296 | 0.90300 |
| Optimistic stable subject bound | 0.76528 | 0.92850 | 0.82358 | 0.84930 |

The upper bound for the one proposed rule lost by 0.05724 and 0.05017 in the two orders.
The paired 95% interval for its average gap was −0.06960 to −0.03829. Hit@8 loss of
0.00466 stayed within the guard. We stopped before scoring an implementation.

The full gold subject appeared in 739 questions. There were 931 distinct subjects for
944 facts. Questions targeting a known subject therefore often have little competition
from facts about the same subject. The phrase control is a strong comparator on this
sample. Reversed relations and real projects with many facts per subject remain open.
Labels were reused after the first study, so the interval is exploratory. Neither
confirmation data nor any production memory was scored.

## Repeat the comparison

Engineers using the [original replay environment](README.md#replay) can verify both
receipts. Set `data` to the absolute path containing the two downloaded JSON files.
Run in Bash at this report revision with CPUs 4 and 9 available. The runner checks the
original data, source and result hashes. The two outputs differ only in the CPU field.

The [runner](../../../tests/benchmarks/subject_ties.py) at
`5451c80ac7d931b3a88fe5d1c711dc384de30501` took 38.52 s and 87,988 KiB peak
RSS on CPU 4 and 35.21 s and 87,836 KiB on CPU 9.

```bash
set -euo pipefail
work=$(mktemp -d)
record=docs/measurements/2027-01-01-fact-ranking
git archive 9226100f5596468749b3f58f12690eca59c704ae | tar -x -C "$work"
git archive HEAD "$record/development.json" tests/benchmarks/{fact,subject}_ties.py |
  tar -x -C "$work"
for cpu in 4 9; do
  (
    cd "$work"
    sha256sum -c <<'HASHES'
69de29e0c3d2d931d5bdb39f6a6ecc07d5ab7e58c80912ce974daf75c71b23ca  tests/benchmarks/subject_ties.py
HASHES
    mkdir -p "run-$cpu"/{home,config,data,tmp}
    run="$PWD/run-$cpu"
    env -i PATH="$PATH" PYTHONPATH="$PWD" PYTHONHASHSEED=0 \
      HOME="$run/home" TMPDIR="$run/tmp" XDG_CONFIG_HOME="$run/config" \
      MORGAN_DATA_DIR="$run/data" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
      timeout 600 taskset -c "$cpu" python -B -m tests.benchmarks.subject_ties \
      "$data/dev.json" "$data/eval.json" > "$run/receipt.json"
  )
  cmp "$record/subject-$cpu.json" "$work/run-$cpu/receipt.json"
done
echo "$work"
```
