# Parent-first packing lost source coverage

Engineers choosing how to pack citations into 2,048 bytes should keep the current runtime.
Grouping matches by document completed **107 of 158 claims**, up from 95 with rank fusion.
Mean source recall fell **3.99 percentage points**, exceeding the prespecified two-point
loss limit. The [wave report](./wave.md) records the decision alongside [experiment M](README.md).

| Hypothesis | Owner | Baseline | Candidate | Dataset | Quality delta | Cost delta | Security | Independent reproduction | Decision | Evidence | Next step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P, exhaust each ranked document's matches first | Retrieval | Best of 14 prior methods | Morgan keyword recall and parent-first packing | Screened SciFact development claims | +7.59 points complete, −3.99 points source recall | Same byte cap and zero model calls | Single owner and project, citations checked | All 4,539 outcomes and 17 package hashes matched | Reject | [Run](p-dev.json), [repeat](independent-p-dev.json) | Stop before confirmation |

## What changed

Retrieval engineers can isolate the ordering change using the [frozen plan](parent-protocol.md).
The [diagnosis of M](README.md#where-evidence-was-lost) found 43 claims where a complete
set fit among matching sentences but native SQLite fusion missed it. That observation
motivated P on the same development cohort. The results are exploratory.

P took the top 20 documents and visited their matching body sentences in document rank order.
Within a document it kept the original global sentence ranking. It packed up to three whole
sentences per document, skipping items that did not fit. The limit includes citation IDs,
text, escaping and JSON punctuation. The runner reproduced all 14 earlier methods before
comparing three new variants on the same 4,401 documents.

## Why the rule failed

Reviewers should apply both parts of the quality gate. A complete claim requires every
sentence in at least one annotated rationale from **each** required document. Source recall
credits a document for any emitted sentence and averages the fraction covered per claim.
Supporting and contradictory evidence both count.

| Method | Complete claims / 158 | Complete documents / 179 | Sources present / 179 | Mean source recall | Source MRR | Mean bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Morgan fusion | 95 | 103 | 150 | 88.34% | 0.7281 | 2,020.9 |
| Morgan parent-first | 107 | 114 | 142 | 84.36% | 0.7834 | 2,017.8 |
| Native SQLite parent-first | 107 | 114 | 142 | 84.36% | 0.7834 | 2,017.8 |
| Distinct-term SQLite parent-first | 107 | 114 | 142 | 84.36% | 0.7824 | 2,018.4 |

The gain in complete claims cleared the five-point minimum and the positive lower bound.
The 95% bootstrap interval was **+2.47 to +13.21 points**. Each of 10,000 draws with seed
301 resampled 140 components linked by shared sources or equivalent claim text, kept all
claims within each selected component and chose the strongest prior method again.
Claims received equal weight. The recall guard compares against the highest prior mean
recall on the full cohort. All deltas use unrounded values.

Against Morgan fusion, P covered fewer sources on 12 claims, more on four and the same
number on 142. The largest subgroup drop was on the ten multi-document claims. Only one
was complete under either policy. Subgroups overlap and are descriptive.

| Claims | Count | Complete with fusion | Complete with P | P wins / ties / losses on completion | Mean source recall, fusion → P |
| --- | ---: | ---: | ---: | ---: | ---: |
| All annotated | 158 | 95 | 107 | 15 / 140 / 3 | 88.34% → 84.36% |
| Supporting | 105 | 66 | 75 | 11 / 92 / 2 | 91.83% → 88.97% |
| Contradictory | 53 | 29 | 32 | 4 / 48 / 1 | 81.45% → 75.22% |
| Multiple documents | 10 | 1 | 1 | 0 / 10 / 0 | 55.83% → 42.83% |
| Any multi-sentence rationale | 22 | 10 | 13 | 3 / 19 / 0 | 76.52% → 79.70% |

Both standalone SQLite variants tied Morgan on every claim's completion and source recall.
The separate Morgan advantage was zero points with a 95% interval of zero to zero. Native
SQLite used Morgan's query compiler and reproduced its package hash. Distinct terms produced
a different hash. All three used the same ordering rule. No confirmation run followed.

## Scope and reproduction

Benchmark engineers can check the [original inputs, licenses and exclusions](protocol.md)
before repeating this comparison. Of 300 development claims, 33 were excluded by the original
screen. The 109 admitted claims without annotations all received nonempty Morgan parent-first
packages. They lack corpus-wide negative labels. No answer accuracy or abstention was scored.

The [plan][p-plan] was frozen at `7871558361a2dda657d5c14ed6ec529bea73f61c`.
The [runner][p-runner] at `01386b5833cbc0634cec125f4b0a762af37a0792` retained the
memory implementation at `f2d8857d41928d60f456461b61afdf7f076c91cc`.
CPU 4 took 7.18 seconds to index and 14.28 to evaluate all methods together. The independent
run on CPU 9 took 6.18 and 13.74 seconds respectively. These combined times cannot isolate
the cost of P. The same host and cohort support computational replication only.

From the repository root with the [development dependencies](../../../CONTRIBUTING.md)
installed on Linux, set the archive path and select an available CPU. The [scorer](score.py)
recomputes the decision from individual outcomes. The [SQLite checker](oracle.py) uses the
archive to reconstruct packages and scores. Its diagnostic output covers the two original
controls from M. Both receipts differ only in CPU and elapsed times.

```bash
set -eu
record=$PWD/docs/measurements/2026-12-31-rationale-budget
archive=/absolute/path/to/data.tar.gz
work=$(mktemp -d)
git worktree add --detach "$work/run" 01386b5833cbc0634cec125f4b0a762af37a0792
(
  cd "$work/run"
  export PYTHONPATH=$PWD PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
  taskset -c 9 python -B tests/benchmarks/rationale_budget.py --dev "$archive" > "$work/p.json"
  taskset -c 9 python -B "$record/score.py" "$work/p.json"
  taskset -c 9 python -B "$record/oracle.py" "$work/p.json" "$archive" > "$work/diagnosis.json"
)
cmp "$record/diagnosis.json" "$work/diagnosis.json"
git worktree remove "$work/run"
echo "$work"
```

To check the recorded result without the corpus, run
`PYTHONPATH=../../.. python -B score.py independent-p-dev.json` from this directory.
The scorer uses the same [bootstrap helper](../../../tests/benchmarks/handbook_requests.py)
as the authenticated handbook study. It should print
two failed decisions and the SHA-256 of the compact, sorted-key JSON rows
`4578cb1625f6b2532f6fa7d8c7c89ba0db948bf6bcab915b8982e81bdb749528`.

[p-plan]: https://github.com/lazarevtill/Morgan/blob/7871558361a2dda657d5c14ed6ec529bea73f61c/docs/measurements/2026-12-31-rationale-budget/parent-protocol.md
[p-runner]: https://github.com/lazarevtill/Morgan/blob/01386b5833cbc0634cec125f4b0a762af37a0792/tests/benchmarks/rationale_budget.py
