# Complete cited evidence in 2,048 bytes

Engineers assembling small context packages can use this result to distinguish finding
a relevant source from including enough of it. The strongest simple method recovered
all required sentences for **92 of 158** claims. Combining document and sentence ranks
reached **95**. Standalone SQLite reached the same 95. Keep the current runtime.
The [parent-first follow-up](parent.md) recovered more complete claims but lost source
coverage. The [wave report](./wave.md) puts both decisions in context.

| Hypothesis | Owner | Baseline | Candidate | Dataset | Quality delta | Cost delta | Security | Independent reproduction | Decision | Evidence | Next step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M, combine document and sentence ranks | Retrieval | Best of 11 nonfusion policies | Morgan keyword retrieval and rank fusion at `622dd81` | Screened SciFact dev | +1.90 points on complete claims, zero over raw fusion | Same 2,048-byte cap and zero model calls | Scope, source and citation checks passed | All 3,738 outcomes and 14 package hashes matched | Reject | [Run](m-dev.json), [Replication](independent-m-dev.json) | See [parent-first results](parent.md) |

## Evidence quality

Reviewers should judge the [frozen criteria](protocol.md) against complete claims. Every
required document must contribute all sentences of at least one annotated rationale.
A single hit from a multi-sentence rationale is insufficient. Contradictory evidence
counts too. The receipt records every scored outcome, including 109 unannotated queries
separately. These 109 received nonempty packages in every nonempty retrieval arm.
They have no corpus-wide negative labels and cannot establish false recall or abstention.

| Parents | Packing | Complete / 158 | Complete documents / 179 | Mean source recall | Source MRR | Mean bytes |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| None | Empty JSON | 0 | 0 | 0.0000 | 0.0000 | 2.0 |
| Unrestricted | Global sentence rank | 88 | 95 | 0.8307 | 0.6574 | 2,033.3 |
| Morgan or native FTS | Whole abstracts | 71 | 75 | 0.4599 | 0.4747 | 1,711.4 |
| Morgan or native FTS | Lead sentences | 28 | 29 | 0.8613 | 0.7863 | 2,029.5 |
| Morgan or native FTS | Matching sentences | 91 | 99 | 0.8771 | 0.6694 | 2,019.5 |
| Morgan or native FTS | Rank fusion | 95 | 103 | 0.8834 | 0.7281 | 2,020.9 |
| Distinct terms | Whole abstracts | 71 | 75 | 0.4599 | 0.4747 | 1,704.4 |
| Distinct terms | Lead sentences | 28 | 29 | 0.8613 | 0.7852 | 2,029.7 |
| Distinct terms | Matching sentences | 92 | 100 | 0.8771 | 0.6692 | 2,020.9 |
| Distinct terms | Rank fusion | 95 | 103 | 0.8834 | 0.7273 | 2,019.5 |

Source recall is the mean fraction of required documents with any emitted sentence.
Source MRR uses the first relevant document in order of first appearance. The 14 arms
include four pairs with identical package hashes. The SQL control using Morgan's query
compiler reproduces all four Morgan outputs here. SQL sorts tied parents by string ID.
The unchanged Morgan keyword path leaves its tie order to SQLite. Do not assume identical
ordering for another corpus.

The gain over the strongest nonfusion control was three wins, 155 ties and no losses.
The 95% interval was 0 to 4.29 percentage points, below the five-point target. The mean
source recall gain was 0.63 points. Against raw fusion both gains were zero. We resampled
140 source or text components with replacement 10,000 times, choosing the strongest
control anew for each draw. The two runs shared a corpus and host. They verify computation
without supplying independent test claims.

All three wins involved single documents and single sentences. Both arms covered 1 of
10 multi-document claims and 10 of 22 claims with a multi-sentence rationale. They covered
66 of 105 supporting claims. Fusion covered 29 of 53 contradictory claims versus 26 of 53.

## Where evidence was lost

Engineers choosing a follow-up can inspect this [post-hoc diagnosis](diagnosis.json).
The standalone checker uses labels only after ranking. It finds the smallest complete
set by taking the cheapest alternative in each required document, counting every citation
and separator. It then tests the three-sentence cap, parent availability and matching
sentences in sequence. Each claim is counted once at the first failed step.

| First failure | Native SQL fusion | Distinct matching | Native SQL fusion, multi-document only |
| --- | ---: | ---: | ---: |
| Byte or per-document limit alone | 0 | 0 | 0 |
| Required parent outside the 20 retrieved | 13 | 13 | 6 |
| No fitting set among the matching sentences | 7 | 7 | 1 |
| Feasible set missed by packing | 43 | 46 | 2 |
| Complete | 95 | 92 | 1 |

These are ceilings with the benefit of annotations. They do not predict the gain from
a new ranking rule. This diagnostic covers the standalone controls. Matching emitted
packages does not establish equality of every unselected parent.

## Independent reproduction

Use the [release and attribution details](protocol.md) before obtaining the public archive.
The screen retained 4,401 of 5,183 documents. Of 300 development claims it excluded
18 for filtered gold documents, three for text alone and 12 for both. No training claims
entered this experiment. The annotated cohort had previously been measured for document
retrieval. This study makes no answer-quality or production claim.

The [runner][m-runner] and tests were frozen at
`622dd81e66d12e81a66302d4515244572359e007` after a synthetic tie check caught
rounding in rank fusion. The protocol commit was `908271f0b2a29a0ce5e5cd32a5ef1ce53c303571`.
Both used the memory implementation at `f2d8857d41928d60f456461b61afdf7f076c91cc`.
CPU 4 took 7.12 seconds to index and 14.70 seconds to evaluate all arms. CPU 9 took 7.25
and 16.04 seconds. These are combined diagnostics. No per-arm latency claim follows.

Use a clean Linux checkout with the [development dependencies](../../../CONTRIBUTING.md)
and versions in the protocol. Keep the public archive outside the repository. Choose one
available CPU. The [independent scorer](score.py) rebuilds both decisions from each receipt
using the repository’s [bootstrap helper](../../../tests/benchmarks/handbook_requests.py).
It needs the development dependencies and checkout on `PYTHONPATH`. The
[SQLite checker](oracle.py) recreates the cohorts, returns, citation packages and scores
using the shared exclusion expression and stop list. It checks every package digest
before emitting the diagnostic file. The original and independent runs differ only in
processor and timing fields.

```bash
set -eu
record=$PWD/docs/measurements/2026-12-31-rationale-budget
archive=/absolute/path/to/data.tar.gz
work=$(mktemp -d)
git worktree add --detach "$work/run" 622dd81e66d12e81a66302d4515244572359e007
(
  cd "$work/run"
  export PYTHONPATH=$PWD PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
  taskset -c 4 python -B tests/benchmarks/rationale_budget.py --dev "$archive" > "$work/dev.json"
  python -B "$record/score.py" "$work/dev.json"
  python -B "$record/oracle.py" "$work/dev.json" "$archive" > "$work/diagnosis.json"
)
cmp "$record/diagnosis.json" "$work/diagnosis.json"
git worktree remove "$work/run"
echo "$work"
```

For an exact check, both scored row arrays have SHA-256
`bcf406a34222d35f62e3d970ee5e4afb508df8ad31799231b3bf73227d856711`
using sorted keys and compact JSON. Raw claims, abstracts and generated answers are absent.

[m-runner]: https://github.com/lazarevtill/Morgan/blob/622dd81e66d12e81a66302d4515244572359e007/tests/benchmarks/rationale_budget.py
