# Handbook evidence and ranking decisions

Contributors can use this ledger to distinguish a decision-order correction from two
unsuccessful navigation proposals. Continue from the [previous wave][prior]. All three
experiments use [the same Morgan base][main]. Only the first changes the product.

## Results

Reviewers can trace each verdict to the paired measurements and control failures.
Differences are in percentage points. Repeated synthetic requests and public proposals
have different units and should never be pooled.

| Hypothesis | Owner | Baseline | Candidate | Dataset | Quality delta | Cost delta | Security | Independent reproduction | Decision | Evidence | Next step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Later adopted replacements should lead | Handbook maintainer | 192/384 | 384/384 | Synthetic original confirmation | +50, tied full graph caller | Same request limit, time unmeasured | 12 expected denials, pinned source and lifecycle checks | 5,780 requests on separate checkouts | ACCEPT for review after two revisions | [All panels][succession] | Review [#223][pr] alongside [#224][evidence] |
| A reranker can recover the referenced prose without moving literals down | Benchmark engineer | Numeric first match 38/52 | Perfect reordering at most 16/52 | Public KEP development | −42.31 | Full ID instead of numeric at 20 adds 321,324 bytes in total | Read-only public snapshot | Identical ranking receipt on a second checkout | REJECT | [Ranking](results.json) | Keep literal priority |
| Earliest line can retain every prior hit | Client engineer | 38/52 | 51/52 | Same KEP development | +25, one lost | Same 52 requests and bytes | 104 correct absences, pin checks | Independent rerun agreed except two build times | REJECT | [Client](client-9.json) | Leave confirmation sealed |

## Dependencies and scope

Use this sequence to reconstruct what the experimenters knew at each decision. The second
screen used development findings from the first. Neither justified a live service experiment.

```mermaid
flowchart LR
  M[Main d046439e] --> G[Decision graph controls]
  G --> S[Two rejected revisions]
  S --> P[Ordering fix under review]
  M --> D[KEP protocol and labels]
  D --> R[Literal tier ceiling]
  R --> X[Reject reordering]
  X --> C[Client protocol and SQL controls]
  C --> L[Reject on proposal 961]
  L --> U[Keep 87 proposals unopened]
```

| Frozen artifact | Commit |
| --- | --- |
| First protocol | `185e454257f0b108dc83bdb7a7f7df056676f322` |
| Manifest and labels | `5764c68334cc92fb138419b500509f3f78dcccb0` |
| Ranking driver | `b827ce6ce83d8c83da17972e57015a4545e0e69d` |
| First scores | `063bc06de61feb0b13e5d4d0367423f8be9e711e` |
| Client protocol | `7866fbaa2c9c484078947789c07dec305b883437` |
| Client comparisons and controls | `732895d307386158fa6184143b8a42873fa39e67` |
| Paired client receipts | `5732669c7bc3fe6e54c86fce073e5b2a3e098ba1` |

## Next work in priority order

Maintainers should weigh the following by impact, effort and evidence. Each item remains
separate from document ranking.

1. Check repeated fields in strict generated answers before a turn commits. This is a small
   validation change with a direct persistence oracle. Verify error precedence too.
2. Isolate cancellation during existing local model cleanup. A workspace lock remained held
   in the handbook CI run and in separate main-branch fixtures. The cause needs a controlled
   test. Preserve immediate reacquisition and the guardian's finite deadline.
3. Defer any new section lookup until a separate task supplies evidence that users want the
   opening passage or a qualifying prose paragraph. Do not use these development errors to
   claim held-out gains or require a server feature for readers who have the pinned tree.

[prior]: https://github.com/lazarevtill/Morgan/blob/e2023e5eb1f1fdb2078b832d3a1863db52184af3/docs/measurements/2027-01-01-annotation-cost/wave.md
[main]: https://github.com/lazarevtill/Morgan/tree/d046439ec52519357627ae08ec51989b933b0056
[succession]: https://github.com/lazarevtill/Morgan/blob/8fbef25d31c1ac56598b60f8b793b0aa1b5fe145/docs/measurements/2027-01-01-decision-succession/README.md
[pr]: https://github.com/lazarevtill/Morgan/pull/223
[evidence]: https://github.com/lazarevtill/Morgan/pull/224
