# Fact history, retrieval feasibility and memory costs

Maintainers can use this wave to review two adapter changes and retain two existing readers.
The [previous wave][prior] ([#185](https://github.com/lazarevtill/Morgan/pull/185))
records earlier controls.
The [capability matrix][bounds] ([#178](https://github.com/lazarevtill/Morgan/pull/178))
defines Morgan's responsibilities and current limits. Acceptance means ready for review.

## Decisions

Reviewers can follow each PR and measurement to check the exact code and workload.
J and Z report paired changes on one host. The second CPU adds no new histories.

| HYPOTHESIS | OWNER | BASELINE | CANDIDATE | DATASET | QUALITY DELTA | COST DELTA | SECURITY | INDEPENDENT REPRODUCTION | DECISION | EVIDENCE | NEXT STEP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| J, index handbook terms | Team service | Scan `f2d8857` | Guards `0976332`, postings `9827e9b`, compact `50fd0ad` | Synthetic Git handbooks | Identical ranks and citations | Guards saved 4.71% in development. Postings saved 34.20% on confirmation but retained up to 30.34 MiB more. Compact saved 14.39% in development against a 20% target | Scope and revocation matched | 1.33%, 38.05%, 15.64% saved, same memory veto | REJECT | [#186][j] [original][jc] [compact][jd] | Keep scan |
| Q, follow cited titles | Retrieval | Keyword order | Title matches | MuSiQue-Ans v1.0 dev | Unranked, 1,685 of 2,417 eligible against 1,692 required | Unmeasured | Public input screen only | Both split hashes matched | DEFER | [#187][q] [screen][qs] | Preserve longer chains |
| X, show fact validity in evidence | CLI | `f2d8857` | `b714767` | Three histories at four cutoffs | 1 → 12 distinct displays | 660 → 1,849 UTF-8 bytes total | JSON and warnings unchanged | All 12 displays reproduced | ACCEPT | [#188][x] [outputs][xo] | Check shared quoting in proposal previews |
| Y, list facts at an instant | CLI and MCP | `cc91292` | `8a20a28` | Two synthetic insertion orders | 0 → 32 correct ID sets with echoed times | One gate call per success, zero opens on invalid input | Scope and provenance matched | Replay logs identical | ACCEPT | [#189][y] [results][yr] | Check that servers echo the cutoff |
| A2, pair facts by shared terms | Retrieval | Keyword and coverage controls | Linked pairs | QASC train and validation | Unranked, 7,671 of 8,192 statements and 193 of 200 components available | Unmeasured | Public input screen only | Both shortfalls reproduced, replay matched four hashes | DEFER | [#190][a] [screen][as] | Check capacity first |
| Z, keep source IDs in SQLite | Storage | `cc91292` | `744840d` | Synthetic 64 and 4,096 events | Same ordered sources and basis | Sparse capture saved 129.00 KiB against 192 required. Small capture used 3.06% more | Scope and malformed controls matched | 129.23 KiB saved, small capture used 3.03% more | REJECT | [Report](README.md) [CPU 4](z-dev4.json) [CPU 9](z-dev9.json) | Keep current selector |

## Dependencies and exclusions

Engineers repeating these comparisons can use the graph to separate revisions and stop rules.
X and Y exercise different interfaces over existing fact semantics. Later corrections can
change what applies at an earlier instant. Neither test reconstructs past database snapshots.

```mermaid
flowchart LR
    A[f2d8857] --> J[J guards and postings] --> D[Compact index] --> R[Retain scan]
    A --> Q[Q title screen] --> H[No ranking]
    A --> X[X display] --> V[Adapter review]
    A --> B[cc91292]
    B --> Y[Y cutoff] --> V
    B --> P[A2 pair screen] --> H
    B --> Z[Z selection and capture] --> S[Leave confirmation unused]
```

The local checks used synthetic histories or public data, without inference. They leave
answer quality, reader comprehension, production isolation and deployment costs open.
No matched comparison establishes a benefit over conventional RAG or another memory system.

## Ranked follow-ups

Researchers can prioritize these proposals by expected value, fixture cost and failure risk.

1. Count repeated requests in the [strict context packer][pack]. Overlapping groups can
   retain the same IDs after trimming. A cheap local counter can check whether this spends
   a call twice. Preserve refusal behavior, exact template checks and hard call limits.
2. Test dated public releases against direct SQL. Y covers synthetic boundaries only.
   Labeling corrections costs more, and publication dates can differ from effective dates.
3. Defer retrieval changes. Q retained under half of each longer chain group and A2 lacked
   disjoint sources. Check licensing and overlap before paying to index a fresh corpus.

[prior]: https://github.com/lazarevtill/Morgan/blob/9e08b1c97558591e8ce5fab02e4492b60f6501a6/docs/measurements/2026-12-31-rationale-budget/wave.md
[bounds]: https://github.com/lazarevtill/Morgan/blob/a27b2113201a5e0b810d22d5d64a25393d84ceaa/docs/measurements/2026-12-31-recall-cost/boundaries.md
[jc]: https://github.com/lazarevtill/Morgan/blob/d5b7e2326dc0e2a8fb9c02fe165151d9292746f7/docs/measurements/2026-12-31-handbook-postings/j-held.json
[jd]: https://github.com/lazarevtill/Morgan/blob/d5b7e2326dc0e2a8fb9c02fe165151d9292746f7/docs/measurements/2026-12-31-handbook-postings/jd-dev.json
[qs]: https://github.com/lazarevtill/Morgan/blob/595656041d7ff10694a4894ade1e1531bfa0b507/docs/measurements/2026-12-31-title-links/q-screen.json
[xo]: https://github.com/lazarevtill/Morgan/blob/2ca8812d6a327eb1a44be082cdfbe6a2a9ecef69/docs/measurements/2026-12-31-evidence-display/candidate.json
[yr]: https://github.com/lazarevtill/Morgan/blob/3dd9c6bbe7bc188b811777362afffd1fc1f8dfad/docs/measurements/2026-12-31-facts-cutoff/results.json
[as]: https://github.com/lazarevtill/Morgan/blob/75af3667a96250454da9ed9df0e8df2dad0a16c1/docs/measurements/2026-12-31-qasc-pairs/a2-screen.json
[pack]: https://github.com/lazarevtill/Morgan/blob/cc91292269b1dabc168dab2a748d94d210746565/morgan_brain/app/strict_context.py#L414-L435
[j]: https://github.com/lazarevtill/Morgan/pull/186
[q]: https://github.com/lazarevtill/Morgan/pull/187
[x]: https://github.com/lazarevtill/Morgan/pull/188
[y]: https://github.com/lazarevtill/Morgan/pull/189
[a]: https://github.com/lazarevtill/Morgan/pull/190
