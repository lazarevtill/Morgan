# Accent handling and the cost of looking up a subject

Maintainers can use this extension of the [previous wave][prior] to choose a keyword compiler
and decide whether to add a subject index. The [capability matrix][scope] separates retrieval
from generation and external services.

## Decisions

Reviewers can check the exact workloads and revisions below. The repeats used a different
CPU on the same host. They add no new names or histories.

| Hypothesis | Owner | Baseline | Candidate | Dataset | Quality delta | Cost delta | Security | Independent reproduction | Decision | Evidence | Next step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| U2/U3, preserve accents inside words | Retrieval | `98c4939` | `27299ab` then `88362d6` | CLDR 47, six locales | Fresh Hit@1 452/534 → 534/534 | No rebuild, latency unmeasured | Scope, revision and restart checks passed | CPU 9 matched all three panels | REJECT U2, ACCEPT U3 | [#195][pr] [report][u] [fresh scores][fresh] | Test relevance separately |
| V2, index subject histories | Storage | `98c4939` | SQLite index on `facts(subject)` | 4,096 synthetic facts, 40 queries | Identical records and evidence | CPU 4 saved 24.53% on full reads, added 104 KiB before writes | Scope and restart matched, two capacity failures | CPU 9 saved 19.56% against a 20% minimum | REJECT automatic installation | [Report](README.md) [run](v2-dev4.json) [repeat](v2-dev9.json) [capacity](v2-safe4.json) | Keep existing schema |

U2 improved name lookup but failed 326 of 539 result checks. Joining across underscores
turned alternatives into phrases. U3 preserved identifier boundaries and passed all 539.
Global NFC normalization tied on the fresh panel but failed six of 24 separate controls.
The fresh panel covered 267 Spanish and Turkish names in two storage forms. All 183
territory codes recurred. The gain was 15.36 points with a paired 95% interval of
10.99 to 19.85 points, resampling whole codes.

V2 saved 39.99% and 34.32% on selection alone. Adding evidence lookup reduced those
savings. Both runs won eight of eight full-read pairs, but only one cleared the
[required minimum](protocol.md). Confirmation stayed closed. At a 2,048-page limit
both original databases accepted a write while both index builds returned `SQLITE_FULL`.

## What changed in public questions

Retrieval engineers can use the [MIRACL spelling census][pr] to locate affected requests.
SQLite token grouping changed for 280 of 13,495 development questions across 18 languages.
All 280 were Russian, already in NFC, with an acute accent inside a word. Another eight
expressions changed only in spelling. This census used no relevance judgments.

The [Russian relevance protocol][ru] required a positive judgment in every candidate
pool. Of 1,247 pools, 250 had none. The check stopped before ranking. Passage relevance,
answer quality and comparative performance against other providers remain unknown.

## Dependencies and next priorities

Researchers can use these dependencies to keep the independent storage test separate
from the proposed follow-up on judged passages.

```mermaid
flowchart LR
    A[98c4939] --> U[U2 name replay] --> B[Underscore failure]
    B --> C[U3 fresh names] --> M[MIRACL spelling census]
    M --> P[Russian pool check] --> D[Defer ranking]
    A --> V[V dated lookup] --> I[V2 subject index]
    I --> R[Retain schema]
```

1. Consider a separate judged-pool study. Freeze query assignments and treatment of pools
   without positives before scoring. Retain the failed coverage check above.
2. Measure how much time support and evidence reads take at different subject frequencies.
   Keep team storage limits in every comparison before revisiting an index.

[prior]: https://github.com/lazarevtill/Morgan/blob/31cb249907024814818a23f56186993ece357ed2/docs/measurements/2026-12-31-release-history/wave.md
[scope]: ../2026-12-31-recall-cost/boundaries.md
[pr]: https://github.com/lazarevtill/Morgan/pull/195
[u]: https://github.com/lazarevtill/Morgan/blob/66de321c323dd30af51729913d34ce789207af34/docs/measurements/2026-12-31-accented-queries/README.md
[fresh]: https://github.com/lazarevtill/Morgan/blob/66de321c323dd30af51729913d34ce789207af34/docs/measurements/2026-12-31-accented-queries/u3b-holdout-score4.json
[ru]: https://github.com/lazarevtill/Morgan/blob/e01c92bcace94d82240504ae9710f22a5a646107/docs/measurements/2026-12-31-russian-queries/protocol.md
