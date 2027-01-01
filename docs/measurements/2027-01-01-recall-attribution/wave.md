# Retrieval, recall cost and client fidelity

Maintainers can use this continuation of the [previous ledger][prior] to decide which
changes earned review and which experiments stopped. The [capability matrix][scope]
sets the product boundaries. Acceptance applies only to the workload named in each row.

## Decisions

Reviewers can follow each PR or local report for its protocol, input hashes, timing blocks
and replay instructions. Reproduction on a second CPU used the same host. It checks
repeatability without adding languages, histories or deployments. The local budget allowed up
to three workers alongside the coordinator, one timed job at a time, 2 GiB of working memory
and 1.2 GiB of scratch. No private data, GPU, model downloads or paid inference were used.

| Hypothesis | Owner | Baseline | Candidate | Dataset | Quality delta | Cost delta | Security | Independent reproduction | Decision | Evidence | Next step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Skip repeated oversized requests | Strict chat | `cc91292` | `3cac60b` | 960 synthetic confirmation cases | 432 → 574 exact reference requests | 3,419 → 3,347 count calls | All infeasible cases refused | All traces matched | Accept | [#192][192] | Estimate repeat frequency |
| Sort bounded facts by recording instant | MCP | String sort | `5e19cde` | Two synthetic panels | 30 → 50 exact pages per 50 | One parse per timestamp | Scope and provenance matched | Both panels matched | Accept | [#193][193] | Check fractional offset parsing |
| Match dated SQL results | Gate | Indexed SQL | `98c4939` | 45 Go release questions | Both 45/45 | Confirmation p50 5.21 → 526.74 µs | Reopen and withdrawal checks passed | Sources and intervals matched | Accept parity only | [#194][194] | Prefer SQL for this lookup |
| Preserve combining accents | Search | `98c4939` | `27299ab` then `88362d6` | CLDR, 267 fresh names | Hit@1 +15.36 points after fixing underscore regressions | No index rebuild | Scope, revisions and restart matched | All panels matched | Reject first patch, accept revision | [#195][195] | Test natural queries |
| Index subject histories | Storage | Existing indexes | Add `facts(subject)` | 4,096 synthetic versions | Same evidence | 24.53% saved on full reads | Both near-full databases exceeded capacity | 19.56% saved, below 20% | Reject automatic installation | [#196][196] | Retain schema |
| Require a positive in every pool | Search | 1,247 required | 997 available | Russian MTEB | Unranked | 124,700 labels checked | Input screen only | Grouping matched | Defer | [#197][197] | Preserve missing-positive counts |
| Rank Russian passages with revised accents | Search | `98c4939` | `66de321` | 741 confirmation pools | Conditional nDCG@8 +6.10 points on 579 pools, utility +4.76 across all | 100 passages, eight slots | Scope and source checks passed | Rankings and scores matched | Accept for these pools | [#197][197] | Check coverage upstream |
| Compact text after SDK rendering | MCP | `ec464fea` | `53eda284` | 128 synthetic reads | Same payloads | 12.03% fewer result bytes, 13.02% extra conversion time | Scope and refusals matched | 13.19% extra time | Reject | [#199][199] | Avoid rendering twice |
| Render read text once | MCP | `9226100f` | `b5709419` | 128 confirmation reads | Same values and errors | 22.69% fewer cl100k text tokens, 12.03% fewer result bytes, 10.66% less conversion time | Both output checks retained | Sizes matched, 11.31% less time | Accept | [#198][198] [#199][199] | Recheck SDK upgrades |
| Reduce RRF constant | Retrieval | 60 | 10 | 1,252 Russian topics | nDCG@8 +0.00064 | Same depth | Public lists only | Byte-identical receipt | Reject | [#200][200] | Keep 60 |
| Fuse deeper lists | Retrieval | RRF 16 and score sum | RRF 64 | 960 Indonesian topics | nDCG@8 +0.01967 over RRF 16, −0.00130 against score sum 64 | Four times the position budget | Public lists only | All 16 ranking hashes matched | Reject | [#200][200] | Keep depth 16 |
| Preserve zero confidence | MCP | `9226100f` | `441e2565` | 42 synthetic results | 0/9 → 9/9 zeros preserved | 45 extra SDK bytes per zero | Scope and support matched | Both panels matched | Accept | [#201][201] | Keep unset controls |
| Isolated roots consume 30% of recall time | Memory | `9226100f` | Instrumented resolver | Synthetic, seed 4199 | Same ordered outputs | 20.63% share | Lineage checked | 20.70% share | Reject shortcut | [Attribution](README.md) | Retain resolver |
| Reuse bounded rowids | Storage | `9226100f` | R | Synthetic, seed 4199 | Same ordering and abstentions | 18.72% saved, below 20% | Eligibility and floor matched | 21.21% saved | Reject | [Rowids](reuse.md) | Retain baseline |
| Reuse bounded text IDs | Storage | `9226100f` | B | Synthetic, seed 7319 | Same ordered outputs | 21.16% saved, large lexical misses 11.52% slower | Scope and lineage matched | 20.36% saved, misses 11.15% slower | Reject | [Text IDs](bounded.md) | Keep current eligibility query |

## Dependencies and limits

Engineers can separate follow-up hypotheses from replication using this graph.
Russian rankings informed the depth question. Only Indonesian topics scored that test.
The first Russian pool screen stopped before ranking. A separate protocol assigned zero
utility to every pool without a local positive and retained it in the denominator.

```mermaid
flowchart LR
    A[Accent correction] --> P[Russian pool screen] --> R[Conditional ranking]
    R --> C[Published list coverage] --> K[RRF constant] --> D[Indonesian depth]
    V[Dated SQL comparison] --> I[Subject index]
    T[Two renderings] --> O[One rendering] --> F[Compact confidence check]
    E[Fact ordering] --> F
    H[Family attribution] --> J[Rowid reuse] --> B[Bounded text reuse]
```

A [temporary Ubuntu tree][tree] combined 12 pinned PR revisions on `9226100f`.
The [preflight][run] passed 3,024 tests and skipped seven. It included #201 at
`0c0d3f8c`, before the checker changes recorded at `80b09773`. The result covers that
tree only. It establishes neither adoption nor readiness of later heads.

Synthetic recall used deterministic vectors. Archived rankings leave many passages
unjudged. Clients reserializing structured results already had compact JSON.
These results cannot establish better generated answers, deployment costs or superiority
over another provider.

## Ranked follow-ups

Researchers should test the opportunity for a gain before investing in another implementation.

1. Measure how much a perfect ordering could improve fact recall on fresh labels.
   Separate missing candidates from ranking errors and preserve effective-time eligibility.
2. Measure paired full-recall time with cheaper but equivalent word-prefix comparisons.
   Require identical tie order, scope and support. Keep empty and sparse requests as guards.
3. Defer external comparisons until the same licensed corpus, evidence budget and local
   model costs can be reproduced. Track ingestion and lifecycle differences separately.

[prior]: https://github.com/lazarevtill/Morgan/blob/e8fdc6f1acbb15900c124ee44a5297dbbd7344ef/docs/measurements/2026-12-31-source-selection/wave.md
[scope]: https://github.com/lazarevtill/Morgan/blob/a27b2113201a5e0b810d22d5d64a25393d84ceaa/docs/measurements/2026-12-31-recall-cost/boundaries.md
[tree]: https://github.com/lazarevtill/Morgan/commit/de7b78a016390b35fe93c672b346e065e57743cc
[run]: https://github.com/lazarevtill/Morgan/actions/runs/53076106745
[192]: https://github.com/lazarevtill/Morgan/pull/192
[193]: https://github.com/lazarevtill/Morgan/pull/193
[194]: https://github.com/lazarevtill/Morgan/pull/194
[195]: https://github.com/lazarevtill/Morgan/pull/195
[196]: https://github.com/lazarevtill/Morgan/pull/196
[197]: https://github.com/lazarevtill/Morgan/pull/197
[198]: https://github.com/lazarevtill/Morgan/pull/198
[199]: https://github.com/lazarevtill/Morgan/pull/199
[200]: https://github.com/lazarevtill/Morgan/pull/200
[201]: https://github.com/lazarevtill/Morgan/pull/201
