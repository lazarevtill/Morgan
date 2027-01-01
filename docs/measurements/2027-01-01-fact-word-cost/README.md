# Fact ranking and the cost of matching words

Maintainers can review one speed improvement in [#204][runtime] and two rejected ranking
changes in [#203][quality]. **Keep the ranking rule.** Grouping a query's terms once
and stopping after all have matched saved about half the time for keyword-only top-eight
recall over 944 to 1,024 facts. It did nothing to close the relevance gap with SQLite
on the public development set.

## Decisions

Reviewers can follow this continuation of the [previous ledger][prior] from hypotheses
to raw measurements. The stronger field-aware comparison and the collision veto were
separate follow-ups. Both could overturn a favorable interpretation of earlier results.

| Hypothesis | Owner | Baseline | Candidate | Dataset | Quality delta | Cost delta | Security | Independent reproduction | Decision | Evidence | Next step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Rank exact word matches first within ties | Retrieval | SQLite BM25 | Stable optimistic bound | 965 FreebaseQA dev questions | At most −0.01426 nDCG@8 | Eight slots | Public data only | Same scores and orders | Reject | [Flat comparison][flat] | Check field-aware controls |
| Prefer exact subject terms within ties | Retrieval | Complete subject then BM25 | Stable optimistic bound | Same 965 | At most −0.05370 nDCG@8 | Eight slots | Public data only | Same scores on CPU 9 | Reject | [Stronger control][fields] | Leave evaluation unscored |
| Remove per-pair sorting | Memory | A, sorted pairs | B, direct checks | 1,024 synthetic facts, seed 10957 | Identical ordered results | 41.36% saved | Scoped lifecycle matched | 42.48% saved | Defer | [Original comparison](results.md) | Keep as simpler control |
| Group terms by prefix | Memory | A and B | C, grouped comparisons | Same facts plus dense identifiers | Identical ordered results | 54.44% saved vs A, dense stem 30.80% slower | No mismatch | 53.27% saved, stem 30.70% slower | Reject | [Veto](collisions.md) | Test one early exit |
| Stop after all terms match | Memory | A and B | D, grouped with early exit | 48 new synthetic queries | Identical ordered results | 51.03% saved vs A, 17.42% vs B | All 16 veto cells clear | 53.67% and 20.38% saved | Accept for review | [Confirmation](confirmation.md) | Check disjoint timing groups |
| Confirm D on public questions | Memory | A and B | Same D | 48 other groups, 944 facts | Identical ordered results | 49.80% saved vs A, 19.92% vs B | Gate checks matched | 50.20% and 19.52% saved | Accept for review | [Confirmation](confirmation.md) | Review [runtime change][runtime] |

## What changed in recall

Core developers can trace the boundary of the proposed change. Scores still count each
distinct query term once. Terms shorter than four code points match only by equality.
Longer terms can match a word when either is a prefix of the other. All matching pairs
must therefore have the same first four code points, or be the same short word.
Groups prune comparisons within a fact. They never remove a fact from the scope.

```mermaid
flowchart TD
    Q[FreebaseQA ranking screen] --> R[Reject two tie breaks]
    Q --> T[Freeze 944 facts and initial 48 timed questions]
    T --> C[Compare sorted, direct and grouped checks]
    C --> V[Reject grouping alone on dense identifiers]
    V --> D[Check early exit and partial matches]
    D --> S[Repeat development and freeze D]
    S --> H[Synthetic confirmation]
    S --> F[Disjoint question groups]
    H --> P[Review scorer only]
    F --> P
```

The [original protocol](protocol.md), [additional veto](collision-protocol.md) and
[revision protocol](early-stop-protocol.md) preserve the timing decisions in order.
The [replay](replay.md) includes the full history and a direct route to D.
The [selection commit][choice] precedes both new confirmations.

## Compatibility and scope

Engineers can verify the archive against the runtime submission. The measured revision
`6ed58628df38266c8f2ffb025b3a95746f2cedca` and submitted
`c5cdd3850df3f4162fde5ee8e72e8f918b9aaed5` share both Git trees.

| Tree | Git object |
| --- | --- |
| `morgan_brain` | `defb78e10f4133ec0f134f17503ac06487197527` |
| `tests` | `8eaaebcd8295938ac3135fa15f6fe322116ea947` |

The [lifecycle fixture](guard.py.txt) exercises 576 gate requests per arm, including
three owner/project pairs, historic visibility at a fork, abstention, scoped erasure and
reopen before and after erasure. It takes a safety snapshot. It does not restore it.
The [word oracle](unicode.py.txt) checks 4,784 cases including short terms, mixed
scripts, repeated prefixes and reuse. All four reconstructions agreed on both lifecycle
digests and on every score. The release checkout passed 255 focused tests on Linux and
197 on Windows. No storage, disclosure, access control or inference setting changes.

The [capability and isolation matrix][scope] applies. This study measures one host,
one keyword path and a small number of fixed questions. CPU 9 is an independent execution
of the same workloads. Both CPUs use the same hardware and software. Some small-scope
p99s rose, most on development CPU 9 from 4.89 to 5.84 ms. No claims follow about answer
quality, inference, dense retrieval, production latency or private histories.

## Next questions

Research owners can prioritize cheap checks that could rule out more complexity.
The budget allows three workers alongside the coordinator, one timing process at a time,
2 GiB working memory and 1.2 GiB scratch. No model downloads, GPU or paid inference.

1. Measure the share of a complete fresh team preview spent on its second verification.
   Retain independent verification of every externally supplied observation. Stop if there
   is little time to save.
2. Check whether public revision histories add overlapping facts or changed membership
   boundaries beyond the [existing dated comparison][dated]. Require exact support and
   scope agreement with a structured lookup.
3. Defer further ranking work until a separate, licensed task can test the stronger
   phrase control. Tuning against these questions would reuse the development panel.

[runtime]: https://github.com/lazarevtill/Morgan/pull/204
[quality]: https://github.com/lazarevtill/Morgan/pull/203
[flat]: https://github.com/lazarevtill/Morgan/blob/742eedb2b13a5c6316038af71a78d87a8b8169f0/docs/measurements/2027-01-01-fact-ranking/README.md
[fields]: https://github.com/lazarevtill/Morgan/blob/742eedb2b13a5c6316038af71a78d87a8b8169f0/docs/measurements/2027-01-01-fact-ranking/subject.md
[choice]: https://github.com/lazarevtill/Morgan/commit/63ca3663e2b053c9b2a965e1617ea54f8091b2bf
[prior]: https://github.com/lazarevtill/Morgan/blob/8b867cdcc733e386f52f1ce27e914e1a5bf7dfc6/docs/measurements/2027-01-01-recall-attribution/wave.md
[scope]: ../2026-12-31-recall-cost/boundaries.md
[dated]: https://github.com/lazarevtill/Morgan/pull/194
