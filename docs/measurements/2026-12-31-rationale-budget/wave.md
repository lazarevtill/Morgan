# Evidence retrieval and context assembly

Maintainers can use this ledger to decide which changes merit review. All five comparisons
start from `f2d8857d41928d60f456461b61afdf7f076c91cc`. The
[capability matrix](../2026-12-31-recall-cost/boundaries.md) gives the interface boundaries,
authorization checks and versioned comparisons to external systems. Acceptance here means
eligible for review. Check each linked pull request for the current integration state.

## Decision log

Reviewers can follow the evidence links for raw observations, settings and exact revisions.
Reruns on another CPU on the same machine verify computation. They do not add unseen queries
or independently sampled deployments.

| Hypothesis | Owner | Baseline | Candidate | Dataset | Quality delta | Cost delta | Security | Independent reproduction | Decision | Evidence | Next step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| W, defer platform-specific RSS import | Examples | Import fails on Windows | `0a7e150` | Offline examples | Five failures and one collection error resolved | Unavailable RSS stays null | No storage or model change | Native Windows and simulated platform checks | Accept | [#182][w] | Check on native macOS |
| K, share source-list checks | Storage | Per-fact reads | `457b44a` | Clustered synthetic facts | Same evidence | 33.63% saved on development, 3.54% slower on confirmation | Scope and lineage matched | Mixed reads 14.13% slower on development | Reject | [#183][k] | Keep per-fact reads |
| S, verify and read the same snapshot | Team evidence | Three opens | `620fc53` | Authenticated synthetic ASGI | Same 17 fixed responses, later commits first visible next request | 31.47% saved on confirmation, one or four IDs | Denials before open, identity and schema checked | 31.94% saved, 8/8 pairs | Accept | [#184][s] | Review concurrent visibility |
| M, combine sentence and document ranks | Retrieval | 11 nonfusion rivals | `622dd81` | 158 annotated SciFact dev claims | +1.90 points complete, tied standalone fusion | 2,048 bytes, no inference | Project and citation checks | 3,738 outcomes matched | Reject | [Report](README.md) | Diagnose missing evidence |
| P, prioritize the parent document | Retrieval | 14 prior methods | `01386b5` | Same development claims | +7.59 points complete, −3.99 points source recall | Same cap and calls | Same checks | 4,539 outcomes matched | Reject | [Report](parent.md) | Leave confirmation unused |

[w]: https://github.com/lazarevtill/Morgan/pull/182
[k]: https://github.com/lazarevtill/Morgan/pull/183
[s]: https://github.com/lazarevtill/Morgan/pull/184

## Dependencies and scope

Engineers repeating the wave should keep the timing jobs serial. W removes a Windows
import obstacle. The Linux runs were independent of that change. P was proposed after
inspecting M's development errors and used the same labels. It is exploratory.

```mermaid
flowchart LR
    A[Main and capability audit] --> W[W Windows imports]
    A --> K[K Repeated support lists]
    A --> S[S Single snapshot]
    A --> M[M Sentence fusion]
    M --> D[Feasibility diagnosis]
    D --> P[P Parent priority]
    K --> B[Keep existing reader]
    S --> R[Integration and review]
    W --> R
    P --> H[Leave confirmation unused]
```

The local budget allowed three workers alongside the coordinator, one pinned timing CPU at
a time, 2 GiB of working memory and 1.2 GiB of scratch space. No GPU, model download,
paid inference or private records were required. The offline context budget is serialized
UTF-8 bytes. A tokenizer, answer generation, dense retrieval and competing hosted services
were outside this comparison. There is no evidence here for better answers or abstention.

## Ranked follow-ups

Use these priorities to choose the next independent test. They weigh probable impact
against cost, prior failures and lifecycle risk.

1. Check authenticated handbook latency at multiple index sizes. The
   [earlier service study](../2026-12-31-handbook-requests/README.md) missed the timing
   gate. Keep cold construction and memory as guards before accepting an index change.
2. Measure revision behavior under controlled clock changes on clean synthetic histories.
   Preserve the refusal to apply a revision before its basis becomes effective.
3. Seek a fresh, licensed multi-source benchmark before revisiting context assembly.
   Ten multi-document claims here are insufficient to validate a new general policy.
4. Defer model-dependent comparisons until equivalent local weights and cost accounting
   are available. Keep identity administration, orchestration and disclosure outside Morgan.
