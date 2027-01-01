# Chat during maintenance and the next retrieval sample

Use this log to decide whether to advance [#237][proposal] and which follow-ups still
need evidence. It closes the four questions from the [previous log][earlier]. All
comparisons use [main][main] as the baseline. **Accept** means the measured change
warrants review. No PR was merged in this evaluation.

## Decisions

Reviewers can follow the evidence links to the protocols, replay commands and counts.
The synthetic panels exercise related schedules. The 2Wiki count measures sample capacity.

| Hypothesis | Owner | Baseline | Candidate | Dataset | Quality delta | Cost delta | Security | Independent reproduction | Decision | Evidence | Next step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Skip generation when the turn cannot commit | Chat | Main | [99379cd8][guard] | 31 English and 31 Russian schedules | Same outcomes and 31 successful fresh calls per panel | 27 → 8 answer calls per panel, one extra read on stable answers | 72 extra controls passed, earlier counts may carry evidence | Two operators matched every functional receipt on one host | Accept | [Calls and timings](README.md) | Review [#237][proposal] |
| Cap direct recall retries without losing completions | Retrieval | Retry on changed generation | Modeled caps of 1, 2, 3 | 32 schedules per panel | 32 → 8, 16, 24 completions | 96 or 112 → 32, 56, 72 embeddings | Fresh results required retries | Main and chat proposal matched, caps derived from counts | Reject | [Reads](reads.md) | Retain finite interruption tests |
| Earlier effective times stabilize the revocation fixture | Team tests | Main | [a4458c6f][fixture] | Three schedules plus preview combination | Primary 1 → 3 complete, unexpected baseline stop on repeat | Same 22 evidence calls per complete uncombined run | Five denials on complete schedules | Fixture matched, independent baseline failed before a receipt | Reject | [Incident](../2027-01-01-revocation-time/README.md) | Capture the exact failed comparison |
| A new sample supports a second keyword lookup | Evaluation | 96 disjoint projects × 16 questions | Fixed 2Wiki allocation | 12,576 development questions | 1,492 of 1,536 slots, no ranking | 12.47 s observed by operator, zero inference | Public inputs, no passages published | Separate implementation matched both ordered selections | Defer | [Screen](../2027-01-01-pooled-questions/README.md) | Seek official document splits |
| Proposed changes work together | Integration | 47 pinned heads | Both merge orders | Ubuntu suite and local controls | 3,210 passed, 7 skipped, 10 subtests passed | 687.30 s hosted test time | Local lifecycle and strict receipts matched | Rebuilt both orders locally, one hosted suite | Accept snapshot only | [Manifest](combined.md) | Recheck changed revisions |

## Where the guard applies

For reviewers of the chat boundary, this graph shows the proposed extra check and
its dependencies. A later maintenance operation can still race with generation.

```mermaid
flowchart LR
    R[Scoped recall] --> P[Prepare the answer request]
    P --> C{Generation still current?}
    C -->|No| X[Require explicit retry]
    C -->|Yes| G[Request answer]
    G --> W{Locked checks still pass?}
    W -->|Yes| T[Save both events and history]
    W -->|No| X
    F[Committed forget or reembed] --> C
    F --> W
```

| Capability | Status in the evaluated revision | Evidence and limits |
| --- | --- | --- |
| Owner and project scope, atomic turns, restart | Implemented and verified on controls | [Lifecycle](lifecycle.md) checks two owners and separate projects. The locked write still decides. |
| Generation check before dispatch | Verified on [#237][proposal], proposed for main | Four avoided calls per panel followed removal from the selected project. Fifteen followed other erasures. |
| Strict packing and earlier token counts | Implemented, limited guarantee | One forced trim sent another count carrying a marker from prior context. The guard applies only at answer dispatch. |
| Direct read recovery | Implemented and verified for finite schedules | Continuous maintenance has no completion or cost guarantee. |
| Team grants after restart | Implemented, incompletely verified here | An independent fixture replay stopped. That run cannot confirm every assertion. |
| Second keyword lookup | Experimental design | Allocation stopped before search. No evidence for a change in recall or answer quality. |
| Private disclosure decisions, deployment and orchestration | Out of scope | No consent, sharing, identity or service changes. |

The [existing acceptance matrix][scope] covers other surfaces. The personal tests do
not establish family sharing, per-source access policy, graph isolation, export revocation
or removal of text already delivered to a recipient. No private archive, live inference,
external memory system or GPU was used. The [comparison references][refs] distinguish
published system descriptions from measured results. Model prices and field frequency
remain unknown.

## Priorities after this wave

For research leads, these proposed experiments are in descending order of value given
the current cost and compatibility risks.

1. **Measure duplicate text in the vector index.** [Writes][write] copy the content to
   vector metadata. Compare complete database and snapshot sizes with compact UTF-8
   JSON and an empty default payload. Check explicit payloads, mixed databases and
   backfill before proposing a storage change.
2. **Use document splits for evidence selection.** [QASPER][qasper] has questions
   written from the title and abstract. Compare the effect of terms absent from that
   context against simple keyword search within the same paper. Keep references intact.
3. **Measure repeated work during reembedding.** [Staging][stage] searches for the
   next missing rows in batches. Require safe recovery under concurrent erasure,
   insertion and failure before replacing the existing selection.

[proposal]: https://github.com/lazarevtill/Morgan/pull/237
[guard]: https://github.com/lazarevtill/Morgan/commit/99379cd888eda75444fed9f87db521afe7dd44bd
[fixture]: https://github.com/lazarevtill/Morgan/commit/a4458c6fe735823587729e94550f3174822932cf
[earlier]: https://github.com/lazarevtill/Morgan/blob/1f7096fe31ce109fbf888d64bdfeb8d78021e0be/docs/measurements/2027-01-01-structured-records/wave.md
[main]: https://github.com/lazarevtill/Morgan/tree/d046439ec52519357627ae08ec51989b933b0056
[scope]: ../2026-12-31-recall-cost/boundaries.md#security-and-integrity-gates
[refs]: ../2026-12-31-recall-cost/boundaries.md#comparison-controls
[write]: ../../../morgan_brain/memory/module.py
[stage]: ../../../morgan_brain/memory/reembed.py
[qasper]: https://aclanthology.org/2021.naacl-main.365.pdf
