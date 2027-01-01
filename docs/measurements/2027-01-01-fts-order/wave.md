# Scoped keyword lookup decisions

This ledger helps storage maintainers decide which costs remain worth
investigating. All trials start from `d046439e`. [Reproduce the decisions](replay.md)
before changing how SQLite chooses the current evidence.

| Hypothesis | Owner | Baseline | Candidate | Dataset | Quality delta | Cost delta | Security | Independent reproduction | Decision | Evidence | Next step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Skipping the search saves 20% | Benchmark engineer | A | O, fixed replay | 2 × 2,304 gate calls | Identical payloads | 74.98–83.67% less on restricted mixes | Frozen snapshots only | CPU 9 qualified both mixes | ACCEPT as diagnostic | [Screen](protocol.md) | Measure an actual query |
| Requesting scores later saves 20% | Storage engineer | A | B at `e68bde98` | 2 × 4,608 gate calls | Identical ordered results | -7.60% to +2.13% savings on restricted mixes | Passed scoped controls | Same rejection on CPU 9, both clocks | REJECT | [Trial](README.md) | Keep current sort |
| Direct BM25 preserves rank | Benchmark engineer | A | C | Two mappings, 12 checks each | Scores changed in 12 weighted checks | Untimed | Scope unchanged | Same on CPU 9 | REJECT | [Plans](screen-9.json) | Preserve configured rank |
| Scope alone is sufficient | Correctness reviewer | A | S | Same plan screen | 82 excluded positions per mapping | Untimed | Violates eligibility | Same on CPU 9 | REJECT | [Plans](screen-4.json) | Retain complete predicate |
| Correlation preserves failure behavior | Benchmark engineer | A | K at `14ddd969` | 544 synthetic rows | False empty result on malformed history | Stopped before timing | Integrity veto | Identical first difference and direct check | REJECT | [Failure](correlation.json) | Keep uncorrelated lookup |

## Dependencies and boundaries

Reviewers can follow the arrows to see why no runtime change or confirmation
measurement follows. The [combined check](combined.md) concerns other pending PRs.

```mermaid
flowchart LR
    Gate[MemoryGate] --> Resolver[Revision eligibility]
    Resolver --> FTS[FTS5 owner and project filters]
    FTS --> A[Configured rank]
    A --> Replay[Frozen list replay]
    Replay --> B[Second sort key]
    B --> Stop[Performance veto]
    A --> K[Correlated membership]
    K --> Error[Integrity veto]
    A --> Keep[Current ranked evidence]
```

## Remaining questions in priority order

Research leads can use the following limits to choose the next dataset.
The [earlier cost study][previous] records other discarded approaches.

1. Compare dated paragraph retrieval with a simple literal year baseline
   on public, independently labelled examples. Low cost and no storage change.
   This would measure historical evidence selection, separate from revision validity.
2. If common terms dominate a representative workload, profile the existing
   eligibility and FTS work separately, retaining the nonmatching malformed
   row as a regression fixture. The present timings cannot attribute the cost.
3. Defer new indexes and cross-request caches. There is no measured benefit
   here to justify new invalidation, deletion, restart and migration obligations.

Personal and project visibility are covered only within the core fixtures.
Family and team grants, external authorization, portable exports, full restoration
and concurrent revocation were outside this read-only change. The experiments
do not assign sharing authority or alter the underlying snapshot lifecycle.

[previous]: ../2026-12-31-recall-cost/README.md
