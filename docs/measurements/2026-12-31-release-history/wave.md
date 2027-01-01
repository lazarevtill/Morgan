# Strict context, recording order and dated lookups

Maintainers can review two fixes and choose a store for dated lookups.
The [prior wave][prior] covers the historical listing and evidence display.
The [capability matrix](../2026-12-31-recall-cost/boundaries.md) defines the service boundaries.

## Decisions

Reviewers can compare each workload against its simplest control. Acceptance allows review.
CPU 9 repeated the same inputs on the same host.

| Hypothesis | Owner | Baseline | Candidate | Dataset | Quality delta | Cost delta | Security | Independent reproduction | Decision | Evidence | Next step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B2, skip repeated oversized requests | Strict chat | cc91292 | 3cac60b | 960 synthetic confirmation cases | 432 → 574 exact reference requests | 3,419 → 3,347 count calls | All 196 infeasible requests refused | CPU 9 matched traces | Accept | [#192](https://github.com/lazarevtill/Morgan/pull/192) [score][b] | Measure overlap |
| E2, sort by instant | MCP | String sort cc91292 | 5e19cde | 50 synthetic confirmation pages | 30 → 50 exact, 12 membership and eight order errors fixed | One parse per timestamp | Scope and provenance matched | Both splits matched | Accept | [#193](https://github.com/lazarevtill/Morgan/pull/193) [before][e] [after][f] | Review fractional offset parsing |
| V, match dated SQL | Gate | Indexed SQL | 98c4939 | 45 Go release questions | Both 45/45 | Confirmation p50 5.21 → 526.74 µs | Separate withdrawal control passed | CPU 9 matched sources and intervals | Accept parity only | [Run](v-holdout4.json) [repeat](v-holdout9.json) | Prefer SQL here |

B2's first-group fallback shortened 192 earlier successes. E2's string sort lost newer facts
across offsets. In [V](README.md), date-ordered keyword lookup also scored 45/45. Supplying
the branch and date limits the comparison. No provider or answer quality advantage follows.

## Dependencies

Engineers can separate the scored revisions from the supplemental local check below.
[#189](https://github.com/lazarevtill/Morgan/pull/189) selects by effective time.
E2 sorts by recording time.
The combined tree `c6b5ed150cfbadbca82a54f1e1bbc82590e6a3fd` passed 111 tests and matched
both ordering splits and the cutoff replay hash. PR CI remains separate.

```mermaid
flowchart LR
    A[cc91292] --> B[B2]
    A --> M[98c4939] --> V[V direct gate]
    M --> T[Combined check]
    A --> X[X display 2ca8812] --> T
    A --> Y[Y cutoff 3dd9c6b] --> T
    A --> E[E2 order 6a8cc8d] --> T
```

## Ranked follow-ups

Researchers can reduce uncertainty cheaply before expanding the workload.

1. Test decomposed accents under the [CLDR protocol][a]. Guard existing hits and scope.
2. Attribute V's overhead before optimizing. SQL reads a joined row. Morgan checks support.
3. Defer broader packing claims until repeat frequency is known. The synthetic counter
   still refused 190 feasible confirmation cases.

[prior]: https://github.com/lazarevtill/Morgan/blob/e8fdc6f1acbb15900c124ee44a5297dbbd7344ef/docs/measurements/2026-12-31-source-selection/wave.md
[b]: https://github.com/lazarevtill/Morgan/blob/75c19575ef756b612d548264e1c7e30adeabc7b5/docs/measurements/2026-12-31-strict-counts/b2-held4-score.json
[e]: https://github.com/lazarevtill/Morgan/blob/7247e40f41ec9beb3d19986e426deef99b7e3508/docs/measurements/2026-12-31-facts-order/e2-holdout4-main.json
[f]: https://github.com/lazarevtill/Morgan/blob/7247e40f41ec9beb3d19986e426deef99b7e3508/docs/measurements/2026-12-31-facts-order/e2-holdout4-candidate.json
[a]: https://github.com/lazarevtill/Morgan/blob/6f1a9dd53ac53ac38b0bad6d6c6e1cff2b829565/docs/measurements/2026-12-31-accented-queries/protocol.md
