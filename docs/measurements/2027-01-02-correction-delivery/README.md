# Older corrections behind 50 uncited sources

**Reject both automatic changes.** Maintainers deciding whether to prioritize
corrections should keep the two limits separate. Morgan captures up to 50 eligible
sources. Only then does it prioritize explicit revisions within 30 prompt slots.
A correction can be absent from every prompt even when no new fact is proposed.

## What the current implementation did

Reviewers can examine the [development receipt](dev-a.json) for 24 synthetic cases
on [main][base]. The fake client proposed no durable change. These are delivery
checks with no model inference or estimate of real traffic.

| Newer redundant sources | One older correction shown | Three older corrections shown |
| ---: | ---: | ---: |
| 49 | 1 of 1 | 1 of 3 |
| 50 | 0 of 1 | 0 of 3 |
| 51 | 0 of 1 | 0 of 3 |
| 96 | 0 of 1 | 0 of 3 |
| 192 | 0 of 1 | 0 of 3 |

The first invocations sent six requests totaling 19,845 serialized UTF-8 bytes.
Repeating each invocation reproduced the same selection and six calls. Separate
guard checks made 12 calls. They exercised exact fit, refusal one byte short and
a validation retry refused before a second dispatch. No consolidation changed
the database. With 31 recent revisions, only the newest 30 reached the prompt.

Unrelated users and projects, a fork, a future correction, a cited correction
and an inactive predecessor did not yield a prompt in these fixtures. The gate
also refused 51 source IDs and a fact inventory of 257.

## Why both alternatives stopped

Engineers can check the two offline ID lists against the [frozen protocol][rules].
These use the generator's known order. No candidate reader or live model ran.

- Reserving the final input slot would remove `do50` in the cutoff case, the only
  useful ordinary record. It would also remove `do30` from the full prompt and
  change the partial prompt. The full case demonstrates loss of a source ID.
  Its ordinary text repeats, so loss of distinct information is unproven there.
- Falling back only after an empty selection would need a 51st eligible source
  in ten cases. A second capture could stay within the [per-capture ceiling][adr]
  while exceeding the [per-run budget][limit]. The original dependencies would
  still matter when validating the result.

The simplest separate control assumes a caller already knows the correction ID
and explicitly selects that source for fresh preparation. This study does not
test that workflow. No new cursor, background action or additional model call
is enabled. Both alternatives stopped before implementation and confirmation.

## Reproduction

Independent engineers can use the [frozen driver][driver] from a clean checkout
of [main][base]. Use the [environment and command](protocol.md#replay) through
the first invocation with `panel=dev` and CPU 3 or 8. Skip the two-arm scorer
because no implementation entered testing. Compare the result with the retained
receipt. Each operator ran twice and produced this SHA-256.

```text
ebe27a62e72727b7d635d97d007ea885009792fcfcec87060dabd6918c73ade3
```

[base]: https://github.com/lazarevtill/Morgan/commit/d046439ec52519357627ae08ec51989b933b0056
[rules]: https://github.com/lazarevtill/Morgan/blob/9abdae55eaf01992102ac408c0f027f6b7f3553d/docs/measurements/2027-01-02-correction-delivery/protocol.md
[driver]: https://github.com/lazarevtill/Morgan/blob/b9d3bb4f260718cd78884834e84385c355a23e79/docs/measurements/2027-01-02-correction-delivery/bench.py.txt
[adr]: https://github.com/lazarevtill/Morgan/blob/d046439ec52519357627ae08ec51989b933b0056/docs/decisions/0012-consolidation-preparation-basis.md
[limit]: https://github.com/lazarevtill/Morgan/blob/d046439ec52519357627ae08ec51989b933b0056/docs/ROADMAP.md#L64
