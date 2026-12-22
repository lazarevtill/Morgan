# Recency preference in recall: measured, not adopted

Question: does a bounded preference for the newer of similarly ranked memories return the current
statement before the stale one, without harming other recall?

## Setup

- Code: `e3ea8d9`, `top_k` 8, relevance floor off. Reordering applies to the returned memories
  only, so recall@8 cannot change and no source is dropped.
- Probes: the 60 frozen probes in `tests/memory_quality/probes.json`. All ten knowledge-update
  probes want the memory stored later; the temporal probes want the one stored earlier.
- Conversations: 72 LongMemEval-S questions, 12 per type, one database per question with the
  session dates as event times. Twelve are knowledge-update questions.
- Models: `bekko-a8m` for both sets; `me5-small-fp32` without input prefixes for the probes only.
- Weights were examined on the probe fit half and every second LongMemEval question. The rule was
  fixed first: fewer stale-first answers by at least two of ten, MRR lower by at most 0.01, temporal
  MRR lower by at most 0.05, on both models.

Rank bonus: the newest returned memory gains `w` positions' worth of fusion score, the oldest none.
Near-duplicate rule: a newer memory moves ahead of an older one at cosine similarity 0.9 or more,
within four positions' worth of score.

## Results on every question

| Variant | Model | Probe stale-first | Probe MRR | Temporal MRR | Single-hop MRR |
| --- | --- | ---: | ---: | ---: | ---: |
| None | bekko | 5/10 | 0.460 | 0.637 | 0.483 |
| Bonus, w=1 | bekko | 5/10 | 0.427 | 0.574 | 0.439 |
| Bonus, w=4 | bekko | 4/10 | 0.385 | 0.572 | 0.341 |
| Bonus, w=8 | bekko | 2/10 | 0.358 | 0.447 | 0.296 |
| Near-duplicate | bekko | 5/10 | 0.460 | 0.637 | 0.483 |
| None | me5-small | 5/10 | 0.473 | 0.556 | 0.503 |
| Bonus, w=1 | me5-small | 5/10 | 0.450 | 0.615 | 0.435 |
| Bonus, w=4 | me5-small | 4/10 | 0.388 | 0.612 | 0.325 |
| Bonus, w=8 | me5-small | 3/10 | 0.344 | 0.507 | 0.264 |
| Near-duplicate | me5-small | 1/10 | 0.504 | 0.535 | 0.478 |

Probe recall@8 is 0.761 for bekko and 0.783 for me5-small in every row.

| LongMemEval, bekko | Stale session first | Session MRR | Turn MRR |
| --- | ---: | ---: | ---: |
| None | 7/12 | 0.915 | 0.712 |
| Bonus, w=1 | 6/12 | 0.915 | 0.709 |
| Bonus, w=4 | 2/12 | 0.892 | 0.625 |
| Bonus, w=8 | 0/12 | 0.840 | 0.574 |
| Near-duplicate | 7/12 | 0.915 | 0.703 |

## Decision

No variant passes, so recall has no recency term. A bonus large enough to change stale answers
costs more ranking quality than it recovers. The near-duplicate rule helps one model and does
nothing for the other, because its similarity threshold belongs to the embedding model.
An explicit correction (`revises_event_ids`) removes the stale statement before ranking and is the
supported way to replace one.

Not measured: `qwen3-embedding:8b`, a near-duplicate threshold calibrated per model, and the
me5-small model on LongMemEval.
