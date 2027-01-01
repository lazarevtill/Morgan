# Can fewer revision annotations cut recall time?

Memory maintainers can use this attribution screen to decide whether to
implement an optimization. Reuse [the family study][study] at
`8b867cdcc733e386f52f1ce27e914e1a5bf7dfc6` with the same Morgan package
as main `9226100f5596468749b3f58f12690eca59c704ae`. This experiment measures the
later [annotation step][call], including repeat checks and copying the result.
Do not change the ranking, store, gate or any returned record.

## Bound the opportunity

Reviewers should reject a shortcut that stops reading or checking rows when
eight eligible events have been found. It can hide a failure decoding or
validating a later row, which changes an observable outcome. Keep the original
full fused ranking, eager record validation, project filtering, complete family
lookup and leaf checks. Consider only skipping the final annotations after
eight eligible hits. The fact reservation never needs more than eight at a
limit of eight. Count all annotations as a generous estimate of how much
time a change could save. The subset beyond eight is smaller.

## Attribution and stopping rule

Benchmark engineers should use [the original fixtures][fixture] unchanged.
Use seed 4199, keyword and deterministic hybrid, 64 and 512 scoped events
as equally weighted primary cells, 4,096 as scale controls. Keep both groups
of 32 distractors. Reuse all sixteen requests per cell, the first eight
warmups and three measured passes per block. Use eight alternating pairs of
plain and instrumented workers on each of logical CPUs 4 and 9 separately.
Use the original answer and eligibility checks. Reject changed hashes, ID
order, metadata, exception behavior or coverage. Never skip work for timing.

Instrument only `RevisionResolver.annotate`. Use one counter per resolver
and time the original method with a monotonic clock. Subtract the median
cost of 10,001 adjacent clock samples per invocation, flooring at zero.
For each block divide corrected annotation time by complete call time.
Report median shares, counts, medians and p95 and p99 latencies. Bootstrap
10,000 paired block indices with replacement using seed 301. For each draw
average the four primary medians, giving each cell equal weight.

Stop if the instrumented-to-plain ratio of median totals or median p95
exceeds 1.10 in any cell. Independently report the timing ceiling on both
CPUs. Reject if the upper 97.5th percentile of even the all-call share
falls below 20% on both. Otherwise consider implementation only if the
observed mean tail share reaches 25% on both and each primary cell reaches
20%. Leave five points of headroom for implementation costs. Defer an
ambiguous result. An attribution fraction does not guarantee a speedup.
Any positive screen would need new panels and direct paired measurements.

## Execution limits

Operators should run each study on one Linux CPU for up to ten minutes with
512 MiB RAM and 64 MiB scratch. Use CPython 3.12.3 and SQLite 3.45.1 on WSL2,
one thread, hash seed zero and no models or live settings. Only the local
synthetic fake embedder runs. No public quality or provider claim follows.

[study]: https://github.com/lazarevtill/Morgan/blob/8b867cdcc733e386f52f1ce27e914e1a5bf7dfc6/docs/measurements/2027-01-01-recall-attribution/README.md
[call]: https://github.com/lazarevtill/Morgan/blob/9226100f5596468749b3f58f12690eca59c704ae/morgan_brain/memory/module.py#L538-L563
[fixture]: https://github.com/lazarevtill/Morgan/blob/8b867cdcc733e386f52f1ce27e914e1a5bf7dfc6/tests/benchmarks/family_cost.py
