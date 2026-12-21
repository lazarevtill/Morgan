# Synthetic local sleep reviewer comparison — 2026-12-21

**Decision: keep the second model advisory; do not add a required or automatic gate.**
On this fixture a Qwen4 reviewer rejected unsupported writes, but it could not return a
decision for most valid corrections. The apparent perfect JSON-arm memory score depends on
fallback to the baseline for those decisions, not on the model affirming them.

## Fixed test

Morgan runtime base: `e87c089818cec1c25380b338b71fc04730c885cb`. CPython 3.12.16,
fresh SQLite databases, deterministic hash-style fixture embeddings, frozen consolidation
candidate, and one approved OpenAI-compatible endpoint reporting `desk/qwen4-35b`.
Temperature 0; the request asks to disable thinking, but server-side compliance with that
option was not verified. Model snapshot and serving build were not independently known.
There were 16 semantic fixtures (eight actual corrections and eight unsupported edits) and
eight controls. Three repeats exercised the same cases in alternating order: 48 paired
semantic observations and 24 control pairs per configuration, not 48 independent cases.

After every arm the evaluator reopens the database and checks the exact fact and evidence
IDs. A committed run must have a receipt and replay without proposing again. Incorrect
source IDs and user-stated protections are exercised outside the reviewer's authority.
This is intentionally a difficult, balanced fixture; its baseline error rate is not a
production estimate. See the [protocol](../research/sleep-critic-evaluation.md) and
[per-case results](2026-12-sleep-critic.json).

| Configuration | Exact post-run facts, baseline → reviewed | Wrong saves, baseline → reviewed | Usable reviews | Reviewer-arm p50 / p95 | Reviewer prompt / output tokens |
| --- | --- | --- | --- | --- | --- |
| Text response, ceiling 96 | 24/48 → 45/48 | 24 → 3 | 21/48 | 1.76 / 1.93 s | 7,056 / 3,762 |
| JSON object, ceiling 192, exploratory | 24/48 → 48/48 | 24 → 0 | 30/48 | 3.15 / 3.66 s | 7,056 / 6,193 |

The baseline memory step's p50 was about 3 ms in this isolated fixture, with no upstream
proposer inference. Review-arm time includes the extra model call; it is not full production
latency or a Ryzen throughput benchmark. The second mode changes both the response format and
the token ceiling, so this test cannot attribute the improvement to either factor alone.

Every successful replay and all control pairs passed. In the tested policy an unavailable
review falls back; neither variant lost a valid correction. In the JSON variant, however,
only 6/24 genuine corrections got a usable accept. The other 18 ran out of output budget.
A mandatory gate holding all unavailable items would have deferred those 18 valid writes.
The JSON variant rejected all 24 unsupported proposals. The text configuration produced no usable accepts and 27 token-limited responses. Neither
configuration met the predeclared 100% usable-review screen; the result does not advance to a deployment holdout.

## Verification and next step

Focused storage, consolidation, SDK, subprocess CLI and evaluator regressions passed
(123 tests). Ruff, mypy and Bandit passed. A wheel was built and its offline evaluator was
run outside the checkout. The benchmark retains no credentials, endpoint address, model
response body, real memories or real identifiers. No access check, proof gate, scheduler,
live service or data path changed.

If further work is worthwhile, first test a response format with a smaller bounded decision
on a new predeclared collection of harder valid and invalid updates. Keep the reviewer as
an advisory signal and measure availability, false vetoes, and total incremental model cost
separately from the correctness of the durable memory transaction.

## Full-suite comparison: incomplete

The full baseline/experiment comparison did not complete in this executor. The two initial
runs reached about 70% before the executor denied the address used by a legacy unreachable-host
test. A second attempt omitted only that test; the executor then stopped the comparison on a
blocked PyPI dependency request. Neither attempt establishes full-suite parity or a clean full
run. The checks listed above (including 123 focused tests) are the verified result. No runtime
or test change was made to bypass either restriction.
