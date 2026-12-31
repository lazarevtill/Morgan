# Historical synthetic sleep critic comparison — 2026-12-21

**Decision: do not make a second model a required or automatic gate.** An
optional reviewer rejected unsupported writes in this frozen experiment, but
often failed to return an accept for valid corrections. The apparent perfect
JSON-arm result depends on falling back to the baseline, not on model approval.

This report accompanies the [sleep proposal](../research/2026-12-18-sleep-mode-memory-heartbeat.md).
It preserves a historical experiment from an unmerged branch; the old sleep
runtime/evaluator is not part of the current implementation, and the results
have not been rerun on current main.

## Provenance and method

- Runtime baseline: [local sleep prototype][runtime-base]. Measured source and
  synthetic fixture: [experimental revision][experiment] and its
  [protocol][protocol]. The final historical report is at [archive revision][archive].
- The original per-case [machine-readable receipt](2026-12-sleep-critic.json)
  is unchanged from that archive (Git blob
  `4e7e492887ba0f205cab68e6deabc8b350044c33`).
- CPython 3.12.16, new SQLite database per arm, deterministic fixture embeddings
  and fixed proposer. The approved OpenAI-compatible endpoint reported
  `desk/qwen4-35b`; temperature 0. Model snapshot, serving build and whether the
  server honored the thinking-disable request were not independently established.
- 24 synthetic cases: eight genuine corrections, eight unsupported edits and
  eight controls. Three repeats give 48 paired decisions and 24 paired controls
  per configuration, not 48 independent cases. The balanced baseline error
  rate is not a production estimate.
- Both arms use the same proposer. The reviewer sees a synthetic current value,
  proposed value and evidence. A reject leaves the item pending. An unavailable
  review falls back to baseline. The evaluator reopens the database, verifies
  exact fact/support IDs and checks receipt replay, with protected facts and
  invalid support IDs exercised separately.

## Recorded result

| Configuration | Correct, baseline → reviewed | Wrong saves, baseline → reviewed | Usable reviews | Reviewer p50 / p95 | Prompt / output tokens |
| --- | --- | --- | --- | --- | --- |
| Text, 96 output token ceiling | 24/48 → 45/48 | 24 → 3 | 21/48 | 1.76 / 1.93 s | 7,056 / 3,762 |
| JSON object, 192 ceiling (exploratory) | 24/48 → 48/48 | 24 → 0 | 30/48 | 3.15 / 3.66 s | 7,056 / 6,193 |

The JSON variant returned 24 usable rejects and only 6/24 usable accepts on
genuine corrections. The remaining 18 genuine corrections hit the output
budget and depended on fallback. A mandatory gate deferring unavailable
reviews would therefore defer those 18 valid writes. Text returned no usable
accepts and 27 token-limited responses. Both configurations failed the
predeclared usable-review requirement; neither advanced to a deployment holdout.

All recorded control pairs and committed replays passed. Baseline p50 was
about 3 ms without upstream proposer inference; reviewed times include the
extra call, not full production latency. The compact receipt retains individual
review-call seconds but not individual baseline/commit timings or replay flags;
its combined step timing and replay summaries cannot be independently reconstructed
from those compact rows alone. The exploratory configuration changed
both output format and token ceiling, so the effect cannot be attributed to
either alone.

## Historical software verification

The unchanged Tests workflow ran the full unfiltered pytest suite on Ubuntu
and CPython 3.12.16 on December 21. These are historical software checks, not
proof a reviewer is effective or ready to deploy.

| Exact revision | Tests run | Passed | Skipped | Failed |
| --- | --- | --- | --- | --- |
| [Baseline][runtime-base] | [50821488871][baseline-ci] | 2,274 | 4 | 0 |
| [Experiment][experiment] | [50821429521][experiment-ci] | 2,289 | 4 | 0 |

The archived report also records 123 focused tests, static checks and an
offline wheel evaluator. Neither the benchmark nor this archival change alters
access rules, source admission, memory serving, scheduling or provider behavior.

If revisited, use a new predeclared synthetic holdout with harder valid and
invalid changes, measure unavailable decisions, false vetoes and incremental
model cost, and keep semantic review advisory until independently justified.
Do not treat repeated runs as independent evidence or tune the old fixture
and reuse it as the holdout.

[runtime-base]: https://github.com/lazarevtill/Morgan/tree/e87c089818cec1c25380b338b71fc04730c885cb
[experiment]: https://github.com/lazarevtill/Morgan/tree/1effa326390345a61a7fa3a8a75bad8f0b112990
[protocol]: https://github.com/lazarevtill/Morgan/blob/88c0d8d56ad456fdcbbd6cf7dad4c8074fb0efb3/docs/research/sleep-critic-evaluation.md
[archive]: https://github.com/lazarevtill/Morgan/blob/88c0d8d56ad456fdcbbd6cf7dad4c8074fb0efb3/docs/measurements/2026-12-sleep-critic.md
[baseline-ci]: https://github.com/lazarevtill/Morgan/actions/runs/50821488871
[experiment-ci]: https://github.com/lazarevtill/Morgan/actions/runs/50821429521
