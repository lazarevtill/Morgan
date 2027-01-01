# Recall limits and the cost of late annotations

Memory maintainers can use this update to the [research ledger][prior] to
review two effects of a recall limit. A negative request could return
almost every matching event. A normal positive request validates more
records than it sends. Only the first warrants a change on present evidence.

## Decisions

Reviewers can reproduce each comparison from the linked protocol, driver
and receipts. The [combined test](integration.md) covers 30 open proposals
against main `d046439ec52519357627ae08ec51989b933b0056`.

| HYPOTHESIS | OWNER | BASELINE | CANDIDATE | DATASET | QUALITY DELTA | COST DELTA | SECURITY | INDEPENDENT REPRODUCTION | DECISION | EVIDENCE | NEXT STEP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Reject negative counts before dispatch | Core and CLI | Any integer | Nonnegative SDK, gate and CLI checks | 216 synthetic calls, two panels | 180 to 216 correct outcomes, ties caller guard | 18 negative CLI database opens to zero | Same authorized scopes, MCP unchanged | Six files matched on a second checkout | ACCEPT for review | [#221][width] [Results][counts] | Keep zero and supported positive counts |
| Avoid annotations past eight | Recall | Complete eligibility and annotations | Time the potentially avoidable work | 6 synthetic workloads, 4,608 calls per run | All ordered answers matched | Tail accounted for 1.13% and 1.14% versus 20% required | No skipped reads or checks | Separate operator reproduced initial rejection | REJECT | [Measurements](README.md) | Retain the reader |
| Repeat the measurement recipe | Benchmark | Original pair of runs | Fresh pair on the same host | Same 9,216 measured calls | Same hashes | One CPU 4 p95 ratio was 1.152 versus at most 1.10 | No behavior changes | CPU 9 met its overhead guard | DEFER repeatable timing claim | [Replay](README.md#a-replay-exceeded-the-overhead-limit) | Report the failed run separately |

## Scope and dependencies

Implementers should preserve the [capability boundaries][scope]. The diagram
connects each test to the part of the request it covers.

```mermaid
flowchart LR
  Limits[Recall count] --> Request[Validate integer at entry]
  Limits --> Output[Limit returned records]
  Request --> CLI[CLI before database open]
  Request --> Gate[SDK construction and gate dispatch]
  Output --> Checks[Read and validate full ranked set]
  Checks --> Tail[Time later annotations]
  Tail --> Reject[Keep full path]
  Tail --> Repeat[Disclose p95 repeat failure]
```

The experiments shared one host. They used isolated owners and projects
with synthetic evidence. A request for −1 returned 119 of 120 matches
across three intentionally selected projects on the first panel.
It did not disclose a different owner's records. The change leaves
existing zero behavior, explicit cross-project selection, the MCP
limit of 1–20 and positive SDK counts above 20 untouched. No live
models, company data, future revocations or remote clients were tested.

## Ranked next questions

Researchers should take these questions in order of demonstrated impact.

1. **Handbook corrections.** In a three-document chain with an additional
   direct edge, three of six file orders led with a replaced policy.
   Check historical filtering, named decisions and exact incidents.
   A named intermediate decision invalidated an initial candidate
   despite passing the first matrix.
2. **Cited public passages.** Compare an ordinary client, a client
   filtering 20 results and direct access to pinned, unmodified proposals.
   Require the complete paragraph in one section.
3. **Explicit offline reads.** Compare the existing SDK keyword flag and
   a separate keyword-only MCP session before exposing another option.
   Defer until a caller needs a switch inside a single session.

[prior]: https://github.com/lazarevtill/Morgan/blob/09a12e72a20a19061796f3f58d7e002c9272d73b/docs/measurements/2027-01-01-quac-hybrid/wave.md
[scope]: https://github.com/lazarevtill/Morgan/blob/d046439ec52519357627ae08ec51989b933b0056/docs/measurements/2026-12-31-recall-cost/boundaries.md
[width]: https://github.com/lazarevtill/Morgan/pull/221
[counts]: https://github.com/lazarevtill/Morgan/blob/6e7364f4d208fccf7b61fc4fd5a6d70137793c66/docs/measurements/2027-01-01-recall-limit/README.md
