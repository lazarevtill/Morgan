# Event identity, preview limits and passage retrieval

Maintainers can use this continuation of the [previous ledger][prior] to decide what merits
review. The event timestamp fix passed its checks. A later latency failure keeps the import
preview in draft. No new retrieval rule advanced. See the [integration checks](integration.md)
for combined revisions. The decisions here confer no merge approval.

## Decisions and evidence

Reviewers can follow numbered links to proposals and named links to immutable evidence.
The common product baseline for the new experiments was
`9226100f5596468749b3f58f12690eca59c704ae`. CPU 4 and CPU 9 shared one host.
Differences in rates use percentage points (pp). The [hybrid report](README.md) covers
both tests of the second window.

| HYPOTHESIS | OWNER | BASELINE | CANDIDATE | DATASET | QUALITY DELTA | COST DELTA | SECURITY | INDEPENDENT REPRODUCTION | DECISION | EVIDENCE | NEXT STEP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Recover the original MCP comparisons | Evaluation | Published size receipts | Rescore archived SDK outputs | 4 synthetic panels | 512 rows and 16 intervals reproduced | Existing one-pass result saved 12.03% of result bytes | Synthetic responses only | CPU copies matched, original scores reproduced | ACCEPT archive for review | [#199][199] [Captures][captures] | Recheck on SDK upgrades |
| Move the declaring file first | Handbook | Literal matches and client promotion | Server promotion | 96 synthetic families and 57 adapted AIPs | 44/46 to 46/46 cited IDs first, +4.35 pp vs five required, ties client | Extra scan, same model inputs | 40 controls matched | 12 hashes matched | REJECT | [#215][215] [Lookup][lookup] | Test useful passages |
| Compare repeated local times by instant | Memory SDK | Native equality and caller ISO conversion | Compare selected offsets | 12 instants each in New York and Lord Howe | 624/924 to 924/924 checks per panel, ties ISO | Zero retry writes or embeddings | Scope, lineage and reopen matched | 8 outputs identical | ACCEPT for review | [#216][216] [Identity][instant] | Review alias and retry changes together |
| Withhold weak lexical hits | Retrieval | Raw Morgan and BM25 cutoff | Local IDF coverage cutoff | 3,679 QuAC dev questions | +3.32 pp specificity vs raw, −0.07 pp utility vs cutoff | 1,145 more words than BM25 cutoff | Public section per query | Identical dev bytes | REJECT | [#217][217] [Abstention][idf] | Keep cutoffs frozen |
| Avoid reserving the full preview cap | Import | One read and known-size control | 64 KiB reads | Two generated panels | 24/72 to 72/72 constrained reports, ties control | Traced peak −255.94 MiB at 1 KiB, replay p95 +15.09% at 8 MiB | 19 controls passed | Both original runs passed, later replay failed | REVISE | [#218][218] [Code][bounded] [#219][219] [Replay][capacity] | Keep in draft |
| Improve the bounded reader's p95 | Import | Bounded reads | First-read size hint | Fresh 8 MiB files, 144 calls per arm per run | Same reports | 1.35% saving, 95% interval −8.13% to 6.16% | 33 controls passed | Dev repeated, confirmation rescored only | DEFER | [#219][219] [Hint][hint] | Retain the simpler reference |
| Splitting accounts for 20% of preview time | Benchmark | Current splitter | Precomputed counts | 4 forms at 87,000 characters | Same counts | Estimated 16.96% saving | Screening retained | 17.41% on CPU 9 | REJECT | [#219][219] [Splitter][capacity] | Leave splitter unchanged |
| Use prior location to choose rank two | Retrieval | Conventional reciprocal rank fusion | Swap hybrid ranks two and three by proximity | Same QuAC dev set | 2,326 vs 2,356 hits, −1.02 pp | 5,491 more words than raw hybrid | Dialogue-local position | Same rankings and scores | REJECT | [CPU 4][cpu4] [CPU 9][cpu9] | Keep rank order |
| Drop rank two on four-way agreement | Context | Two hybrid windows and strongest raw engine | Suppress 994 second windows | Same QuAC dev set | 2,181 vs 2,356 hits, −5.98 pp | 13.69% fewer words than hybrid vs 20% target | Same 751 false returns as hybrid | Same rankings and scores | REJECT | [CPU 4][cpu4] [CPU 9][cpu9] | Keep both windows |

## Dependencies and limits

Engineers can trace why each comparison followed from the prior evidence and where the
[capability matrix][scope] still applies. The diagram tracks research dependencies only.

```mermaid
flowchart LR
  SDK[MCP size receipts] --> Archive[Restore original captures]
  Time[Repeated hour] --> Alias[Event aliases and replay]
  Read[Address space limit] --> Blocks[Bounded reads] --> Veto[Replay p95 failure]
  Veto --> Hint[Size hint]
  Read --> Split[Separate splitter estimate]
  ID[Bare ID] --> Passage[Declaring passage gap]
  Lex[QuAC lexical controls] --> Hybrid[Matched hybrid controls]
  Hybrid --> Swap[Change rank two]
  Hybrid --> Drop[Drop rank two]
```

Nine of eleven MCP file hashes predate recovery. Two score hashes were first recorded on
recovery. Rescoring adds no new traffic sample. The timestamp proposal changes equality only.
The preview still decodes the whole export. Its replay p95 rose from 36.816 to 42.373 ms
over 24 calls per arm at a **reduced** 8 MiB cap. Physical RAM savings and performance
near the default 256 MiB cap remain unknown.

Both QuAC studies reused 361 development components with the correct section supplied.
Raw hybrid recovered a complete span for 2,345 of 2,927 positives, 92 more than Morgan lexical
and 11 fewer than conventional fusion. The respective paired 95% intervals were
+1.69 to +4.55 pp and −1.30 to +0.53 pp. Only one of 752 negatives produced an empty
hybrid result. The second-window swap needed a three-point gain, while dropping the window
allowed at most a two-point loss. The other 3,675 questions remain unscored.
No conclusions follow about generated answers, service authorization or provider superiority.

## Ranked follow-ups

Researchers should use the cheapest comparison that can settle each open question.

1. **Check invalid recall limits.** Compare negative counts on the SDK, CLI and MCP. Keep
   existing zero and positive controls and reject any change to supported results or scopes.
2. **Count unused output copies.** [Current recall][fusion] loads all events in the fused list.
   Stopping reads early would also skip validation of trailing rows. Keep every scope and
   revision check. Measure the share of time spent copying records outside the output limit.
3. **Measure reference gaps.** The adapted AIPs yielded zero substantive hits in 57 lookups
   even at 20 slots. Freeze real reference questions with independently labeled passages,
   absent sources and dated corrections. Check scoped citations before adding retrieval cost.
4. **Avoid duplicate language tests.** Reuse the [CLDR controls][cldr]. Defer broader changes
   until natural queries, access rules and evidence budgets can be matched across systems.

[prior]: https://github.com/lazarevtill/Morgan/blob/77f048ee745edd019ccb1b64c1bc40307aa543d3/docs/measurements/2027-01-01-turn-write/wave.md
[scope]: https://github.com/lazarevtill/Morgan/blob/9226100f5596468749b3f58f12690eca59c704ae/docs/measurements/2026-12-31-recall-cost/boundaries.md
[captures]: https://github.com/lazarevtill/Morgan/blob/64c4ffd706d4584edeef12c6b34d86130012ad25/docs/measurements/2026-12-31-mcp-text/replay.md#verify-the-original-sdk-captures
[lookup]: https://github.com/lazarevtill/Morgan/blob/e5cd07c99b98d2e7ded923f7514e774add37228f/docs/measurements/2027-01-01-decision-lookup/README.md
[instant]: https://github.com/lazarevtill/Morgan/blob/3f4c33070ddc77f3af985712e63a86f8610d7e31/docs/measurements/2027-01-01-event-identity/README.md
[idf]: https://github.com/lazarevtill/Morgan/blob/7bbd8baeba981bba29a6e83131974484177e0fb1/docs/measurements/2027-01-01-quac/README.md
[bounded]: https://github.com/lazarevtill/Morgan/blob/ae2b3fa9d2edbae854d1ae24daf8b770140cb227/morgan_brain/app/chatgpt_import.py#L311-L324
[capacity]: https://github.com/lazarevtill/Morgan/blob/88eebec03da7ec0521482fa1aad0cc52d46105e6/docs/measurements/2027-01-01-import-preview/README.md
[hint]: https://github.com/lazarevtill/Morgan/blob/88eebec03da7ec0521482fa1aad0cc52d46105e6/docs/measurements/2027-01-01-import-preview/hint-result.md
[cpu4]: https://github.com/lazarevtill/Morgan/blob/0f6409f5af16354492ac48b8af51e54f843e6a6c/docs/measurements/2027-01-01-quac-hybrid/run-4.json
[cpu9]: https://github.com/lazarevtill/Morgan/blob/0f6409f5af16354492ac48b8af51e54f843e6a6c/docs/measurements/2027-01-01-quac-hybrid/run-9.json
[fusion]: https://github.com/lazarevtill/Morgan/blob/9226100f5596468749b3f58f12690eca59c704ae/morgan_brain/memory/module.py#L538-L563
[cldr]: https://github.com/lazarevtill/Morgan/blob/9226100f5596468749b3f58f12690eca59c704ae/docs/measurements/2026-12-31-accented-queries/README.md
[199]: https://github.com/lazarevtill/Morgan/pull/199
[215]: https://github.com/lazarevtill/Morgan/pull/215
[216]: https://github.com/lazarevtill/Morgan/pull/216
[217]: https://github.com/lazarevtill/Morgan/pull/217
[218]: https://github.com/lazarevtill/Morgan/pull/218
[219]: https://github.com/lazarevtill/Morgan/pull/219
