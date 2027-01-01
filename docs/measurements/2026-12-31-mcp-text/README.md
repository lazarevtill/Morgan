# Compact text for four personal MCP reads

Client developers can use [#198][pr] to reduce the text they pass to a model. On 128
held-out reads, the one-pass converter removed **22.69% to 23.68% of text tokens**
across two tokenizers and **12.03% of complete result bytes**. It kept every field.
Clients already rendering `structuredContent` compactly saved **zero additional tokens**.

| Hypothesis | Owner | Baseline | Candidate | Dataset | Quality delta | Cost delta | Security | Independent reproduction | Decision | Evidence | Next step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CP1, compact after SDK rendering | Personal MCP | `ec464fea` | `53eda284` | 16 synthetic development fixtures | Same values and errors | 12.03% fewer result bytes, 13.02% more conversion time | Scope and database checks passed | CPU 9 took 13.19% longer | Reject | [Second rendering](second-pass.md) | Avoid rendering twice |
| CP2, render compact text once | Personal MCP | `9226100f` | `b5709419` | 16 development and 16 fresh fixtures | Same values and errors | 12.03% fewer confirmation bytes, 10.66% less conversion time | Scope, provenance and both output checks passed | CPU 9 matched sizes and saved 11.31% conversion time | Accept for review | [Development](one-pass-dev.json), [confirmation](one-pass-holdout.json) | Recheck conversion when upgrading FastMCP |

## What changed between attempts

Adapter maintainers can trace why the [size screen](protocol.md) alone could not justify
a change. CP1 replaced text after FastMCP indented it. Both runs exceeded the
[10% cost limit](serving.md). CP1 stopped before confirmation.

After [#189][facts] added historical fact queries, we froze discovery on `9226100f`.
The [CP2 converter][code] produces compact text once from the generated output model,
keeps the structured value and defers other shapes to FastMCP. The [new protocol](one-pass.md)
changed the baseline and timing procedure. Compare each candidate with its own control.

## Savings by representation

Reviewers can compare both panels below. Each arm on each CPU made 128 successful
SDK calls and eight empty, missing or invalid controls, paired with direct dispatch.
Only successes counted toward savings. Both development repeats passed before we
[locked the results][lock] and opened confirmation. Seeds 3709 and 8161 generated
different terms and IDs across English and Russian, two scopes and two record lengths.

The thresholds were 20% per tokenizer and 10% for the complete SDK result, with
positive lower bounds and no tool regressions. We counted each text block separately.
Result bytes include both representations and escaping. They exclude transport framing.

| Panel | Measure | Baseline → CP2 | Total saving | Paired 95% interval | Median per call | Smallest saving |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Dev | cl100k_base | 141,210 → 108,614 | 23.08% | 21.55%–24.69% | 24.12% | 11.94% |
| Dev | o200k_base | 135,686 → 103,810 | 23.49% | 22.37%–24.70% | 23.69% | 14.10% |
| Dev | Text bytes | 450,481 → 358,697 | 20.37% | 18.70%–22.25% | 20.69% | 9.42% |
| Dev | Result bytes | 868,284 → 763,838 | 12.03% | 11.00%–13.18% | 12.05% | 5.45% |
| Confirm | cl100k_base | 143,832 → 111,202 | 22.69% | 20.95%–24.50% | 24.24% | 11.25% |
| Confirm | o200k_base | 134,732 → 102,826 | 23.68% | 22.63%–24.84% | 23.93% | 14.75% |
| Confirm | Text bytes | 450,862 → 358,964 | 20.38% | 18.68%–22.27% | 21.01% | 9.45% |
| Confirm | Result bytes | 868,966 → 764,392 | 12.03% | 10.99%–13.20% | 12.18% | 5.47% |

Each pair shows development / confirmation, with 32 calls per tool per panel.
The last column gives UTF-8 bytes for CP2 text and an existing compact reader in either arm.

| Tool | cl100k saved | o200k saved | Text bytes saved | Result bytes saved | Compact reader bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| evidence | 21.61% / 21.13% | 22.15% / 22.35% | 19.13% / 19.12% | 11.27% / 11.27% | 91,746 / 91,772 |
| facts | 22.50% / 22.17% | 22.76% / 22.93% | 20.55% / 20.54% | 12.04% / 12.04% | 79,314 / 79,332 |
| inspect_context | 25.65% / 25.23% | 25.99% / 26.18% | 22.01% / 22.01% | 13.16% / 13.16% | 119,900 / 119,918 |
| recall | 21.39% / 21.08% | 21.91% / 22.11% | 18.85% / 18.92% | 11.00% / 11.04% | 67,737 / 67,942 |

## Conversion time and uncertainty

Performance engineers can [replay the comparison](replay.md) using the raw blocks in
both receipts. The driver compared registered CP2 metadata with SDK metadata built from
the same handlers. It verified all serialized results against captured calls before
timing conversion through final SDK serialization. It excluded retrieval, dispatch,
input and final schema checks, I/O and transport.

Four warmup passes per arm preceded 12 alternating pairs, baseline first. Each block
repeated 32 cases per tool 16 times, totaling 2,048 conversions. The times below are
median block times divided by 2,048. Savings use the median of paired reductions.
Both the median paired CP2/baseline ratio and ratio of medians had to stay at or
below 1.10. CP2 was faster in all 12 pairs on each panel and CPU.

| Panel | CPU | Baseline → CP2, µs per conversion | Paired saving | Paired 95% interval | Ratio of medians |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dev | 4 | 36.54 → 32.38 | 12.08% | 10.83%–12.83% | 0.8860 |
| Dev | 9 | 36.38 → 32.19 | 11.54% | 10.05%–12.12% | 0.8848 |
| Confirm | 4 | 37.83 → 34.07 | 10.66% | 9.58%–12.57% | 0.9005 |
| Confirm | 9 | 34.27 → 30.44 | 11.31% | 10.99%–11.79% | 0.8881 |

Each interval used 10,000 paired bootstrap draws with seed 301. Size comparisons
resampled fixtures and timing comparisons resampled block pairs. CPU 9 independently
repeated CPU 4's work on one Ryzen AI Max+ 395. These synthetic runs provide no client
telemetry, end-to-end latency, provider prices or evidence about generated answers.

Reviewers can [rescore the recovered captures](replay.md#verify-the-original-sdk-captures)
without rerunning Morgan. The [archive](captures.zip) contains all seven original input
and SDK response files and four per-call score files. The earlier receipts pin nine of
the eleven [file hashes](captures.sha256). We first recorded the two CP2 score-file
hashes during recovery. Rescoring the original inputs reproduced both files exactly.

## Compatibility and limits

Reviewers should repeat the checks on SDK upgrades. FastMCP may change its
`FuncMetadata` subclass contract. We used Windows, Python 3.12.10, SQLite 3.49.1,
sqlite-vec 0.1.9, MCP 1.30.0, Pydantic 2.14.4, pydantic-core 2.50.5 and tiktoken 0.12.0.
All seven declarations matched. Native stdio and in-process HTTP agreed after
normalizing text whitespace. The size panels omitted the optional facts cutoff.

A separate independent check used two sessions and 23 synthetic SDK calls per arm,
including eight expected errors. It covered cutoffs, scopes, provenance, replayed
writes and both model and final schema validation. It reported no warnings.
On Linux, 52 focused tests passed at `b5709419`, along with Ruff lint and format
checks, mypy and Bandit. No model, team service or production records were involved.

[pr]: https://github.com/lazarevtill/Morgan/pull/198
[facts]: https://github.com/lazarevtill/Morgan/pull/189
[code]: https://github.com/lazarevtill/Morgan/blob/b5709419f027e7b9d1703b4859bd98c8b1a13af0/morgan_brain/surfaces/mcp_server.py
[lock]: https://github.com/lazarevtill/Morgan/commit/f200c2596c4d480e7108598f4ba54227d5a68d83
