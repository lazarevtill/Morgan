# A second rendering of personal MCP reads exceeded the cost limit

Adapter maintainers should reject CP1. Its [server override][candidate] let FastMCP
build the usual indented JSON, then serialized the validated dictionary a second time
to replace that text. The compact text matched the [size prediction](screen.json),
but conversion and serialization took **13.0% and 13.2% longer** on two CPUs.
The [cost limit](serving.md) was 10%. We left confirmation seed 8161 unused.

| Hypothesis | Owner | Baseline | Candidate | Dataset | Quality delta | Cost delta | Security | Independent reproduction | Decision | Evidence | Next step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CP1, compact the validated text copy | Personal MCP | `ec464fea` | `53eda284` | 16 synthetic development fixtures | Same structured results and refusals | 12.03% fewer result bytes, 13.0% more serialization time | Scope, provenance and database checks passed | CPU 9 matched sizes and found 13.2% extra time | Reject | [Summary](second-pass.json), [CPU 4](cost4.json), [CPU 9](cost9.json) | Keep the existing server |

## What the clients received

Client developers can compare both representations under the [original protocol](protocol.md).
Development seed 3709 crossed English and Russian, personal and named projects, short
and long records, and two vocabularies. Each arm on each CPU supplied 128 successful SDK
reads and eight controls, each paired with direct dispatch. Four controls returned empty
or missing results and four returned refusals.
We excluded all eight from savings. The ordered declarations of all seven tools matched,
including schemas and annotations. Each successful result matched the predicted bytes
after compacting only the text. All refusals matched byte for byte.

| Measure | Baseline | CP1 | Total saving | Paired 95% interval | Median per call | Smallest saving |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| cl100k_base tokens | 141,210 | 108,614 | 23.08% | 21.55–24.69% | 24.12% | 11.94% |
| o200k_base tokens | 135,686 | 103,810 | 23.49% | 22.37–24.70% | 23.69% | 14.10% |
| Text UTF-8 bytes | 450,481 | 358,697 | 20.37% | 18.70–22.25% | 20.69% | 9.42% |
| SDK result bytes | 868,284 | 763,838 | 12.03% | 11.00–13.18% | 12.05% | 5.45% |

The size test passed both 20% token thresholds and the 10% result threshold. Result bytes
include both representations and JSON escaping, excluding transport framing. A client
already rendering `structuredContent` compactly used 358,697 bytes in both arms and
received no additional text savings. Token counts apply only to the isolated text blocks.

## Where CP1 spent time

Performance reviewers can check the [cost driver](https://github.com/lazarevtill/Morgan/blob/15cb4a851abc441f62ffa82c1d6c6581b661b3e8/tests/benchmarks/mcp_text_cost.py)
against both sets of raw blocks. It preloaded the original dictionaries and verified all
128 pairs of serialized results against the SDK captures. The timer covered SDK conversion,
the candidate override where applicable, construction of `CallToolResult` and serialization.
It excluded retrieval, dispatch, final schema checks, I/O, assertions and token counting.

Each CPU ran one process on the candidate revision. Four warmup passes per arm preceded
12 pairs, alternating which arm went first, beginning with baseline. Each block timed
facts, recall, evidence and inspect_context in that order. Each tool repeated its 32 calls
in fixture and size order 16 times. That gives 2,048 conversions per block and 24,576
timed conversions per arm per CPU. CP1 was slower in all 12 pairs on each CPU.

| CPU | Median block time per call, µs | Median paired ratio | Paired 95% interval | Ratio of medians |
| --- | ---: | ---: | ---: | ---: |
| [4](cost4.json) | 36.81 → 41.62 | 1.1302 | 1.1237–1.1453 | 1.1307 |
| [9](cost9.json) | 35.92 → 40.78 | 1.1319 | 1.1255–1.1559 | 1.1355 |

Ratios divide CP1 by baseline. Either ratio above 1.10 vetoed the candidate.
Both intervals lay entirely above it. Each interval used 10,000 paired bootstrap
draws with seed 301. Size estimates resampled whole fixtures, timing estimates whole
block pairs. The following tool breakdown uses aggregate savings and median paired costs.

| Tool | cl100k saved | o200k saved | Result bytes saved | CPU 4 time increase | CPU 9 time increase |
| --- | ---: | ---: | ---: | ---: | ---: |
| facts | 22.50% | 22.76% | 12.04% | 14.37% | 12.75% |
| recall | 21.39% | 21.91% | 11.00% | 14.00% | 13.56% |
| evidence | 21.61% | 22.15% | 11.27% | 13.84% | 14.32% |
| inspect_context | 25.65% | 25.99% | 13.16% | 11.83% | 13.74% |

## How to audit the receipts

Reviewers can use the [shared replay](replay.md) and [summary](second-pass.json) to
distinguish the first size estimate from the measured server variant. The original driver
at `6da09c51aa77522525c4c6caefbb6c1d78c37fbc` predicted compact bytes from [baseline][base].
The [paired driver][driver] retained the same fixtures and size calculation. It added
revision checks, full discovery and control records, then verified the actual candidate
against the prediction. The baseline capture and scorer hashes therefore changed.
The aggregate and per-tool size summaries matched the original screen exactly.

Native stdio and in-process streamable HTTP each exercised discovery, four read calls
and two errors. HTTP also rejected a request without authorization. The transport
driver verified each expected rendering before normalizing the four text blocks for
hashing. The normalized hashes matched across transports, arms and CPUs. A benchmark
log line preceded the first CPU 4 baseline receipt at `4d965efd`. The [logging fix][log]
changed only the driver's log routing. The clean rerun matched the original JSON line.

Both CPUs used the same Ryzen AI Max+ 395 on Windows with Python 3.12.10, SQLite 3.49.1,
sqlite-vec 0.1.9, MCP 1.30.0, Pydantic 2.14.4, pydantic-core 2.50.5 and tiktoken 0.12.0.
The second process repeated the same synthetic histories. The study measured neither
end-to-end serving latency nor provider bills. It used no model and covered no team service.
The archived files contain only measurements and digests. Timing files use LF in place
of Windows stdout's final CRLF. The size decision in the summary applies to bytes and
tokens only. The overall decision includes the cost veto.

[base]: https://github.com/lazarevtill/Morgan/blob/ec464feac62fe2a5da4d44515b10fd3ec7a05a9e/morgan_brain/surfaces/mcp_server.py
[candidate]: https://github.com/lazarevtill/Morgan/blob/53eda284a05f5ed34b01273c5fea4a76536d56f5/morgan_brain/surfaces/mcp_server.py
[driver]: https://github.com/lazarevtill/Morgan/tree/15cb4a851abc441f62ffa82c1d6c6581b661b3e8/tests/benchmarks
[log]: https://github.com/lazarevtill/Morgan/commit/15cb4a851abc441f62ffa82c1d6c6581b661b3e8
