# Produce the MCP text once

Server maintainers can use this follow-up to decide whether to offer compact
JSON to default readers without adding a second rendering. The previous
candidate at `53eda284a05f5ed34b01273c5fea4a76536d56f5` failed
the [serialization test](serving.md). It cost 13.02% and 13.19% extra on
development. That decision stands. Confirmation seed 8161 is untouched.

## Mechanism and scope

Implementers should test a single alternative on
`9226100f5596468749b3f58f12690eca59c704ae`, which includes historical facts.
Supply [Tool][tool] objects in existing dispatch order through the
[FastMCP constructor][server]. For the four read-only dictionary tools only,
let a local [FuncMetadata][metadata] subclass produce compact text and a
structured value as the original pair. Use the generated output model,
JSON mode and aliases. Defer unfamiliar output shapes to the SDK. Keep error
handling, input, output and low-level [schema validation][schema], context
injection, writes, direct dispatch and all seven declarations. No global
changes, duplicate calls, new dependencies or configuration.

Tool metadata has no promised subclass stability across future SDK releases.
Require focused regression tests for dictionary handling, fallback shapes,
both validation stages, writes, historical facts and exact scoped quotations.
Retain the original smoke tests of stdio and HTTP in process, including
refusals, mixed scopes and database stability. No live model calls.

## Frozen measurements

Benchmark engineers should follow the [original panel](protocol.md) and
[actual server gates](serving.md) with the following adjustments only.
Use the new baseline above on each arm's matching synthetic fixtures. Freeze
discovery before the first attempt. The new four-reader SHA-256 is
`78819640db2f9142ead4a681b590526adfe9e39023a741619e1b932b73e2b568`.
All seven tools in dispatch order have SHA-256
`2868d52c0ee6567a13c39306476003a8d63e931a086ec833b578745083a98d12`.
Keep the 128 generated successes and eight controls unchanged. The added
optional argument to facts is absent in those requests. Test it separately
in the compatibility suite. Require the two complete results to differ only
in the intended text whitespace. Compact structured consumers remain the
simpler alternative with the same text size.

For timing, take the registered read metadata and construct the original
SDK metadata from the same handlers and annotations in the candidate process.
Identify the two distinct converters. Compare both convert_result paths on
the same 128 preloaded dictionaries through final SDK serialization. Verify
each byte against actual calls before measuring. This replaces the previous
call_tool override timing shim. Exclude the unchanged handler, database,
transport, input and low-level validation in both arms. No model or network
timing enters conversion. Report every block, each tool and the paired interval.

Keep both median ratio limits at 1.10, 12 alternating pairs, 16 passes,
the 10,000 paired resamples and all previous stopping and resource limits.
Require at least 20% savings on each tokenizer and 10% in result bytes,
positive lower bounds, no tool-level regression or failed invariant and
both CPU replications before opening confirmation. Apply the same gates
to that independent panel. No tuning on confirmation. A failure retains
the baseline. Do not extrapolate to other clients, SDKs, providers or prices.

[tool]: https://github.com/modelcontextprotocol/python-sdk/blob/v1.30.0/src/mcp/server/fastmcp/tools/base.py
[server]: https://github.com/modelcontextprotocol/python-sdk/blob/v1.30.0/src/mcp/server/fastmcp/server.py
[metadata]: https://github.com/modelcontextprotocol/python-sdk/blob/v1.30.0/src/mcp/server/fastmcp/utilities/func_metadata.py
[schema]: https://github.com/modelcontextprotocol/python-sdk/blob/v1.30.0/src/mcp/server/lowlevel/server.py
