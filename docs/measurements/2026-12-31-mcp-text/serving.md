# Test the compact representation on actual MCP calls

Reviewers should apply this second gate after the [size screen](protocol.md).
Both [development runs](screen.json) from
`6da09c51aa77522525c4c6caefbb6c1d78c37fbc` passed. The 128 text blocks
would use 23.08% fewer cl100k tokens and 23.49% fewer o200k tokens.
Whole SDK results would shrink 12.03%. A compact reader of structured
results already realizes the same sizes. The next question is whether
clients that consume text by default can benefit at reasonable server cost.

## Change under test

Adapter maintainers should keep the existing four read tools, direct
dispatch, schema, SDK tuple and both validation stages. A local FastMCP
subclass can delegate once and replace the sole text value with compact
Pydantic JSON of the validated dictionary. Preserve all other result shapes.
No new option, extra call, client requirement or change to writes.
An explicit CallToolResult skips the [SDK's final schema validation][sdk]
and is outside this test. Keep the CLI, team server and memory core intact.

## Pairing and compatibility

Benchmark engineers should keep the first protocol, including its frozen
generator and all size thresholds. Per arm and CPU, collect exactly 128
successes plus the eight controls and the matching direct requests.
Use a fresh process with the expected clean revision and identical versions.
Verify all seven declarations in order including their schemas and annotations.
Retain the frozen four-tool digest. Compare direct outputs, error messages,
all result fields and the on-disk checks. Require every successful SDK result,
including empty controls, to equal the original after replacing only its
indented text with the compact prediction. Require byte-identical SDK errors.
Only after this match use the frozen baseline scorer to count both outputs.

Before confirmation, also cover UTF-8 and escapes, exact source and quote
offsets, visible, absent and foreign IDs together, and preserved write behavior.
Check native stdio with a synthetic local database, parsing every response
including discovery, all four reads, missing and invalid arguments. Exercise
streamable HTTP in process without a network listener. Allow up to 50 extra
calls per transport per arm, one CPU, 120 seconds, 512 MiB per process and
32 MiB of scratch for these separate checks. No personal settings, provider
or model call. One semantic, authorization or lifecycle discrepancy vetoes
the change.

## Measure serialization cost

Performance reviewers can isolate just the part of the SDK call that changes.
Preload the original 128 ordered dictionaries. Use the same SDK function
metadata for a dictionary return, prepared once. A benchmark-only FastMCP
subclass returns its convert_result output. Time this path directly and as
the superclass of the actual candidate override through multiple inheritance.
Check the method order. Include conversion, the override, any additional
rendering, construction of CallToolResult from the tuple, and final SDK
serialization with aliases and null model attributes omitted. Compare all
128 pairs with their actual result bytes before timing. No extra requests.
Exclude retrieval, unchanged dispatch and schema checks, I/O, hashing,
tokenizers and assertions. No end-to-end latency claim follows.

Use one process on the candidate revision per CPU. Warm up each arm with
four full passes. Take 12 pairs alternating baseline first and candidate
first, starting with baseline first. Use 16 passes over all 128 cases in a
block. Group by tool in frozen generator order, with the same 32 cases
per tool in fixture then size order, 16 times each. Record all four tool
times in nanoseconds using perf_counter_ns. Sum them for each block.
Report tool ratios and wall times per call from block totals. For each
CPU use the median paired candidate/baseline cost ratio and the ratio of
medians, vetoing a ratio over 1.10. Resample 12 whole pairs with replacement
10,000 times using Python Random(301) and randrange, and take sorted indices
249 and 9749 for the paired median ratio. Defer if its interval straddles
1.10. Allow five minutes, 512 MiB and 2 MiB of receipts per cost run.

Use CPU 4 and independent CPU 9 on the same machine, without simultaneous
work on either logical CPU. Retain all blocks. Only open confirmation if
both development replays and all compatibility checks pass. Repeat both
gates on confirmation. No subsequent search over implementations on the
same confirmation set. Archive a failed measurement without changing the
server or claiming savings in provider bills.

[sdk]: https://github.com/modelcontextprotocol/python-sdk/blob/v1.30.0/src/mcp/server/lowlevel/server.py#L543-L584
