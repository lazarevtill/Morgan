# What can a smaller MCP text block save?

Adapter maintainers can use the [prior size study][prior] to decide
whether to change how the personal MCP server returns four read tools.
FastMCP [formats a dictionary][sdk] as an indented JSON text block and
returns its structured value as well. The [protocol][spec] recommends
keeping the text for compatibility. A caller that already serializes the
structured value compactly can get the same context without a server change.

## Question and controls

Researchers should first measure a counterfactual on the **actual SDK responses**
of `ec464feac62fe2a5da4d44515b10fd3ec7a05a9e`. Preserve every JSON field, type,
string, array and key order. Remove only JSON whitespace outside strings from
the single text block. Compare the measured SDK output, this compact rendering
and a consumer serializing structuredContent without indentation. Do not drop
either representation or change the evidence selection. Do not implement
a server change if this comparison fails. It measures available savings,
not an actual serving improvement.

Use Windows, Python 3.12.10, SQLite 3.49.1, sqlite-vec 0.1.9, MCP 1.30.0,
Pydantic 2.14.4 and pydantic-core 2.50.5. Run with hash seed zero.
Use the in-process SDK session from the integration tests to call tools and
check the direct dispatch result independently. Keep settings and data in
isolated temporary directories. Use no providers and no embeddings. Neither
the team service nor the write tools is part of the size comparison.

## Matched calls

Benchmark engineers should freeze the generator and scorer before measuring
the first response. Use seed 3709 for development and 8161 for confirmation.
Each split crosses English and Russian, personal and named scopes, short and
long records, and two vocabularies. Use fresh terms and identifiers on the
second split. Give each of the 16 fixtures its own database with a fixed clock
for writes, stable IDs, Unicode and escaped JSON, untrusted instruction-like
text, an earlier revision, a conflict, supported facts, and distractors from
another owner and another project. Keep record bodies near 60 characters for
short fixtures, 160 for long fixtures with one 1,000-character exception.
Read at a fixed UTC cutoff where supported. Keep facts unambiguously current.

Each fixture supplies two calls per tool. Use recall and facts at one and
eight results with sufficient matches, evidence and inspect_context at one
and four IDs. Include exact Unicode spans, history, provenance and remaining
counts. Require 128 successful results per split. Separately check eight
empty, missing or invalid requests across all four tools, including an
inspection limit. Count no failure or refusal as a saving.

Compare parsed text to structured content and direct reads, including exact
values, key order and types. Reject a different output schema, error, extra
or missing key, foreign data, revision, quote or database change. Record
tool and payload digests. Errors must remain errors, with no synthetic
foreign content. Preserve direct CLI behavior. No services or public ports.

## Scoring and stop rules

Reviewers should use tiktoken 0.12.0 encode_ordinary on the text block of
each call separately. Use both [published vocabularies][vocab] offline.
These count input text only. Clients may choose another representation,
template or tokenizer. Do not convert counts into provider prices.

| Vocabulary | SHA-256 |
| --- | --- |
| cl100k_base | `223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7` |
| o200k_base | `446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d` |

Report tokens, text UTF-8 bytes, compact structured bytes and complete
CallToolResult JSON bytes including escaping and both outputs. Use the SDK
serializer with aliases and without null **model** attributes. Preserve null
values inside dictionaries. This excludes framing, request IDs, HTTP and
initialization. Give totals, per-tool results, median and worst savings.
Resample the 16 paired fixtures with replacement 10,000 times using
Python Random(301) and randrange. Keep all eight calls together. Compute
one minus the ratio of summed counts, with sorted indices 249 and 9749
for the paired interval.

Stop unless total text tokens fall by at least 20% on **each** tokenizer
and total result bytes fall by at least 10%, with positive lower bounds
on all three and no per-tool aggregate regression. A server change has
maintenance cost and adds no advantage for existing compact consumers.
Require two independent development replays on CPU 4 and 9 of the same
Ryzen AI Max+ 395 before implementing. Keep confirmation unused until an
actual server change passes the same development gates. If warranted,
freeze exact CPU, transport, client, error and compatibility controls
before implementation. Reject a median serialization cost increase over
10%. No change to global SDK behavior, tool discovery or CLI configuration.

Limit each replay to 136 SDK tool calls, 136 matching direct requests,
10 seconds per request, five minutes on one CPU, 512 MiB process memory,
64 MiB scratch space and 2 MiB of receipts. No inference calls or executable
downloads. The two public vocabulary files together must stay below 6 MiB.

[prior]: ../2026-10-context-inspection.md
[sdk]: https://github.com/modelcontextprotocol/python-sdk/blob/v1.30.0/src/mcp/server/fastmcp/utilities/func_metadata.py
[spec]: https://modelcontextprotocol.io/specification/2025-11-25/server/tools#structured-content
[vocab]: https://github.com/openai/tiktoken/blob/0.12.0/tiktoken_ext/openai_public.py
