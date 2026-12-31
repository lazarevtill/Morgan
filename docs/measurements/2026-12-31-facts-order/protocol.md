# Order a bounded fact list by recording instant

MCP maintainers can test the [newest-first contract](../../WIRING.md#6-the-mcp-server)
on `cc91292269b1dabc168dab2a748d94d210746565`. Sorting timestamps as strings can
discard a newer record before returning a limited page. On 21 August 2025, 18:00 at
UTC+09:00 is an hour earlier than 10:00 UTC. Compare instants, retain incoming order
at ties and preserve the original timestamp strings.

## Frozen cases

Benchmark engineers should check the real gate and in-process MCP server. Use two
temporary SQLite databases per split with identical logical facts. Represent all
recordings in UTC in one and mix offsets in the other. Assign integer microsecond
ranks before formatting. Use seed 6203 for development and 9151 for confirmation
with disjoint dates and IDs and different offsets. Freeze the generator before comparison.

- Write 16 keys in each of the owner's projects `personal`, `p` and `q` and 16 for
  another user in `p`. Shuffle writes. Fix a start before all recordings. Include
  a local-time inversion, a date crossing, negative and fractional offsets including
  UTC+05:45, microsecond gaps and equal instants.
- Read the personal default, a named project, a named project with a subject filter,
  all projects explicitly and an empty project. Cross each with limits 1, 2, 7, the
  default and 200. Compare all 50 cases per split.
- Check membership independently. Order the full CLI handler rows by assigned integer
  rank descending with a stable sort. Check the exact order, original values, provenance,
  bounded fields and remaining count in MCP. Compare full CLI observations between
  revisions. Test legacy naive UTC, absent times, ties, extrema, malformed input,
  truncation and invalid limits separately.

## Decision

Reviewers should require at least one incumbent inversion on each split and all 50
candidate checks to pass. A single UTC, scoping, metadata or CLI regression rejects
the change. A string sort remains the simplest baseline. The tests make no claim about
how often users record mixed offsets.

Run development first and reproduce independently before confirmation. Use Python
3.12.3, SQLite 3.45.1, MCP 1.30.0 and sqlite-vec 0.1.9 on Ubuntu WSL2 with one CPU,
256 MiB, two minutes per run and no model, embedding endpoint or private data.
Report the extra work of parsing dates. This is a correctness gate with no speed claim.
