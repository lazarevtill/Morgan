# Does sorting after scope checks reduce keyword recall time?

Retrieval maintainers can use this screen to decide whether changing a single SQL
ordering expression deserves a production trial. A query may match thousands of rows
across a database but return only a few eligible records. Keep the complete eligibility
predicate, matching rules, score mapping and ranked output. Never reuse search results
between live requests.

## Mechanism and simpler controls

Engineers should compare these alternatives against Morgan at
`d046439ec52519357627ae08ec51989b933b0056`. SQLite [recommends sorting on rank][sqlite],
especially with a limit. The FTS5 [planner][planner] can consume a single ordering term.
With two terms the SQLite query engine may evaluate scope restrictions before asking for
scores. That could save work when many global hits are outside the project. It could also
introduce a temporary sort, fetch more rows or change tied results. [SQL tie order][ties]
alone offers no guarantee.

| Arm | Operation | Reason to include |
| --- | --- | --- |
| A | Existing `ORDER BY rank LIMIT ?` | The optimized path for a short result list |
| B | `ORDER BY rank, rowid LIMIT ?` | Keep the configured mapping and make ties explicit |
| C | `ORDER BY bm25(fts_memories), rowid LIMIT ?` | A direct BM25 diagnostic under the default mapping |
| O | Replay each precomputed eligible keyword list on an immutable fixture | Estimate the time available by omitting this search entirely |

Check `EXPLAIN`, query plans, scoped result lists and complete responses. The plans
can locate the sort but do not count internal FTS5 evaluations. Include a nondefault
persistent rank weight. Reject an order that changes results, even on a single tied
boundary. Keep C diagnostic if it cannot preserve the configured rank. Prefer B if
both qualify unless C also saves at least 5% against B with unchanged semantics.
No candidate changes global document frequency or the privacy boundary.

## Workload

Benchmark engineers should use the committed [scoped corpus generator][fixture] with
its clock fixed at noon UTC on 2026-01-15. Preserve the 32-event revision groups,
forks, merges, corrections, quarantined entries, procedural exclusions and future
dates. Use only generated events, entered through the gate. Generate two development
databases with seed 35771, each with 4,096 owner events and 32 additional events for
a second owner. Split the first over 16 projects and the second over four. Set all
events in the original generation to the intended owner and author. Preserve IDs and
edges. Generate the extra group with distinct IDs and overlapping text.

Freeze each database once. Add eight common single terms, each present on half of
the owner's rows with repeated and tied frequencies. Freeze 16 queries per project
mix, comprising those eight terms, four target or revision terms, two unique terms
and two misses. Test one project among 16, one among four and all projects on the
16-project database. Use `top_k=8`, keyword depth 16 and fixed historical cutoffs.
Report global, in-scope and eligible hit counts. Compare query inputs, every ranked
ID, fields, reasons, abstentions and lineage outside timing. Use a separately
constructed eligibility oracle for every response. Hold out seed 80273 with 8,192
owner events and the same controls for an exact product revision only after success.

## Measurement and gates

Performance reviewers should run the following sequence on Linux CPython 3.12.3 and
SQLite 3.45.1. Record compile options and query plans. Use one pinned worker at a
time. Repeat development independently on CPUs 4 and 9. Report every failure.

1. Compare the three SQL orders on fixed restricted and all-project calls. Check
   equality before timing, including ties at depths 1, 8, 16 and 40. Verify the
   score values in a diagnostic projection only. Include a nondefault mapping
   and a database with a single project. Inspect plans for a temporary sort,
   project tests and the point where SQLite asks for the score. Preserve a
   simple same-table search with only owner and project filtering to show why
   omitting revision checks is unsafe. It cannot be a candidate.
2. Compare A to O over six paired blocks, alternating AO and OA. Freeze O's exact
   ordered lists from A on the same read-only snapshot and consume them in sequence,
   including misses. Validate inputs and exhaustion. If either restricted workload
   saves less than 20% in the median paired block, stop before any implementation.
   This optimistic control estimates how much time entire FTS calls account for.
   No cache or stored result may cross into the product.
3. If the screen passes, compare A to the compatible orders. Alternate AB and BA
   six times when only B survives. With two candidates use all six permutations
   in lexical order twice. Require a separate immutable comparison protocol and
   exact revision for any product trial. Do not inspect confirmation scores during
   selection. A speedup on standalone SQL cannot qualify a production change.

Each worker performs eight warmup calls per cell followed by four passes over the
16 queries. Use a fresh worker per arm and block, the same query sequence for both
and a warm page cache. Time the full gate only. Use median paired total saving
`1 − candidate / baseline` with a 10,000-draw 95% percentile interval over whole
matched blocks, seed 301. Use nearest-rank percentiles. Report pooled p50, p95 and
p99. Require 20% median paired savings, at least ten wins in 12 and a positive lower
endpoint on **each** restricted workload for a real change. This leaves room for
noise and justifies changing the standard FTS5 order. Veto more than 10% higher
median total or median block p95 on any cell, the common terms alone or the misses
alone. Do not select favorable cases, CPUs or alternative seeds.

Before promotion, test an independent SQLite build, indexing order, restart and
optimization, project plus personal reads, fusion and fact reservation, including
queries with multiple terms and global hits absent locally. No ordered evidence,
attribution, score, provenance, correction, recovery or access regression is
acceptable. A missed gate ends the product track.

## Resources and limits

Reproducers should allow 12 minutes per development run, one thread, 512 MiB RAM
and 160 MiB of temporary storage. Keep input generation, observation and scoring
local. There is no external inference, conversation corpus, chat message, user data
or provider charge. Synthetic timing cannot establish relevance or retrieval quality
on a public corpus.

[sqlite]: https://www.sqlite.org/fts5.html#sorting_by_auxiliary_function_results
[planner]: https://github.com/sqlite/sqlite/blob/version-3.45.1/ext/fts5/fts5_main.c#L622-L634
[ties]: https://www.sqlite.org/lang_select.html#orderby
[fixture]: ../../../tests/benchmarks/scoped_recall.py
