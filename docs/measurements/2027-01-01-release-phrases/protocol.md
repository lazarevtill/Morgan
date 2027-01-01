# Can an unchanged keyword client look up a bare Go release number?

Retrieval maintainers can use this experiment to decide whether Morgan needs a new
dotted-number rule. Test the existing keyword interface first. A client can request
ordered numeric phrases with and without Go's prefix, then check an exact version
field in the authorized results. The hypothesis is that this recovers more first hits
than a bare number and ties indexed equality for delivered evidence.

## Fixed input and query panels

Reviewers can reconstruct the identifiers from [the Go Authors' table][source] under
its [BSD three-clause license][license]. Read the 27,266-byte file as text only. Its
SHA-256 is `de066d85dd6a8e216e7b8884253ab1ab2db0fbed1de56db56101356f4612b612`.
Do not compile or redistribute the source. [The earlier trial][prior] asked which
release was current on a supplied branch and day, using a dedicated branch token.
Here each query supplies a single three-part version and seeks its source line.
The questions are generated from a previously studied table, not user questions.

Parse all 134 version rows. Exclude the two marked future and ten outside 1.9–1.17.
Ingest all 122 remaining releases in ascending (day, minor, patch) order into
each of two independent stores, one per text layout. Keep both rows for a same-day
tie. Retain the pinned source commit and one-based line as the evidence ID.
Use midnight UTC of the dated release and a common read date of 2022-04-07 UTC.
Do not add facts or index extra aliases. In the following examples the strings
are derived from the table. The second follows the [public Go spelling][history].

| Layout | Exact text of a sample row |
| --- | --- |
| Branch token from the earlier trial | `go1x17 1.17.8 2022-03-03` |
| Prefixed version | `go1.17.8 2022-03-03` |

Keep patch zero as a two-part version in the corpus. Query every positive patch in
numeric order within a branch, then the first patch above that branch's maximum.
A missing patch is absent at this snapshot even if Go published it later.

| Panel | Branches | Present per layout | Absent per layout |
| --- | --- | ---: | ---: |
| Development | 1.9 through 1.14 | 75 | 6 |
| Confirmation | 1.15 through 1.17 | 38 | 3 |

Freeze code and both input manifests before running development. Open confirmation
only if development quality and all correctness controls pass. The layouts reuse
the same labels and cannot be counted as independent replications.

[source]: https://raw.githubusercontent.com/golang/website/f68e91e4c93d31a0aaf99926b4897c77571e6e81/internal/history/release.go
[license]: https://go.googlesource.com/website/+/f68e91e4c93d31a0aaf99926b4897c77571e6e81/LICENSE
[history]: https://go.dev/doc/devel/release#go1.17
[prior]: https://github.com/lazarevtill/Morgan/pull/194

## Nine retrieval policies

Engineers should compare [unchanged Morgan][main] with direct SQLite controls on
the same scoped rows. Morgan's [compiler][compiler] strips user quotes and splits
at dots. Underscores stay inside one quoted string which [FTS5][phrase] searches
as an ordered phrase because [Unicode61][unicode] treats underscores and dots as
separators. These are tokenizer properties. They cannot guarantee literal punctuation.

| Arm | Query for 1.17.8 |
| --- | --- |
| Empty | Return nothing |
| Raw | `1.17.8` |
| Quoted | `"1.17.8"` |
| Numeric | `1_17_8` |
| Prefixed | `go1_17_8` |
| Dual, primary candidate | `1_17_8 go1_17_8` |
| Mixed | `1_17_8 go1_17_8 1.17.8` |
| FTS | Direct SQLite MATCH with `"1.17.8" OR "go1.17.8"` |
| SQL | Indexed equality on a separate version column |

Use one call per query, up to eight hits and one delivered evidence slot. The six
Morgan policies call `MemoryGate.recall` with a fixed owner, project and
`keyword_only=True`. No model, vector, reranker or prompt participates. Use the
same FTS5 tokenizer and rank for direct SQLite. SQL has an explicit structured key.
Both SQLite controls filter owner and project and return the evidence ID and
text. They do less validation than Morgan and need no revision logic on these rows.

Apply the same delivery check to all nine lists. Inspect each returned text for a
whitespace-delimited field equal to the supplied version or its concatenation with
the literal prefix `go`. Deliver the first passing hit. Otherwise return nothing.
Do not use the expected source ID, release day or layout to filter or rerank.
Measure ranks **before** this check. Retain the ordered hits and delivered IDs.

[main]: https://github.com/lazarevtill/Morgan/tree/d046439ec52519357627ae08ec51989b933b0056
[compiler]: https://github.com/lazarevtill/Morgan/blob/d046439ec52519357627ae08ec51989b933b0056/morgan_brain/memory/store/fts.py#L49
[phrase]: https://www.sqlite.org/fts5.html#fts5_phrases
[unicode]: https://www.sqlite.org/fts5.html#unicode61_tokenizer

## Quality and integrity decision

Reviewers should require an improvement of at least five percentage points in raw
Hit@1 for Dual over Raw on **each** layout, with a positive lower 95% bound.
This requires at least four extra first hits in development and two in confirmation.
For each panel resample the paired branches with replacement 10,000 times using
Python's `random.Random(301).choices`, retaining all positive queries within each
drawn branch. Compute the difference in pooled rates and take sorted indices
249 and 9749. Only three confirmation branches limit interpretation.

For positives report Hit@1, Recall@8, truncated MRR and binary nDCG@8 with a
single relevant source. Report how often absent queries returned raw hits.
Dual and SQL must deliver the correct source and exact text for every positive,
with zero false deliveries, every missing patch refused and no scope errors.
Require identical ranks and delivery after closing and reopening both stores.
In a separate local gate fixture verify that Dual rejects apparent matches across
spaces, hyphens, slashes and longer dotted fields. Test unrelated owner and project,
a correction that removes the version, the new version, and reopening.
Any integrity failure blocks acceptance. If Dual matches indexed delivery, reject
adding a core parser for this task. No result implies general version parsing,
semantic retrieval quality, answer accuracy or a client recommendation for prose.

## Cost and replication

Performance reviewers should measure latency separately from quality. On each
reopened layout after a full warm correctness pass, rotate the nine arms left by
one each of eight blocks. Rotate query order by block identically for all arms.
Measure elapsed nanoseconds including query preparation, retrieval and delivery
check. Exclude comparison with labels. Verify each result against the warm pass.
Keep all timings and report nearest-rank p50, p95 and p99. The Dual cost gate
requires a median of the eight paired block p95 ratios versus Raw of at most
1.10 per layout. A ten percent tolerance limits client overhead for a change
that introduces no extra request. A failure blocks a speed or low-overhead
recommendation regardless of quality. Record ingestion time including one
transaction per release in each store, closed database bytes and row counts.
The two direct controls share one SQLite database with both indexes.

Run serialized on logical CPU 4 and independently on CPU 9 of a Ryzen AI MAX+ 395
under Ubuntu WSL2. Use Python 3.12.3, SQLite 3.45.1, sqlite-vec 0.1.9, hash seed 0
and one numerical thread. Budget 512 MiB RAM, 50 MiB scratch and five minutes
per invocation. Use temporary stores, no external provider and no model download.
Require identical input hashes, rankings, deliveries and quality decisions.
Report both timing results. Treat these as repeated runs on one host.
