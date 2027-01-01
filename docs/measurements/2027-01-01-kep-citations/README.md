# Finding a cited paragraph in Kubernetes proposals

Handbook maintainers can use these two development studies to decide whether to reorder
results or change how clients select a passage. **Reject both proposals.** Preserving literal
ID priority left too few correct passages eligible for first place. Choosing the earliest
matching section improved recovery from 38 to 51 of 52, but lost a previously correct citation.
The client protocol required keeping every success. No runtime or client change advanced.

## Why reordering failed

Retrieval engineers can use the [first comparison](results.json) to separate finding a
paragraph somewhere in the results from being able to put it first. Each request supplied
a proposal ID and a section fragment. One returned passage had to match the pinned file,
commit and text and cover the entire labelled paragraph.

With `KEP-N #fragment`, the answer appeared in the first 20 for 42/52 proposals
(80.77% recall, MRR@20 0.2726, nDCG@20 0.3960). Morgan gives priority to passages with
the most literal ID matches. Among 34 queries with literal matches, zero targets were in
that leading group. Among the 18 with none, 16 targets were in the first 20.

Even a perfect choice within that group could therefore recover only 16/52 in the first
20, or 18/52 over the entire ranking. The strongest existing client removed `KEP-` and
took the first result matching the numeric directory and heading. Of that client's 38 hits,
an ideal reranker of the first 20 could keep 14 and recover two others. The difference was
**−42.31 percentage points** (95% interval −57.69 to −26.92). The [ranking protocol](protocol.md)
required at least five points of improvement and a positive lower bound.

## Why the client also failed

Client authors can inspect [the selector](selector.py.txt) to see how it chooses among
multiple passages under one heading. All 52 numeric responses contained the target within
20 results. The selector checked source, commit, proposal number and heading, required
one matching path and picked the lowest starting line visible in that response.

This recovered all 14 earlier misses and kept 37 of 38 earlier hits. The gain was **25.00
percentage points** (95% interval 11.54 to 36.54). Both studies used 10,000 paired bootstrap
draws over proposals with seed 3022, reselecting the best of four earlier service strategies
in each draw. The [client study](client.md) used the same gain thresholds and also required
retaining every correct numeric citation. Its design drew on the original development errors.

KEP-961 explains the rejection. Its [opening passage][opening] at lines 39–51 includes an
introduction and a numbered list. The [first qualifying prose paragraph][target] occupies
lines 65–68. The numeric query ranked the passage covering lines 63–69 second and the
opening seventeenth. Choosing the lowest line discarded the correct citation. A simpler
check for an opening Markdown heading tied at 51 and missed the same target.

## Results and costs

Operators can compare total bytes across 52 questions within each access method. Each service
strategy made one request per question. Bytes count compact UTF-8 JSON including discarded
hits. Clients selecting a heading examined up to 20 hits. The first-result controls requested
one. The local controls require the pinned corpus. Their byte counts use different boundaries.

| Access | Selection | Hits | Wrong | Empty | Bytes |
| --- | --- | ---: | ---: | ---: | ---: |
| None | Empty context | 0 | 0 | 52 | 0 |
| Service | Original ID, first result | 6 | 46 | 0 | 54,435 |
| Service | Numeric ID, first result | 13 | 39 | 0 | 51,386 |
| Service | Original ID, first matching heading | 36 | 12 | 4 | 786,747 |
| Service | Numeric ID, first matching heading | 38 | 14 | 0 | 465,423 |
| Service | Original ID, earliest visible line | 42 | 6 | 4 | 786,747 |
| Service | Numeric ID, earliest visible line | 51 | 1 | 0 | 465,423 |
| Service | Numeric ID, opening heading | 51 | 1 | 0 | 465,423 |
| Service | Numeric ID, SQLite sorts response | 51 | 1 | 0 | 465,423 |
| Local | Pinned file, first section in file order | 51 | 1 | 0 | 1,262,901 |
| Local | SQLite number and heading index | 51 | 1 | 0 | 52,098 |
| Local | SQLite FTS5, earliest visible line | 51 | 1 | 0 | 466,494 |

Sorting the same response in SQLite reproduced the selector exactly. The selector abstained
on all 52 absent numbers and 52 absent headings. Synthetic checks covered incorrect sources
and commits, ambiguous paths and missing openings. A partial response cannot establish
uniqueness across the tree. The direct control hardcoded abstention on absent prompts.

The direct control selected the first matching Morgan chunk in file order and charged raw
file bytes. The [SQLite index](sql.py.txt) counted its single selected payload. FTS5 ranked
the quoted number OR fragment by BM25 and counted up to 20 payloads. The index occupied
266,240 bytes and took 4.54 / 3.51 ms to build on CPUs 4 / 9. FTS5 added 2,351,104 bytes
and took 23.20 / 21.48 ms. These timings cover index construction alone.

## Corpus and verification

Reproducers can use the [replay guide](replay.md) and [wave ledger](wave.md) to check
the decisions on Morgan `d046439ec52519357627ae08ec51989b933b0056`. We inventoried
[Apache-2.0 Kubernetes proposals][source] from apps and scheduling. Before scoring, the
inventory admitted regular Git mode `100755` for the reserved KEP-3515 entry. The examined
KEP-3022 and all 87 reserved paths stayed unloaded. We fetched 108 development blobs
(1,490,773 bytes). KEP-3850 and KEP-3329 exceeded the 64 KiB handbook limit.

The [manifest](manifest.json) contains 2,620 indexed chunks and one label per admitted
proposal, 49 Motivation and three Summary. No paragraph crossed a chunk boundary. A manual
check of every twelfth admitted entry starting at the first (548, 2249, 1819, 1258, 964)
confirmed the links, headings, lines and paragraph digests.

The main and independent runs shared a Ryzen AI Max+ 395 under WSL2 with CPython 3.12.3,
Pydantic 2.14.4, SQLite 3.45.1 and Git 2.43. The [first results](files.sha256) matched byte
for byte. The [client receipts](client.sha256) on [CPU 4](client-4.json) and [CPU 9](client-9.json)
differed only in the two build durations. Neither study measured general question answering,
live permissions or performance on unseen proposals.

[source]: https://github.com/kubernetes/enhancements/tree/fd4dc6c74202fecb24a11a4121566b2b0e2123f9/keps
[opening]: https://github.com/kubernetes/enhancements/blob/fd4dc6c74202fecb24a11a4121566b2b0e2123f9/keps/sig-apps/961-maxunavailable-for-statefulset/README.md?plain=1#L39-L51
[target]: https://github.com/kubernetes/enhancements/blob/fd4dc6c74202fecb24a11a4121566b2b0e2123f9/keps/sig-apps/961-maxunavailable-for-statefulset/README.md?plain=1#L65-L68
