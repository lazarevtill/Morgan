# Replay published Go releases through dated fact lookup

Maintainers can test whether Morgan returns the same dated release and source as a
branch-and-date SQL query. This is an interoperability check on structured histories.
The Python gate on `98c49391e0e689aca86d11352760b2f4be01a54f` already implements
valid-time reads. No natural-language extraction, answer model or new ranker is involved.

## Public inputs and labels

Reviewers can obtain the [Go Authors' release table][source] under the [BSD license][license].
Read literal dates and numeric versions as text only. Do not compile, import or execute
the source. Use the 27,266-byte file from the 7 April 2022 snapshot at
`f68e91e4c93d31a0aaf99926b4897c77571e6e81`, Git blob
`e36dbcf3833313b066258a3ba6a1d1d6da10749b`, SHA-256
`de066d85dd6a8e216e7b8884253ab1ab2db0fbed1de56db56101356f4612b612`.

[source]: https://raw.githubusercontent.com/golang/website/f68e91e4c93d31a0aaf99926b4897c77571e6e81/internal/history/release.go
[license]: https://go.googlesource.com/website/+/f68e91e4c93d31a0aaf99926b4897c77571e6e81/LICENSE

A researcher transcribed five day-level questions per branch from the
[rendered history](https://go.dev/doc/devel/release) before loading any facts.
The labels and table come from the same project. The 45-row CSV has SHA-256
`e2835e8eae458c6c8b2ab0f8f74db9c4cb859bfcd75f8a8452bd0aa189296ca1`.
Use disjoint branches. Release days may overlap between branches.

| Split | Branches | Cases | CSV SHA-256 |
| --- | --- | ---: | --- |
| Development | 1.9 to 1.14 | 30 | `49497d0fbe5c9de05192d2be233c5b32c156ebef64b3dc2e56fd2155cead7a82` |
| Confirmation | 1.15 to 1.17 | 15 | `c6db1621f4c93bec3594b940f4f0d36c8f6b103822d66c3803bbea1db5e0ac6e` |

Exclude and count the two rows marked future and rows outside the split. Branches before
1.9 lack complete patch histories here. Use every other matching row through 7 April 2022.
Preserve both source events on same-branch same-day ties. Only the highest numeric patch
defines that day's fact. Version zero is written as 1.N. Simulate day starts at midnight UTC,
with queries at day's end. These conventions carry no information about intraday order.

## Matched lookups

Engineers should build both databases from the same scoped observations. Give each event
an ID derived from its pinned source line and a short text containing an unambiguous branch
token, version and date. Insert chronologically. Set both recording time and validity start
to the simulated release day. Store one inferred fact per branch and day with a single
tool-observed support. Preserve the branch as subject and one predicate across the replay.

Use at most one answer with one exact source, or abstain. Evaluate these arms.

- Always abstain with no memory. Select the latest release ignoring the cutoff for a
  second control.
- Search SQLite FTS5 by the branch token after applying the same scope, branch and date.
  Rank by BM25 then stable source ID. Also try date and numeric patch descending on matches.
- Use an indexed SQL query on scope, branch and date with the same chronological tie rule.
- Use scoped `MemoryGate.current_facts` at the same instant and `evidence` for the returned
  fact and its source at that cutoff. Check support state, text, identity, scope and
  half-open validity against the next distinct release day.

Derive expected version directly from the hand labels. Resolve the expected event using
that version. Check source and date independently of the returned row. Repeat all reads
after closing and reopening the files. Report exact versions, sourced results, abstentions,
stale and future returns, per-branch paired differences and every failure. Describe uncertainty
using 10,000 paired resamples of whole branches with seed 301 and sorted indices 249 and
9749. The three confirmation branches cannot support a general claim.

## Cost and decision rules

Reviewers should require 100% matching versions, source IDs and abstentions from indexed
SQL and Morgan before and after restart, with correct intervals and zero scope errors.
Stop on development failure. Run confirmation only after independent development replay.
Any mismatch blocks acceptance. A tie supports parity on this task. Separately exercise
synthetic source withdrawal by revision, an unrelated owner and another project.
Require no stale fallback or foreign records after the boundary and after restart.
Keep these controls out of the public score.

Use Python 3.12.3, SQLite 3.45.1 and sqlite-vec 0.1.9 on Ubuntu WSL2, Ryzen AI Max+ 395.
Pin CPU 4 for the first run and CPU 9 for an independent repeat, one job at a time.
Use hash seed 0, one numerical thread, no embeddings, no models, 256 MiB RAM, 20 MiB disk
and five minutes per run. Freeze code before scoring. For Morgan and indexed SQL report
ingestion time, closed file bytes, eight warm paired blocks alternating order, query
p50, p95 and p99 including source retrieval, and three separate traced Python peaks.
Count source lookup consistently. Report scope, indexing and validation differences.
Resource figures describe the cost of each path and have no acceptance threshold.
