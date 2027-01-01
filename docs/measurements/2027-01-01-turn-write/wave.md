# Fact integrity, retrieval and evidence costs

Maintainers can use this continuation of the [previous ledger][prior] to review four
runtime proposals. Fact matching, interval validation, preview reads and handbook
loading each earned review on a specific workload. **Accept for review** records a
research decision. See [integration checks](integration.md) for the separate evidence
on combined revisions. The [capability matrix][scope] describes the underlying system.

## Decisions

Reviewers can follow the numbered links to the proposals and the named links to pinned
reports with protocols, receipts and replay instructions. The common code baseline was
`9226100f5596468749b3f58f12690eca59c704ae`. CPU 4 and CPU 9 were separate executions
on one machine. Percent savings refer to paired timings unless marked as estimates.

| HYPOTHESIS | OWNER | BASELINE | CANDIDATE | DATASET | QUALITY DELTA | COST DELTA | SECURITY | INDEPENDENT REPRODUCTION | DECISION | EVIDENCE | NEXT STEP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Break ties by exact words | Retrieval | SQLite BM25 | Optimistic stable order | 965 FreebaseQA dev questions | At most −0.01426 nDCG@8 | Eight slots | One isolated project | Identical receipt | REJECT | [#203][203] [Flat ranking][flat] | Compare field-aware controls |
| Prefer subject words within ties | Retrieval | Whole subject then BM25 | Optimistic stable order | Same 965 | At most −0.05370 nDCG@8 | Eight slots | Public rows only | Both orders matched | REJECT | [Subject ranking][subject] | Leave evaluation unscored |
| Compare prefixes directly | Memory | Sort word pairs | Direct checks | 1,024 synthetic facts | Identical ordered results | 41.36% saved | Scoped lifecycle matched | 42.48% saved | DEFER | [#205][205] [Controls][words] | Retain simpler comparator |
| Group terms by prefix | Memory | Sorted pairs | Group once per query | Same facts and dense identifiers | Scores matched | 54.44% saved, dense stem 30.80% slower | Lifecycle matched | Stem 30.70% slower | REJECT | [Collision veto][words] | Stop checking matched terms |
| Stop after every term matches | Memory | Sorted pairs and direct checks | Group and stop | 48 synthetic and 48 fresh public queries | Ordered results matched | 51.03% and 49.80% saved vs sorting | Scope, erasure and reopen checked | 53.67% and 50.20% saved | ACCEPT for review | [#204][204] [Confirmation][words] | Check small-scope tails |
| Validate end time before writing | SDK | No check | Compare at caller | 36 synthetic cases | Refused 12 of 24 invalid windows | One comparison | 12 false successor links remained | State digests matched | REJECT | [#206][206] [Histories][validity] | Use the resolved start |
| Validate end under the write lock | Fact store | Caller check | Store check | Same cases | Refused 24 of 24 invalid, retained 12 valid | No extra query | Refusals preserved database | Linux and Windows confirmed | ACCEPT for review | [#206][206] [Validity][validity] | Keep cancellation separate |
| Add 25% of the preceding turn's score | Retrieval | Equal sum and concatenation | Quarter weight | 230 LUFY questions, 8 participants | Hit@8 −4.84 pp vs sum | Six fewer mean target bytes | Session cutoffs and isolated histories | All 11 rankings matched | REJECT | [#207][207] [Turns][turns] | Test both speakers elsewhere |
| Save 25% by skipping a check | SDK | Two verifications | Measure second check | 56 previews per block | Checks unchanged | 2.26% share | No bypass | 2.22% share | REJECT | [#209][209] [Attribution][preview] | Keep both checks |
| Limit repeated text by envelope size | SDK | Separate discovery | Combine reads on short roots | 72 cases plus quoted chain | Same ordered previews | Chain +6,146 bytes, +39.65% | Earlier observation | Byte veto reproduced | REJECT | [Escaping][preview] | Count full record |
| Limit the serialized record | SDK | Separate discovery | Combine eligible reads | 72 confirmation cases | Matched previews | 31.80–32.18% saved at 5 and 17 records, 11.28–12.82% overall | Final authorized snapshot, earlier cutoff | 12/12 wins per shallow width on each CPU | ACCEPT for review | [#208][208] [Controls][preview] | Check graph mix and tails |
| Register clock once per connection | Storage | Per resolver | Register once | Synthetic 64 and 512 rows | Identical responses | 19.28% saved vs 20% target | Scope matched | 16.20% saved | REJECT | [#210][210] [Clock][clock] | Keep current binding |
| Convert intervals by integer arithmetic | Storage | Original and fixed constants | Direct microseconds | Synthetic 512 and 4,096 rows | Identical responses | 17.13% saved vs original, 1.56% slower vs constants | Eligibility matched | 18.85% and 2.10% saved | REJECT | [Clock][clock] | Keep interval division |
| Match exact Han names on a miss | Handbook | Morgan and pair BM25 | Literal substring | 253 DRCD titles, 3,499 questions | Title Hit@8 +25.69 pp vs Morgan, −28.85 vs BM25, no question gain | Per-arm cost unmeasured | Offline citation checks | Same receipt | REJECT | [#211][211] [Names][han] | Use explicit headings |
| Scan for half the query pairs | Handbook | 10 ms extra p95 budget | Direct scan | 4,096 synthetic sections | 768 ordered checks, relevance unscored | Up to 33.94 ms p95 | Synthetic only | Same four cells failed | REJECT | [Scan][han] | Leave confirmation sealed |
| Group all literal Git paths | Loader | Per file | Groups of 32 | 64 files and directory controls | Changed first error | 44.88% less startup time on one CPU | Both refused | Reviewer found mismatch, timing stopped | REJECT | [#212][212] [#213][213] [Refusals][load] | Separate nested paths |
| Group ordinary paths only | Loader | Per file | Single listings for sources with Markdown directories | 256 files across 3 sources | Chunks and citations matched | 518 to 271 Git calls, 45.92–46.38% saved | Failed reload and revocation checked | 45.59–45.97% saved | ACCEPT for review | [#212][212] [#213][213] [Load][load] | Check cold storage |
| Share the absent-ID check | Persistence | Two empty replacements | Isolated SQL probe | 4,096 synthetic events | State digests matched | Estimated 18.56–19.44% vs 25% target | No delete skipped | Estimated 20.01–20.08% | REJECT | [Turn writes](README.md) | Keep ordered replacement |

## Dependencies and limits

Engineers can trace which failures prompted a new design or comparison. The diagram
shows research dependencies. The four proposed runtime changes can be reviewed separately.

```mermaid
flowchart LR
  F[Fact ranking] --> P[Prefix cost] --> C[Collision veto] --> D[Early exit]
  V[Caller check] --> W[Validate under lock]
  T[Preview verification] --> Q[Quoted root veto] --> R[Record limit]
  H[Han names] --> S[Selective scan]
  G[Grouped listings] --> N[Directory control] --> L[Revised loader]
```

Faster matching preserved the same rankings. It left the measured relevance gap intact.
The validity check covers new assertions and leaves old data untouched. Space grants
govern each evidence read. A correction after the final read can miss the preview, and
a short deep chain still added up to 3,969 bytes. On one large-root control, pooled p95
rose 11.97% despite passing the registered median block p95 check. Loader timings used
warm caches. The turn-write screen tested new IDs only. It skipped no writes and
established no guarantees for orphan entries, rollback, contention or restore.

## Ranked follow-ups

Research engineers should start with a cheap test that could rule out each proposed change.

1. **Bare identifiers.** [Current search][keys] counts exact mentions. Measure how often
   the declaring document loses to a cross-reference. Compare unchanged ranking with
   heading and declaration priority. Include superseded decisions, missing identifiers
   and identical IDs in unrelated spaces. Stop on a scope or historical error.
2. **Real passages.** Freeze a licensed second collection with independent labels,
   held-out topics and missing-source questions. Score citation retrieval and abstention
   together. Pair BM25 found 3,468 of 3,499 annotated DRCD passages but returned results
   for all 64 synthetic absent names. Measure added index memory before service work.
3. **Broader comparisons.** Defer dense, graph and external comparisons until corpus,
   access boundaries, evidence budgets and costs can be matched. These tests establish
   no advantage in generated answers, live traffic or cross-provider use.

[prior]: https://github.com/lazarevtill/Morgan/blob/8b867cdcc733e386f52f1ce27e914e1a5bf7dfc6/docs/measurements/2027-01-01-recall-attribution/wave.md
[scope]: ../2026-12-31-recall-cost/boundaries.md
[keys]: https://github.com/lazarevtill/Morgan/blob/9226100f5596468749b3f58f12690eca59c704ae/morgan_brain/team_handbook.py#L277-L279
[flat]: https://github.com/lazarevtill/Morgan/blob/742eedb2b13a5c6316038af71a78d87a8b8169f0/docs/measurements/2027-01-01-fact-ranking/README.md
[subject]: https://github.com/lazarevtill/Morgan/blob/742eedb2b13a5c6316038af71a78d87a8b8169f0/docs/measurements/2027-01-01-fact-ranking/subject.md
[words]: https://github.com/lazarevtill/Morgan/blob/d250757bcf18f99222b8125575a87731c17353f0/docs/measurements/2027-01-01-fact-word-cost/README.md
[validity]: https://github.com/lazarevtill/Morgan/blob/40798caf789d2d86f295e7757392aaa3053d313e/docs/measurements/2027-01-01-finite-validity/README.md
[turns]: https://github.com/lazarevtill/Morgan/blob/41825138951d5e40529f36f9dd9bab97ee176fbd/docs/measurements/2027-01-01-conversation-turns/README.md
[preview]: https://github.com/lazarevtill/Morgan/blob/8d782dd2e679ebc0b42da8c38c516456c38e1053/docs/measurements/2027-01-01-preview-cost/README.md
[clock]: https://github.com/lazarevtill/Morgan/blob/e79bf78e0f9a78577ffb4a5cb51dd79fd8d21ced/docs/measurements/2027-01-01-recall-clock/README.md
[han]: https://github.com/lazarevtill/Morgan/blob/b36086dc18627fd826346d3433afd7b2a2c63ae4/docs/measurements/2027-01-01-han-lookup/README.md
[load]: https://github.com/lazarevtill/Morgan/blob/96e4429fe5a0cbf8ee42ff7ec59e77ad4cfb2834/docs/measurements/2027-01-01-handbook-load/README.md
[203]: https://github.com/lazarevtill/Morgan/pull/203
[204]: https://github.com/lazarevtill/Morgan/pull/204
[205]: https://github.com/lazarevtill/Morgan/pull/205
[206]: https://github.com/lazarevtill/Morgan/pull/206
[207]: https://github.com/lazarevtill/Morgan/pull/207
[208]: https://github.com/lazarevtill/Morgan/pull/208
[209]: https://github.com/lazarevtill/Morgan/pull/209
[210]: https://github.com/lazarevtill/Morgan/pull/210
[211]: https://github.com/lazarevtill/Morgan/pull/211
[212]: https://github.com/lazarevtill/Morgan/pull/212
[213]: https://github.com/lazarevtill/Morgan/pull/213
