# January 1, 2027 research decisions

Maintainers can use this ledger to choose what to review against [main `d046439e`][main].
Two proposals passed their registered checks. [#232][p232] flags a shortened replay and
[#234][p234] rejects contradictory strict completions. Both preserved earlier evidence
in the fixtures. The other studies support keeping the current implementation.

## Decision log

Reviewers can follow each evidence link to the frozen inputs, commands, measurements and
limits. **Accept** advances an exact proposal to review. Merge and deployment require
separate decisions. Counts apply per panel unless specified. Letters identify candidates
within a study. CPU 4 and CPU 9 share a host.

| Hypothesis | Owner | Baseline | Candidate | Dataset | Quality delta | Cost delta | Security | Independent reproduction | Decision | Evidence | Next step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Detect shortened replays | Import | Main | [#232][p232] `3a0f4ef3` | 288 turns per panel | 216 → 288 correct, 72 → 0 silent skips | 9 SQL statements per one-piece replay on both | No changes on 192 read-only outcomes, scoped suffix retained | Linux and Windows matched | Accept | [#235 import][import] | Review tail latency |
| Skip resolver setup | Storage | Full setup | S, benchmark only | 9,984 gate calls | Table digests and results matched | Keyword replay CPU −49.60%, fresh p95 +14.42%, correction p95 +11.47% | Parent and history checks passed | Arithmetic only | Reject | [#235 writes][writes] | Keep setup |
| Refuse conflicting messages | Provider | Main | [#234][p234] `93ed8b23` | 48 messages per panel | 32 → 48 correct, 16 → 0 invalid turns saved | Same 288 mock calls including 48 generations | Invalid turns left SQLite unchanged | Windows reproduced Linux receipts | Accept | [Strict panels](README.md#which-strict-answers-were-stored) | Review adapter |
| Reject duplicate names | Team SDK | Main | B `564e9989`, parse twice | 41 development records | 9 → 41 correct | Mean CPU +32.50% and +25.99% at 32 rows | Refused ambiguous replay | CPU 9 confirmed veto | Reject | [B](single-pass.md) | Compare C |
| Decode once | Team SDK | Main | C `f8b210cd` | Same 41 + 73 compatibility cases | 41 and 73 passed | Mean CPU +13.52% and +12.60% at 32 rows | Restart mismatch recurred | CPU 9 confirmed veto | Reject | [C](reuse.md) | Investigate cutoff |
| Reuse equal parent text | Team SDK | Main | D `742706bb` | Same cases, two allocation patterns | 41 and 73 passed | CPU 4 p95 +13.66%, +340 µs at 32 rows | Kept final authorized read | CPU 9 passed, veto did not repeat | Reject | [D](README.md#why-reject-all-three-readers) | Keep confirmation closed |
| Promote matching headings | Handbook | Morgan lexical | Group | Doc2Dial, 1,949 development replies | Complete coverage 1,520 → 1,502 | Delivered tokens −1.39% | Static public pages only | Same-host replay and separate arithmetic | Reject | [#233][dial] | Retain order |
| Match both version spellings | Retrieval | Raw keyword | Dual phrases plus field check | 122 Go releases, 38 positives per confirmation layout | Delivered 38 → 38 and 37 → 38 | Median paired p95 ratios 0.583–0.685 on confirmation | No foreign delivery or wrong version | CPU 9 matched all nine lists | Reject core change | [Go][go] | Use indexed equality for a catalog |

The [import record][import] preserves two earlier CPU rejections. The accepted version reused
one generation read in the same transaction. Elapsed p99 for resumption rose from 24.978 to
45.304 ms on CPU 4 and fell from 9.453 to 9.326 ms on CPU 9. The hosted suite passed.
Broader [WSL checks][wsl] recorded failures, including a future-dated selection on #232.
For D's single veto in 32 artifact checks, the paired 95% interval spanned −4.30% to +25.14%.
The rule used the point estimate. The artifact confirmation panel stayed unopened.

## Dependencies and ownership

Engineers integrating either proposal can trace which interfaces each check exercised.
The arrows show research dependencies. Reviewers can assess each proposal independently.

```mermaid
flowchart LR
    A[Main d046439e] --> I[Import through MemoryGate]
    I --> T[Shortened replay 232]
    I --> W[Writer setup screen]
    T --> IR[Import and write receipts 235]
    W --> IR
    A --> S[Strict adapter 234]
    S --> P[Combined tests with 192, 208 and 226]
    A --> B[Artifact reader B]
    B --> C[Reader C]
    C --> D[Reader D]
    C --> R[Restart observation]
    R --> F[Proposed fixed fixture times]
    A --> G[Go phrases]
    A --> H[Doc2Dial 233]
    A --> Q[Proposed chat interruption checks]
```

The [architecture map](../2026-12-31-recall-cost/boundaries.md) locates the gate and grants.
Import owns turn boundaries. Providers validate wire messages. The team service checks fresh
reads. Clients select evidence for private inspection and retain responsibility for sharing.

## Capability and integrity checks

Operators can use this matrix to distinguish observed behavior from open requirements.
Prior checks in the [scope matrix][scope] are dated separately and were not all repeated.

| Boundary | Status and scope | Evidence and gap |
| --- | --- | --- |
| Owner and project selection | Implemented and verified on fixtures | [Go][go] excluded a second owner and project. Prior checks cover personal, family and work. Family is a name with no special grants. |
| Team membership and source access | Implemented and verified for space grants | [Service](service.py.txt) refused an outsider and a write-only agent. A new reference to an inactive source returned 409. Per-source access lists remain proposed. |
| Revision, replay and provenance | Implemented with limits | Historical text, attribution and digests remained readable to authorized agents. A shortened import can pass silently on main. The proposed fix cannot see through a gap in piece IDs. |
| Revocation and restart | Implemented, restart discrepancy under investigation | Grant removal denied reads and replay. The [fixed-cutoff control](at-time.json) returned 401 for a revoked reader. See the [repeat failure](observer-replay.json). |
| Disclosure and derived evidence | Implemented, verification limited | Standalone previews verified their own bytes after delivery. A digest grants no authority. General cache, summary and graph invalidation remain unverified. |
| Ranking | Implemented, limited verification | This wave tested lexical retrieval. Earlier fixture checks cover scoped vector and fused reads. General multi-hop answer synthesis remains proposed. |
| Strict chat and typed handoffs | Experimental changes | Strict F passed. B through D stopped. Main still accepts the tested ambiguous records. |
| Rollback, deletion and restore | Implemented, unverified in combination here | A rejected turn preserved SQLite. Fault injection during restore and recovery across these proposals remain untested. Snapshots can retain erased text. |
| Identity administration, scheduling and onward disclosure | Out of scope | The operator assigns grants. The service enforces them. People authorize transfers. |

## What the public tasks establish

Benchmark designers can use the [Doc2Dial source and license][dialsrc] and
[Go table, license and split][gosrc] to repeat the two retrieval decisions.
Doc2Dial held the page fixed and allowed three chunks within 3,600 bytes. BM25 alone
covered 1,498 replies. Group covered six more multi-chunk replies than Morgan, losing 24
single-chunk replies. Against the strongest rival, Near, the primary gain was 2.38 points
(95% interval −4.76 to +9.52). Only 21 groups contributed against a minimum of 25.
Leave the 2,023 confirmation queries unscored.

In [Go][go], first hits rose from 22 and 6 to 38 in each confirmation layout. The literal
field check already recovered most positives from eight raw hits. All three absent patches
were withheld per layout. Indexed equality was faster on static rows and omitted revision
checks. The two layouts reuse questions from the same table.

The [comparison references][refs] cover RAG, Hindsight, Mem0, Graphiti and Letta. This wave
ran no external system, live model or private archive. It gives no comparative estimate for
generated answers, inference cost or production frequency of the synthetic conditions.

## Ranked follow-ups

Research leads can use these priorities to choose the next controlled experiment. Each
choice weighs reachable benefit against cost and the risk of changing successful calls.

1. **Check interrupted chat turns before generation.** [Chat][chat] captures the erasure
   generation before awaiting work. A forget during recall can invalidate the eventual write.
   Measure avoidable calls with local doubles. Preserve [atomic persistence][atomic], error
   behavior and explicit retries. In-flight calls may already have received the request.
2. **Isolate time in the restart fixture.** One of eight [repeat processes](observer-replay.json)
   saw a 2.481-second backward step, then three active rows became inactive. Only revision
   state and eligible leaf counts and IDs changed. The original failure lacks a clock trace.
   Compare fixed effective times with ordinary writes under controlled cutoffs. Keep live
   authorization and complete row comparisons.
3. **Measure direct recall before capping retries.** [Direct recall][recall] retries after a
   generation change during embedding. Even an [empty forget][erase] advances the counter.
   The [swap test][swap] requires a fresh vector on a same-width replacement and a named
   failure on width mismatch. A cap can interrupt otherwise successful calls. Record
   completions and calls together before proposing a policy.
4. **Revisit ranking with more independent groups.** Freeze a new task with enough examples
   requiring several passages. Keep BM25 and the strongest simple packing rule under equal
   evidence budgets. Dense and hybrid comparisons would need matched local model settings.

[main]: https://github.com/lazarevtill/Morgan/tree/d046439ec52519357627ae08ec51989b933b0056
[p232]: https://github.com/lazarevtill/Morgan/pull/232
[p234]: https://github.com/lazarevtill/Morgan/pull/234
[import]: https://github.com/lazarevtill/Morgan/blob/9ca6ffd113c75777210d1fdd910c80daef3afc43/docs/measurements/2027-01-01-import-replay/README.md
[wsl]: https://github.com/lazarevtill/Morgan/blob/9ca6ffd113c75777210d1fdd910c80daef3afc43/docs/measurements/2027-01-01-import-replay/local-checks.md
[writes]: https://github.com/lazarevtill/Morgan/blob/9ca6ffd113c75777210d1fdd910c80daef3afc43/docs/measurements/2027-01-01-write-parents/README.md
[dial]: https://github.com/lazarevtill/Morgan/blob/1f0ad614ad9d85967f1da1a2838e4be46debc92c/docs/measurements/2027-01-01-doc2dial/README.md
[dialsrc]: https://github.com/lazarevtill/Morgan/blob/1f0ad614ad9d85967f1da1a2838e4be46debc92c/docs/measurements/2027-01-01-doc2dial/protocol.md#task-and-licenses
[go]: ../2027-01-01-release-phrases/README.md
[gosrc]: ../2027-01-01-release-phrases/protocol.md#fixed-input-and-query-panels
[scope]: ../2026-12-31-recall-cost/boundaries.md#security-and-integrity-gates
[refs]: ../2026-12-31-recall-cost/boundaries.md#comparison-controls
[chat]: ../../../morgan_brain/app/chat.py
[atomic]: ../../decisions/atomic-chat-turns.md
[erase]: ../../decisions/0010-prepared-store-erasure-generation.md
[recall]: ../../../morgan_brain/memory/module.py
[swap]: ../../../tests/integration/test_reembed.py
