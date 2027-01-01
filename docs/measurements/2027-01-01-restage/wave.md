# Vector maintenance and evidence selection

Maintainers can use this ledger to review the three priorities from the [previous wave][prior].
Only the re-embedding repair cleared its gates. All decisions concern [main][base] as observed
on 1 January 2027. Acceptance means the proposed change merits review. Nothing was merged.

## Decisions and evidence

Reviewers can follow each result to its inputs, thresholds, commands and counterexamples.
Repeated processes on this host are checks of reproducibility. They do not enlarge the sample.

| Hypothesis | Owner | Baseline | Candidate | Dataset | Quality delta | Cost delta | Security | Independent reproduction | Decision | Evidence | Next step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Rebuild staging after erasure | Storage | Main | [83579f02][candidate] | 52 schedules each in English and Russian | 42 → 52 correct per panel, 11 → 12 model controls | Documents submitted 882 → 1,536 and 1,714 → 3,008 | Reopen, recovery and change of model checked | Two operators, three runs per arm and panel, same host | Accept | [Records and costs](README.md) | Review [#239][pr] |
| Remove default fields from vector metadata | Storage | Main | [fde1fde0][empty] | Two 512-row imports, 128 notes, two boundary files | Same ranked digests, changed direct reads | Long files 33,939,456 → 22,999,040 bytes | Separate field checks exposed the change | Same size counts on two CPUs | Reject | [Compatibility][storage] | Keep existing payloads |
| Serialize vector fields in compact UTF-8 | Storage | Main | [2409e781][compact] | Same five files | Same decoded fields and ranked digests | Long files −15.25%, English write time +11.97% and +6.57% | Reopen, erase, restore and rollback checked | Both operators saw timing vetoes, all timing ranges crossed zero | Reject | [Paired timings][storage] | Leave confirmation closed |
| Repeat query terms missing from the paper summary | Retrieval | Hybrid or standalone fusion | [Weighted words][ranker] | 653 QASPER requests, 517 scored | 260 → 241 complete sets, −3.68 points | 663.1 → 619.8 tokens per request | Separate known papers, source and project checks | Both runs agreed on all 14 methods | Reject | [Controls and interval][paper] | Leave test closed |

## What the repair protects

For adapter authors and operators, this is the proposed path through the existing
maintenance operation. Model requests remain outside the write lock. The gate's
owner and project checks on ordinary memory access are unchanged.

```mermaid
flowchart TD
    S[Verified snapshot] --> R[Read generation and active space together]
    R --> F[Opening fingerprint]
    F --> T[Stage vectors or retained IDs]
    T --> C[Check closing fingerprint]
    C --> L{Generation under swap lock}
    L -->|Unchanged and complete| A[Atomic index and space update]
    L -->|Unchanged but rows missing| T
    L -->|Changed| M{Same space and first interruption}
    M -->|Yes| D[Release lock and discard staging]
    D --> T
    M -->|No| X[Refuse and require explicit retry]
```

| Capability | Status | Verification boundary |
| --- | --- | --- |
| Single database, scoped evidence and rebuild | Implemented, verified on fixtures | The maintenance operation covers the database. Owners and projects are checked in [model controls](controls.md). |
| Same ID with new evidence after erasure | Proposed for main, verified on [#239][pr] | Compares packed vectors, scores, counts and retrieval after reopening. |
| Second interruption and model changes | Verified on the proposal for controlled schedules | [Cancellation, drift](repeat.md) and [opening switches](README.md#what-happens-during-the-opening-fingerprint) are follow-ups. First registration alone does not invalidate work. |
| Bounded duration during continuous inserts | Unverified | The last scan can restart staging after an append. There is no total time bound. |
| Compact vector storage and weighted questions | Experimental, rejected | No migration, change to stored text, default query change or new dependency. |
| User consent, external disclosure, task execution | Out of scope | Erasing active memory cannot recall a request already delivered. Snapshots retain their own copies. |

The [broader matrix][matrix] covers other interfaces. These runs cannot establish family
or team sharing policy, graph or export isolation, answer accuracy, live provider cost
or production interruption rates. No external inference, private archive or GPU was used.
The [comparison notes][comparisons] separate external system descriptions from head-to-head
measurements. Standalone keyword and fusion controls tied the corresponding Morgan methods
on delivered evidence.

## Integration snapshot

For maintainers coordinating open changes, [#239's Ubuntu job][job] recorded 2,933 passed,
seven skipped, two warnings and ten passing subtests. Codacy reported zero new issues and
Codex found no major issue on the candidate. CodeRabbit was rate-limited. The checks below
refer to a separate local combination of 49 proposed heads.

The [manifest](combined.json) extends the [previous 47 heads][build] with #238 and #239.
Both orders produced Git tree `ea1a113e3305e953284354e5502476fa45d8b98f`.
To reproduce it, use the linked build instructions with the manifest here, replacing
the path with `docs/measurements/2027-01-01-restage/combined.json`
and the expected count with 49. The local selection and four static checks are unchanged.
All **960 tests** passed in 164.63 seconds. Formatting covered 559 files, mypy covered
135 source files and Bandit found no issues.

The combined tree already contains the seven earlier receipts. Those and the four
additional control outputs matched exactly. To check the two panels, use this report's
[commands](README.md#replay-the-comparisons) with the combined checkout as B. Verify its
tree instead of its commit. Compare the parsed objects after verifying and removing only
the top-level `head` field. Both sets of 52 schedules matched. The combined run was local
and used a selected suite. It cannot certify a future merge.

## Next comparisons

Research maintainers can use the following order to prioritize independent trials.
Each one requires a new protocol before changing Morgan.

1. Measure repeated prefix scans while staging large rebuilds. Preserve batch order
   even when concurrent erasure allows SQLite to reuse row numbers. Keep the final
   complete check inside the transaction.
2. Measure finding the correct handbook page as well as its evidence. Separate
   previously evaluated pages and compare whole-page retrieval plus passage ranking
   with the same recipe over SQLite.
3. Test whether a cheap size lower bound avoids rendering history that cannot fit
   in strict mode. Count ordinary requests too. Keep exact byte and token checks.

[prior]: https://github.com/lazarevtill/Morgan/blob/375cd70160c4a646f37d4b6c757af04d8aedb3b7/docs/measurements/2027-01-01-turn-dispatch/wave.md
[base]: https://github.com/lazarevtill/Morgan/tree/d046439ec52519357627ae08ec51989b933b0056
[candidate]: https://github.com/lazarevtill/Morgan/commit/83579f02bea8a92e231df99f4bde61dfb7363764
[pr]: https://github.com/lazarevtill/Morgan/pull/239
[empty]: https://github.com/lazarevtill/Morgan/commit/fde1fde089f8152bd4bcdf07d38e53d5c24a9674
[compact]: https://github.com/lazarevtill/Morgan/commit/2409e781c5ab237b530a2353a1d504b04df3bc2e
[ranker]: https://github.com/lazarevtill/Morgan/commit/913e22a81ed122ace52a4cd8c4dcb185942f2458
[storage]: ../2027-01-01-vector-copies/README.md
[paper]: ../2027-01-01-paper-evidence/README.md
[matrix]: ../2026-12-31-recall-cost/boundaries.md#security-and-integrity-gates
[comparisons]: ../2026-12-31-recall-cost/boundaries.md#comparison-controls
[job]: https://github.com/lazarevtill/Morgan/actions/runs/53205324767/job/164761577351
[build]: https://github.com/lazarevtill/Morgan/blob/375cd70160c4a646f37d4b6c757af04d8aedb3b7/docs/measurements/2027-01-01-turn-dispatch/combined.md#rebuild-either-way
