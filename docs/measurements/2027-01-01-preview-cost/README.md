# Team preview cost and research decisions

SDK maintainers can use this report to review [the proposed change][pr].
A portable preview can save a discovery read when a small root's direct sources
complete its graph. On two fresh confirmation runs this saved **31.80% to 32.18%**
on 5- and 17-record previews. The 72-case mix saved **11.28% to 12.82%**.
The gain depends on the workload. Short deep graphs can transfer substantially more
bytes and some control groups had worse pooled tails. No production change is in
this evidence branch.

## Decision log

Reviewers can follow the dependency graph from the [preceding wave][last] through
the failed approaches. A decision to accept a candidate for review does not merge it.

```mermaid
flowchart TD
  Base[Main 9226100f] --> F[Fact duration check]
  Base --> L[LUFY conversational control]
  Base --> P[Attribute preview verification]
  P --> K[Keep both verifiers]
  K --> B[Combine direct evidence and root]
  B --> E[Quoted record exceeds byte veto]
  E --> C[Measure full first record]
  C --> H[New development and confirmation]
  H --> R[SDK review]
```

| HYPOTHESIS | OWNER | BASELINE | CANDIDATE | DATASET | QUALITY DELTA | COST DELTA | SECURITY | INDEPENDENT REPRODUCTION | DECISION | EVIDENCE | NEXT STEP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A future end can precede the serialized start | Store | Main, caller precheck | [#206][duration] | 36 cases per panel plus 12 priority cases | Invalid refusals 0 to 24 of 24, caller 12 | No timing claim | Unchanged database on refusal | Both panels and priorities matched | ACCEPT for review | [Replay][facts] | Review legacy compatibility |
| A quarter of the previous turn's score helps find a reply | Retrieval | Strongest of ten controls | Quarter weight | 230 LUFY development questions | Hit@8 −4.84 pp vs equal weighting | Six fewer mean target bytes vs equal weighting | Participant and session isolation | Same rankings on both CPUs | REJECT | [#207][turns] | Leave confirmation unopened |
| Removing a second verification could save 25% | SDK | Full preview | Measure the second check | 56 synthetic previews per block | Checks unchanged | Only 2.26% and 2.22% of time | No bypass built | Eight pairs per CPU | REJECT | [Attribution](attribution.md) | Retain both verifiers |
| A small artifact envelope bounds a repeated root | SDK | A, separate discovery | B, combine direct read | 72 previews plus a quoted chain | Matched ordered previews | Quoted chain +6,146 bytes, +39.65% | Earlier cutoff | Timing replicated, byte veto reproduced | REJECT | [Initial timings](shallow-results.md), [quoted root](escaped-B.json) | Include JSON escaping and metadata |
| Size the entire root record before combining | SDK | A, same service | C, [#208][pr] | Two new 72-case splits and 48 boundary cases per split | Matched ordered previews | 31.80–32.18% less time on shallow confirmation | Both verifiers and final snapshot | 12/12 wins at both widths on both CPUs | ACCEPT for review | [Results](wire-results.md), [replay](replay.md) | Check real graph mix before extrapolating |

## Architecture and acceptance

Integrators can locate the change in the [existing memory architecture][architecture].
The SDK plans the reads. The service still owns the grant decision and the source
snapshot. A preview is untrusted evidence. Handing it to another audience or granting
execution authority requires a separate decision outside Morgan.

```mermaid
flowchart LR
  Caller[Preview or revalidation] --> SDK[SDK resolves root and links]
  SDK -->|Each request| Service[Service authenticates and checks space grant]
  Service --> Gate[MemoryGate in space snapshot]
  Gate --> Rows[Records and revision states]
  Rows -->|More sources needed| SDK
  Rows -->|One complete portable read| Export[Verify full observation]
  Export --> Project[Verify and select requested text]
  Project --> Local[Private context preview]
```

| Capability | Status in this comparison | Acceptance evidence and limit |
| --- | --- | --- |
| Space grant and scoped evidence route | Implemented and verified in fixtures | [Loopback](loopback.py.txt) denied a different space. The read fixture simulated withdrawal at each request. Space grants do not imply per-note grants. |
| Source order, labels, withheld text, digests | Implemented and verified in fixtures | [95 controls and local HTTP](checks-C.json) on measured C and its release head. The HTTP run used temporary synthetic keys. |
| Single final snapshot, correction and conflict | Implemented and verified in fixtures | [Changes between reads](bytes-holdout-C.json) reported final states. Both stale revalidations refused. Later corrections and withdrawal may fall after the earlier last read. |
| Combined direct read and size estimate | Experimental in [#208][pr] | [Fresh controls](wire-results.md) include 3,969 extra bytes on a deep chain, up to 35.60%. Metadata changes can exceed the estimate. |
| Deletion, recovery, full space revocation and restore | Implemented features, unverified here | See [prior limits][architecture]. Historical copies, snapshots and already delivered evidence have separate lifetimes. |
| Cross-request result cache or persisted conversation pairing | Proposed only | No durable adjacency relation or cache invalidation policy was added. |
| Identity administration, delivery and task execution | Out of scope | No new endpoint, workflow, model or disclosure decision. |

## Ranked follow-up

Maintainers should prioritize risks that affect adoption before adding more retrieval
signals. This ranking reflects the reproduced controls and the cost of acquiring evidence.

1. Check shallow prevalence, deep response bytes and tails on an authorized workload.
   The synthetic comparison uses one host. A fleet-wide estimate needs new evidence.
2. Measure keyword recall cost on ordinary and revision-rich histories. The conversation
   study's SQL scores and hydrated gate responses perform different work.
3. Evaluate simple turn pairing on an independent corpus covering both speakers.
   The LUFY role prior cannot justify a storage change.

[pr]: https://github.com/lazarevtill/Morgan/pull/208
[last]: https://github.com/lazarevtill/Morgan/blob/d250757bcf18f99222b8125575a87731c17353f0/docs/measurements/2027-01-01-fact-word-cost/README.md
[architecture]: ../2026-12-31-recall-cost/boundaries.md
[duration]: https://github.com/lazarevtill/Morgan/pull/206
[facts]: https://github.com/lazarevtill/Morgan/blob/40798caf789d2d86f295e7757392aaa3053d313e/docs/measurements/2027-01-01-finite-validity/README.md
[turns]: https://github.com/lazarevtill/Morgan/blob/41825138951d5e40529f36f9dd9bab97ee176fbd/docs/measurements/2027-01-01-conversation-turns/README.md
