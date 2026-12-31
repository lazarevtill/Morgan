# What explicit revisions buy and what recall costs

For engineers comparing Morgan with a smaller retrieval stack, this wave isolates two questions.
Does explicit history prevent stale results, and can we make those checks cheaper without
changing a single returned record? See the [capability and security matrix](boundaries.md),
[frozen gates](protocol.md) and [reproduction instructions](reproduce.md).
All production-code comparisons use main `7fba46a7cb65dfb284112edf94a7161494351449`.

## Results for maintainers

This ledger records the decision on each attempt, including failed replications. Read time
savings as a median over paired blocks. Negative values mean a slowdown.

| Hypothesis | Owner | Baseline | Candidate | Dataset | Quality delta | Cost delta | Security | Independent reproduction | Decision | Evidence | Next step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Explicit edges exclude stale hits | Benchmark | Scoped BM25 | BM25 with edges and Morgan | 32 synthetic queries | 10/16 → 0/16 contaminated exact queries | Untimed | ID parity, same scope | Byte-identical receipt | Accept control | [Counts](explicit.json) | Retain both baselines |
| A, expose project to index | Storage | Main | `95de13d` | 16 projects | Identical | 21.44% saved | Focused tests passed | 14.91% saved, dev −0.44% | Reject | [First](a-first.json), [repeat](independent-a.json) | Retain as ablation |
| B, reuse UTC constants | Storage | Main | `326b10e` | SciFact dev | Identical | 17.30% saved | Focused tests passed | Below bar on first run | Reject alone | [Public](b-first.json), [synthetic](b-synthetic.json) | Retain as ablation |
| C1, carry origin through SQL | Storage | Main and B | `2434e24` | Fresh development | Identical | 19.12% and 6.60% saved | Guard fixtures passed | Stopped at selection | Reject | [Main](c1-dev-control.json), [B](c1-dev-clock.json) | Test empty parent shortcut |
| C2, skip empty JSON | Storage | Main, B and C1 | `dc29cc2` | Fresh development | Identical | 23.07%, 7.20% and 3.78% saved | Malformed JSON still rejected | Stopped at selection | Reject | [Main](c2-dev-control.json), [B](c2-dev-clock.json), [C1](c2-dev-originflag.json) | Leave holdout sealed |
| E, combine A and B | Storage | Main, A and B | `48d31f3` | 4,096 events, eight projects | Identical | 7.57%, -5.79%, 0.32% saved | Focused tests passed | Stopped at selection | Reject | [Four arms](e-dev.json) | Keep main |

## How much evidence was current

Use this [explicit revision control](revision-control.md) to separate ranking from lifecycle
semantics. The 8,192-row synthetic history deliberately includes corrections. All three
arms shared the FTS5 index, terms, status, cutoff, owner, project and eight evidence slots.

| Workload | Scoped BM25 | BM25 with parent exclusion | Morgan keyword-only |
| --- | ---: | ---: | ---: |
| Exact probes containing stale evidence | 10/16 | 0/16 | 0/16 |
| Exact probes returning all live matches | 14/16 | 16/16 | 16/16 |
| Superseded IDs among exact results | 37/94 | 0/62 | 0/62 |
| Superseded IDs among broad results | 4/64 | 0/64 | 0/64 |
| Broad probes returning all live matches | 0/8 | 0/8 | 0/8 |
| False returns on lexical misses | 0/8 | 0/8 | 0/8 |

The two edge-aware paths tied on every ordered ID. The improvement comes from applying
explicit corrections before cutting the result list. Plain BM25 lost ten paired comparisons
on contamination and won none. Broad probes had 700 live matches combined, far beyond the
64 available slots. There is no evidence of better implicit correction detection, multi-hop
reasoning or answer quality. The [receipt](explicit.json) was independently regenerated at
`773b941c01ce932466cd8c1c2ae19f07ea7f0625` with the main package tree unchanged.
Both runs produced SHA-256 `d56bca4d426cee5823f6fa43fb4719ba9ab6f8504846288a1088357981765335`.
The fixture has procedural rows but no procedural child. Separate guard tests cover that edge.

## Cost on public documents

Use the [public receipt](b-first.json) to check the cost of the additional memory behavior.
The authors' SciFact dev set is a familiar workload. Of 300 claims, 188 had annotated
evidence and 158 passed the repository's fixed filter with all their evidence retained.
The index contained 4,401 of 5,183 abstracts. No data was shipped or sent to a model.

| Arm | Recall@10 | nDCG@10 | MRR@20 | All documents@10, multi | p50 / p95 / p99 ms |
| --- | ---: | ---: | ---: | ---: | --- |
| Empty retrieval | 0 | 0 | 0 | 0/10 | Untimed |
| Standalone SQLite BM25 | 0.9288 | 0.8221 | 0.7950 | 4/10 | 5.22 / 9.84 / 11.49 |
| Main keyword-only | 0.9288 | 0.8235 | 0.7965 | 4/10 | 33.97 / 51.43 / 65.56 |
| B keyword-only | 0.9288 | 0.8235 | 0.7965 | 4/10 | 26.99 / 42.43 / 51.99 |

B won 9/10 paired blocks. Its 17.30% median total saving (95% bootstrap 9.45–32.51%)
missed the 20% bar despite the larger p50 change. The secondary all-project synthetic saving
was 24.58%. Every Morgan ranking was unchanged. Standalone SQLite used a small stoplist,
unique terms and ID ties as in the [original study](../2026-12-scifact-keyword-retrieval.md).
It remains much faster on this workload. The small rank differences do not demonstrate
superiority. Median ingestion took 0.149 s for SQLite, 10.05 s on main and 9.71 s for B.
Their databases used 12,423,168, 30,412,800 and 30,412,800 bytes respectively. Median peak RSS
was about 111 MiB per joint process. These are descriptive costs on one host.

## Replication and stopping decisions

These details help reviewers avoid mistaking a better plan or a favorable first run for a
release decision. A used the existing family index for both owner and project. Seven paired
blocks each covered 32 queries per panel and arm, after eight warmups. The held-out interval
was 17.62–28.32% initially and 10.16–42.00% on independent repetition. Both runs won all
seven held-out pairs. Development saved 3.58% initially and lost 0.44% on repetition.
Neither a replicated 20% gain nor a replicated development win was established.

The [follow-up](follow-up.md) required each extra change to earn its place. C1 missed the
main threshold and won only 5/7 pairs against B. C2 beat main and B but won only 5/7
against C1, below the required six. Its incremental interval was −2.80–5.51%.
Neither advanced to the new holdout. A later [replay of the reproduction
commands](development-replay.json) rebuilt all five Git trees and ran both development
comparisons again. C1 saved 21.71% versus main and 8.63% versus B on replay, enough to
pass that time. C2 saved 29.05% versus main, 15.50% versus B and just 0.02% versus C1.
This was a documentation check after selection. It cannot replace the original runs.

We also rejected skipping FTS replacement because
orphan rows can survive, and deferred correlated per-match eligibility because it could
skip malformed scoped history and rescan long revision families for every match.
The [four-arm comparison](factorial.md) used fresh IDs, varied dates and UTC offsets.
The union won 6/8 blocks against main, 3/8 against A and 4/8 against B. All three
intervals included zero. The p95 loss against A was 26.38%. Development stopped there.
No serving behavior changes in this research record.

A review found the original timing check used median paired savings for the secondary
total limit. The [protocol](protocol.md) instead compares each arm's median block total.
We rescored the archived blocks without new timing runs. The worst candidate-to-main
secondary total ratios were 0.953 on the first A run, 1.031 on independent A and 0.896
on synthetic B, all below 1.10. No decision changed. The original receipts retain their
original runner digests and pass flags. The
[regressions](../../../tests/unit/test_recall_cost_guards.py) cover diverging medians,
the inclusive 10% limit and disabled assertions.

The independent reviewer ran 194 focused cases for A and 197 for B, covering scope, revision,
erasure, restart, grants and recovery. Those focused batches excluded a real loopback hybrid
service test and a page-budget test. The [matrix](boundaries.md) identifies remaining gaps.
Timings are elapsed durations from monotonic timers on one shared host. Reproduction is a new
run by a different engineer on that host. Hash vectors exercise wiring. No live inference,
semantic comparison, new permissions, deployment or claim of general utility was attempted.
