# Measurements and evidence

Use this index to find a result and its limits. Each report applies to its recorded revision,
environment and dataset. A later successful run does not erase an earlier failure.
Synthetic storage checks, live-model quality and deployed-user acceptance are separate evidence.

The [January 1 trade-off review](2027-01-01-evidence-tradeoffs/README.md) links the rejected
page ranking, history packing and rebuild proposals and the unresolved SQLite integrity check.

## Reliability and dependencies

| Record | What it establishes | Important limit |
| --- | --- | --- |
| [Recording times, canonical spellings and a 53-PR replay](2027-01-02-recording-and-spelling/README.md) | Historical timestamp coverage, Unicode name lookup and two integration orders. | Effective time differs from knowledge time. SQLite ranked more names first. The replay resolves one import conflict. |
| [November reliability recheck](2026-11-reliability-recheck.md) | Reproduced defects, regression fixes, full CI and synthetic/live-provider checks for PR #129. | No independent consumer acceptance, physical delivery or production deployment. |
| [Shorter import replays](2027-01-01-import-replay/README.md) | All 72 silent skips per panel became explicit conflicts. Original evidence remained searchable. | Synthetic imports. Resumption tail latency rose on one CPU. |
| [Write resolver setup](2027-01-01-write-parents/README.md) | Skipping setup saved 34 µs per replay and failed two p95 checks. Keep the existing path. | Eight synthetic blocks on one logical CPU. |
| [November dependency audit](2026-11-dependency-audit.md) | Compatible dependency/tool updates, tested graphs and scan applicability. | Residual OS/tooling findings remain; results are dated. |
| [Codacy backlog audit](2026-12-codacy-backlog-audit.md) | Every issue open on `main` after #134, what was fixed and which findings are kept on purpose. | A local scan; an issue count is not a demonstrated vulnerability. |
| [Re-embedding across erasure](2027-01-01-restage/README.md) | Correct results rose from 42 to 52 per panel. A [decision log](2027-01-01-restage/wave.md) covers the three experiments. | Synthetic interleavings. An erasure can require a second pass. |
| [Two vector storage alternatives](2027-01-01-vector-copies/README.md) | Compact UTF-8 saved 15.25% on two long files but failed write timing checks. | One host. Dropping fields changed the reader contract. |
| [Advisory inventory](2026-11-dependency-findings.json) | Sanitized advisory identifiers and package matches supporting that audit. | A scanner match is not proof of a reachable exploit. |

The reliability report links public CI runs. Some detailed logs and private historical-secret
triage were retained in the owner's workspace rather than committed. Public summaries do not
make those private artifacts available to a fresh clone.

## Memory, retrieval and readers

| Record | Scope and result |
| --- | --- |
| [Grouping handbook citations on Doc2Dial](2027-01-01-doc2dial/README.md) | Promoting the first heading recovered six more multi-chunk replies and lost 24 single-chunk replies. Only 21 groups qualified in 1,949 development cases. |
| [Recall cost and explicit revision controls](2026-12-31-recall-cost/README.md) | Independent replication and rejection decisions for scoped eligibility. Explicit edges tied simple parent exclusion on a synthetic control. |
| [Which recall work can be reused?](2027-01-01-recall-attribution/README.md) | Three synthetic comparisons. Bounded reuse saved over 20% overall but slowed misses by over 11% on both CPUs. Includes the [decision log](2027-01-01-recall-attribution/wave.md). |
| [Git handbook retrieval comparison](2026-12-team-handbook-retrieval.md) | Synthetic BM25 and hybrid comparison with two pinned local models; includes per-query misses and false returns. |
| [Hybrid retrieval on QuAC](2027-01-01-quac-hybrid/README.md) | At two windows Morgan recovered 92 more complete spans than its lexical reader and 11 fewer than SQLite plus uncut cosine. Both history rules failed development. |
| [Public ArguAna handbook ranking](2026-12-team-handbook-public-arguana.md) | Controlled comparison on 96 real labelled queries and 496 candidates; not a leaderboard or production holdout. |
| [Chinese handbook name lookup](2027-01-01-han-lookup/README.md) | Nine methods on 253 titles and 3,499 questions. Explicit headings helped names. A direct pair scan exceeded its 10 ms budget. |
| [Full public handbook retrieval corpora](2026-12-team-handbook-full-corpora.md) | Full public ArguAna and FiQA corpora; offline ranking, not a service-cap expansion. |
| [Direct decision ID lookup](2027-01-01-decision-lookup/README.md) | A client matched the proposed ordering on 57 public files. The 4.35-point gain missed the five-point threshold. |
| [Team shared-memory acceptance](2026-12-team-shared-memory-acceptance.md) | Scoped context switches, declared lineage, concurrent replay and corrections after restart. |
| [Which handbook decision comes first?](2027-01-01-decision-succession/README.md) | Four revisions on branching policies, named references and pinned service controls. Includes two rejected revisions. |
| [One snapshot for team evidence](2026-12-31-team-evidence/README.md) | The authenticated local route saved 31.94% in the independent repeat on held-out batches of one or four IDs. Includes concurrent commit visibility and host clock limits. |
| [Preview discovery and response bytes](2027-01-01-preview-cost/README.md) | Portable previews saved 31.80–32.18% on shallow confirmation graphs. Includes the rejected first version, deeper controls and fresh replays. |
| [Withdrawal admission negative control](2026-12-29-withdrawal-admission-negative-control.jsonl) | Synthetic raw observation receipt for [the admission decision](../decisions/team-withdrawal-admission-negative-control.md); not enforced withdrawal. |
| [Strict answers and guardian cleanup](2027-01-01-validation/README.md) | Two independent correctness studies cover ambiguous fields before persistence and cancellation during shutdown. Includes the 36-PR combined check. |
| [Morgan end-to-end scale checks](2026-12-morgan-end-to-end-scale.md) | Team HTTP at 512 Git chunks plus 1,025 notes; core CLI/MCP lifecycle at 10,000 seeded notes. |
| [Cost of atomic chat writes](2027-01-01-turn-write/README.md) | A two-ID keyword check missed its 25% target. The wave ledger records 24 proposed heads tested together. |
| [Handbook lexical search cost](2026-12-31-handbook-cost/README.md) | A change to BM25 scoring saved 37.76% on independent short synthetic query blocks. Includes longer public queries and two slower groups. |
| [Kubernetes proposal citations](2027-01-01-kep-citations/README.md) | Reordering could recover 16 of 52 paragraphs under literal priority. The earliest matching line reached 51 but dropped a correct citation. Both changes stopped on development. |
| [Handbook retrieval tuning](2026-12-22-handbook-retrieval-tuning.md) | Fusion constant, embedding models and an optional reranker on four public test sets; records deviations and post-hoc runs. |
| [Short-list fusion and input depth](2026-12-31-shallow-fusion/README.md) | Neither a smaller RRF constant on 1,252 Russian topics nor deeper lists on 960 Indonesian topics beat the strongest matched alternative by the required margin. |
| [Authenticated handbook requests](2026-12-31-handbook-requests/README.md) | The paired time saving of 18.15% missed the service gate. Morgan and SQLite both recovered 37 of 40 labelled sources at eight slots. |
| [Why handbook postings stayed experimental](2026-12-31-handbook-postings/README.md) | The fastest index doubled retained memory on distinct terms. A compact alternative saved 14.39% and 15.64% against a 20% target. |
| [Loading pinned handbooks](2027-01-01-handbook-load/README.md) | Grouping Git listings cut startup and reload times by 45.59–46.38% with 256 synthetic files. Includes the rejected first attempt and both control sizes. |
| [Recency preference](2026-12-23-recency-preference.md) | Two bounded recency rules on the frozen probes and 72 conversations with two local models; not adopted. |
| [Cost of revision annotations](2027-01-01-annotation-cost/README.md) | Two independent timings reject skipping annotations past the recall limit. Full record checks stay in place. |
| [Team notes on LongMemEval-S](2026-12-22-team-notes-longmemeval.md) | 470 English questions through the note store: keywords alone against three local embedding models, and which survive a restart. |
| [Withholding QuAC passages](2027-01-01-quac-abstention/README.md) | The score margin caught 24 of 752 negatives. A follow-up term rule caught 207 and lost 513 complete positive hits. Both stopped before confirmation. |
| [Keyword evidence on LongMemEval-S](2026-12-24-longmemeval-retrieval.md) | All 500 English questions through the handbook's keyword ranker, and 60 through the note store; finds evidence, does not judge answers. |
| [Preceding turns on LUFY](2027-01-01-conversation-turns/README.md) | On 230 development questions, equal weighting beat the proposed quarter weight by 4.84 points of participant-averaged Hit@8. Nine participants remained unranked. |
| [Hindsight-inspired bounded retrieval](2026-12-29-hindsight-style-retrieval.md) | Frozen 32-case public ablation with equal allocated candidate slots and strict serialized context budget; graph proxy loses to hybrid; temporal parser inactive. |
| [When lexical readers should abstain](2027-01-01-quac/README.md) | IDF coverage tied a simple score cutoff on 2,204 positive hits and correctly withheld one fewer result on QuAC development. |
| [ReLay-inspired HotpotQA evidence](2026-12-30-relay-hotpot-retrieval.md) | Actual Morgan keyword/hybrid vs two fixed local retrieval baselines on 253 held-out queries; no ReLay reader or default change. |
| [MuSiQue title-link preflight](2026-12-31-title-links/README.md) | Source separation retained 1,685 of 2,417 questions. Substantial loss of longer chains stopped the comparison before ranking. |
| [Explicit entity expansion](2026-12-29-explicit-entity-expansion.md) | Same-budget 60-case public LongMemEval comparison: no evidence gain, higher cost; research archive, not adopted. |
| [QASC evidence capacity](2026-12-31-qasc-pairs/README.md) | The full labelled union falls 521 statements and seven independent groups short of the planned two-panel minimum. No ranking ran. |
| [FTS5 query quality](2026-12-25-fts-query-quality.md) | 3,904 public queries; long-query and fixed-vector fusion ablations; retain the default compiler. |
| [Recall count limits](2027-01-01-recall-limit/README.md) | Negative CLI and SDK requests now fail before retrieval. Two panels checked 36 rejections and 180 unchanged outcomes, including MCP limits. |
| [Accented keyword queries](2026-12-31-accented-queries/README.md) | Decomposed Spanish and Turkish exact names improved from 452 to 534 first hits in 534 searches. Direct SQLite tied. All 539 word-boundary checks passed. |
| [Keyword evidence on SciFact](2026-12-scifact-keyword-retrieval.md) | 158 scientific claims against 4,401 abstracts; keyword recall equals plain SQLite FTS5. |
| [Revision timestamps in repeated recall](2027-01-01-recall-clock/README.md) | Two independent runs missed the 20% time target. The registration control removed 32 SQL preparations. Includes an investigation of latency spikes. |
| [Cited sentences on SciFact](2026-12-31-rationale-budget/README.md) | Combining two ranks recovered 95 of 158 complete claims within 2,048 bytes. The strongest simple control got 92 and raw fusion tied Morgan. |
| [Russian/English team notes](2026-12-23-team-notes-bilingual.md) | 76 synthetic questions through team HTTP: with and without a reranker, both language directions, late answers at 128, 256 and 512 tokens, corrections and unanswerable questions. |
| [Russian keyword ranking](2026-12-31-russian-queries/README.md) | On 579 positive-bearing confirmation lists, top-eight hits rose from 255 to 298. Direct SQLite tied. Includes separate coverage for published BM25, dense and hybrid lists. |
| [September baseline](2026-09-phase0-baseline.md) | Original deterministic/live retrieval, fingerprint and archive-floor measurements. |
| [Historical retrieval summary](historical-retrieval-summary.md) | Earlier bundled-probe table and real-archive 0.6B ablation/floor results; raw 0.6B artifacts unavailable. |
| [FreebaseQA fact ranking](2027-01-01-fact-ranking/README.md) | Even the optimistic stable exact-word tie break trailed standalone BM25 on 965 development questions. Evaluation remained unscored. |
| [Historical fact listings](2026-12-31-facts-cutoff/README.md) | CLI and MCP returned the expected facts and query time on all 32 explicit requests, including fork and merge boundaries. |
| [Zero confidence in compact MCP recall](2027-01-01-recall-confidence/README.md) | Restored all nine explicit zeros across two synthetic panels. Unset episodic values stayed absent. |
| [December retrieval quality](2026-12-retrieval-quality.md) | Four embedding models, the query instruction, rejected ranking changes and consolidation with a live chat model, on the bundled probes and public English and Russian questions. |
| [Public Go release history](2026-12-31-release-history/README.md) | On 45 dated questions Morgan tied indexed SQL and date-ordered keyword lookup. Includes restart checks, scoped source withdrawal and the [wave decisions](2026-12-31-release-history/wave.md). |
| [September closing checks](2026-09-phase0-closing.md) | Migration, recovery, provider and configuration acceptance against that baseline. |
| [Fact recall allocations](2026-12-31-fact-projection/README.md) | Deferring full fact records cut peak traced Python allocations by 45.81% on a replicated synthetic workload. |
| [Fact recall word comparisons](2027-01-01-fact-word-cost/README.md) | A dense prefix exposed a regression. Stopping after all query terms matched saved 49.80% and 50.20% on a second set of public questions. |
| [Exact reads of facts with shared supports](2026-12-31-shared-support/README.md) | The 33.63% development saving did not repeat on smaller groups. An independent mixed control also failed. |
| [Event replay at repeated local times](2027-01-01-event-identity/README.md) | Two 12-instant panels test alias validation, scoped retries and correction history across hour and half-hour transitions. |
| [Process memory during fact recall](2026-12-31-process-footprint/README.md) | Peak resident memory fell 8.37% at 1,024 facts per project. No practical saving at 16 or 128 facts met the threshold. |
| [Scoped keyword order](2027-01-01-fts-order/README.md) | A second sort key missed the speed threshold. Correlating eligibility hid a malformed parent list. |
| [Temporal row lifetime](2026-12-31-temporal-rows/README.md) | Cursor iteration saved 11.64% of traced peak allocation and raised p95 latency 25.10%. Rejected on the mixed workload. |
| [Dated evidence on TimeQA](2027-01-01-timeqa/README.md) | Year count found both periods for 75 of 191 question pairs. Proximity on Morgan’s hybrid results found 61. |
| [Temporal candidate filter](temporal-read-candidate-filter.md) | Bounded SQL candidate filtering with exact Python interval checks. |
| [MCP fact recording order](2026-12-31-facts-order/README.md) | Mixed UTC offsets caused 12 of 25 held-out requests to lose expected records. Sorting by instant preserved all 25, including untouched timestamp strings. |
| [Historical sleep critic comparison](2026-12-sleep-critic.md) | Synthetic paired reviewer had incomplete usable decisions; mandatory gate not adopted, old runtime not in main. |
| [Complete evidence within a paper](2027-01-01-paper-evidence/README.md) | Repeating terms absent from the title and abstract lost 19 complete evidence sets against hybrid search. Morgan and standalone fusion delivered the same paragraphs on all 653 admitted QASPER questions. |
| [Consolidation resource accounting](consolidation-basis-resource-v1.md) | Synthetic preparation timings and Python allocation measurements. |
| [Consolidation source selection](2026-12-31-source-selection/README.md) | Keeping candidate IDs in SQLite saved 129 KiB during sparse capture on two CPUs, below the 192 KiB gate. See the [wave decisions](2026-12-31-source-selection/wave.md). |
| [Equal-budget evaluation](equal-budget-2026-10-01.md) | Frozen reader comparison; no broad answer-quality superiority established. Raw run material was retained locally. |
| [Repeated strict request counts](2026-12-31-strict-counts/README.md) | Skipping an identical failed count recovered 142 of 960 synthetic requests with every prior success preserved. The last-call fallback admitted more, but shortened 192 successful requests. |
| [Context inspection](2026-10-context-inspection.md) | Deterministic source/lifecycle inspection; invalid instruments and corrections are retained. |
| [Fact intervals in CLI evidence](2026-12-31-evidence-display/README.md) | Three histories and four cutoffs produced 12 distinct displays. JSON stayed identical on 20 independently checked requests. |
| [Memory scale](2026-10-memory-scale.md) | One bounded synthetic scale/restart/forget run; not autonomous-agent quality. |
| [Indexing subject history](2026-12-31-subject-index/README.md) | The independent full-read saving was 19.56% against a 20% target. Two synthetic spaces exceeded their page limit. Keep the current schema. See [wave decisions](2026-12-31-subject-index/wave.md). |
| [Native caller](2026-10-native-caller-memory.md) | A bounded synthetic owner-assistant panel passed its frozen gate; not general readiness. |
| [Import preview under an address-space limit](2027-01-01-import-preview/README.md) | The first reader failed a latency replay. [Releasing the buffer](2027-01-01-preview-buffer/README.md) fixed all 60 constrained failures in a fresh study and lowered traced peak allocation on short ASCII turns. |
| [Reader controls](2026-10-reader-controls.md) | Five simple constrained controls passed once; broader product admission remains separate. |
| [Personal MCP read sizes](2026-12-31-mcp-text/README.md) | Compact text reduced held-out tokens by 22.69% to 23.68% on two tokenizers. The first implementation failed its conversion cost limit. |

Machine-readable companion summaries:
[inspection](2026-10-context-inspection-summary.json),
[scale](2026-10-memory-scale-summary.json),
[native caller](2026-10-native-caller-memory-summary.json) and
[reader controls](2026-10-reader-controls-summary.json).

## Structured responses and release lookup

Use this [decision log](2027-01-01-structured-records/wave.md) to review the January 1
proposals, including the negative results and the limits of the restart tests.

- [Strict answers and typed handoffs](2027-01-01-structured-records/README.md) covers
  conflicting completion fields, ambiguous source records and preview CPU.
- [Go release phrases](2027-01-01-release-phrases/README.md) compares a one-call keyword
  lookup with indexed equality. The delivery check matters more than first rank here.

## Task and owner workflows

| Record | Scope and result |
| --- | --- |
| [Task recovery](2026-11-task-recovery.md) | Dated execution-journal review and crash-recovery requirements. Later task contracts are indexed under [decisions](../decisions/README.md). |
| [Native owner review](2026-11-06-native-owner-review.md) | Synthetic macOS review/lifecycle checks and remaining physical interaction limits. |
| [Integrated owner model](2026-11-06-integrated-owner-model.md) | One pinned-runtime draft/review scenario with measured resources. |
| [Finite owner loop](2026-11-06-finite-owner-loop.md) | Bounded drafting, restart and STOP probe on a pinned wheel. |
| [Multiline compatibility](2026-11-06-multiline-compatibility.md) | Reader compatibility, crash recovery and upgrade/rollback rehearsal. |
| [Ownership prompt comparison](owner-quality-2026-11-06/README.md) | Rejected candidate: fewer misses but more false positives and unchanged exact accuracy. |
| [Alternative models and validator](task-validation-2026-11-06/README.md) | Alternatives/second pass not adopted under the frozen deadline and non-regression rules. |

The two experiment directories include frozen protocols, cases, prompts, raw outputs, summaries
and reproduction scripts. Their README files explain which model files and pinned runtime are
required. Do not alter a frozen prompt or expected result to make a later implementation pass.

## Chat during maintenance and retrieval controls

For reviewers of interrupted turns, the [decision log](2027-01-01-turn-dispatch/wave.md)
links the controls, limitations and [47-PR compatibility check](2027-01-01-turn-dispatch/combined.md).

- [Chat dispatch and direct recall](2027-01-01-turn-dispatch/README.md)
- [Revocation test during an earlier read](2027-01-01-revocation-time/README.md)
- [Source-disjoint 2Wiki question screen](2027-01-01-pooled-questions/README.md)

## Standalone workflow receipts

These JSON records accompany the linked decision documents. Preserve their observed results
and protocol fields; do not treat a receipt as proof of a different runtime or a later deployment.

| Contract | Records |
| --- | --- |
| [Current personal plan](../decisions/current-personal-plan-pilot.md) | [Pilot](2026-11-current-plan-pilot.json), [model check](2026-11-current-plan-model-check.json) |
| [Guided plan](../decisions/guided-personal-plan.md) | [Plan](2026-11-guided-plan.json), [direct path](2026-11-guided-direct.json) |
| [Guided status](../decisions/guided-status.md) | [Status](2026-11-guided-status.json) |
| [Unavailability](../decisions/confirmed-unavailability.md) | [Planner](2026-11-unavailability-pilot.json), [guided flow](2026-11-guided-unavailability.json) |
| [Owner input](../decisions/local-owner-input.md) | [Input receipt](2026-11-owner-input.json) |
| [Bounded model cycle](../decisions/bounded-model-cycle.md) | [Baseline](2026-11-model-cycle-baseline.json), [revised run](2026-11-model-cycle-revised.json) |
| [Reminder extraction](../decisions/missed-reminder-evaluation.md) | [Regression](2026-11-reminder-regression.json) |
| [Reviewed renewal](../decisions/reviewed-task-renewal.md) | [Rejected automatic matching](2026-11-task-update-matching.json) |
| [Pinned runtime](../decisions/pinned-runtime.md) | [Original runtime receipt](2026-11-pinned-runtime.json) |

## Reading and adding evidence

A useful record states the question, source revision, environment, exact command or protocol,
dataset identity, attempted denominator, failures and conclusion. Distinguish a recorded result
from illustrative output and a reproduction script from evidence that it was executed.

Report missing local artifacts as unavailable to the reader. Keep private data and credentials
out of public receipts. Hashes identify bytes; they do not authenticate a source or prove that
the measured system is safe. For current development checks, see
[contributing](../../CONTRIBUTING.md).
