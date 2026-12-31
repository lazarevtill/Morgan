# Recall cost protocol

Use this frozen design to audit the selection and rejection rules before reading the results.
It covers two CPU-only changes to revision eligibility on Morgan
`7fba46a7cb65dfb284112edf94a7161494351449`. Each must stand alone against that revision.

## Decisions before implementation

These are the hypotheses the benchmark engineer and reviewer derived from existing costs.
They give maintainers a way to reject an attractive microbenchmark with no end-to-end effect.

1. **A, project filter.** Let SQLite use both leading columns of the existing family index
   when a project is specified. Keep the explicit all-projects path. The current optional
   predicate can scan unrelated projects of the same owner. No migration.
2. **B, exact clock.** Reuse the immutable UTC epoch and microsecond duration when converting
   event times to integers. Keep parsing, legacy handling and arithmetic identical. No cache.
3. **Stop, insert shortcut.** A new episodic ID does not prove its unindexed keyword row is
   absent. Skipping replacement can retain orphaned terms. Reject before implementation.
4. **Defer, graph and recency.** Prior [graph](../2026-12-29-hindsight-style-retrieval.md)
   and [recency](../2026-12-23-recency-preference.md) comparisons do not justify rollout.
   Avoid overlap with open PRs [174](https://github.com/lazarevtill/Morgan/pull/174),
   [176](https://github.com/lazarevtill/Morgan/pull/176) and
   [177](https://github.com/lazarevtill/Morgan/pull/177).

```mermaid
flowchart TD
    M[Main and open PR check] --> P[Freeze workload and gates]
    P --> A[Project filter alone]
    P --> B[Exact clock alone]
    P --> G[Scope and lifecycle controls]
    A --> D[Decide independently]
    B --> D
    G --> D
    D --> R[Replicate survivors from Git]
    R --> I[Check integration and PR head]
```

## Matched workloads

Run these panels through MemoryGate to measure user-visible retrieval time. Operators can
repeat them on another CPU without a model. Construction and eight warmups per block are
outside timed recall. Preserve query order within each pair. Alternate main first and
candidate first. Report timing in milliseconds, including p50, p95 and p99.

- **A primary.** Deterministic local histories. Development has 2,048 events in four
  projects, seed 131. Held-out has 8,192 events in 16 projects, seed 881. Include a second
  owner, explicit revisions and historical cutoffs. Run 32 named-project queries at k=8
  covering exact, common, absent and historical matches. Seven paired blocks. Secondary
  controls include adjacent personal, all projects, one project and deterministic hash
  hybrid. Hash tests vector wiring only. Freeze generated corpus and query digests in the
  machine receipt. Do not tune on the held-out result.
- **B primary.** Reuse the [SciFact selection](../2026-12-scifact-keyword-retrieval.md)
  unchanged, 4,401 of 5,183 abstracts, 158 of 300 official dev claims, 10 multi-document.
  Use all retained claims, sorted document insertion, original query order, k=20 and
  `2026-12-20T00:00:00Z`. The selection ID SHA-256 is
  `9c8b461d4efe31a3c69471503b9a4e05437395cfd99617c79fd274c01adf1cde`.
  Use ten paired blocks after reviewer feedback to balance order. Include standalone
  FTS5/BM25 and empty retrieval controls. Report recall, nDCG, MRR and multi-document
  completeness. Use A's all-project held-out panel as an independent synthetic check.
  SciFact dev has been seen before. It cannot establish new generalization.

## Pass and reject rules

Reviewers should apply these rules to full recall. Twenty percent is large enough to matter
against the historical [18.61 ms vs 3.04 ms](../2026-12-scifact-keyword-retrieval.md)
median gap and requires more than a faster isolated SQL plan. The ten percent tail guard
limits losses in other workloads while allowing some run-to-run scheduler noise.

- Compute per-pair savings as `1 - sum(candidate) / sum(main)` using all measured queries.
  Require median savings of at least 20% on the primary, six of seven wins for A or nine
  of ten for B, and a positive lower percentile of a 95% paired bootstrap interval
  (10,000 draws, seed 301, resample whole paired blocks). Small-sample intervals are
  descriptive. Report all pairs, including losses. Do not claim independent hardware trials.
- Require positive development savings for A, positive all-project holdout savings for B
  and at most 10% regression in median block total and p95 on the secondary panels.
  Require at most 10% median block p95 regression on the primary. An independent validator
  must repeat the primary and the synthetic check from the exact production revision.
- Require identical ordered results and unchanged metrics. Check states, lineage, reasons,
  abstention, clock boundaries, forks, procedural guards, quarantine, real sqlite-vec
  and FTS limits, project and owner isolation, restart, revocation, erasure and restore.
  Any authorization, integrity, compatibility or recovery regression rejects the change.
  Test surviving changes together if both pass. Recheck against current main before review.

## Resources and exclusions

Use these limits to keep local reproduction bounded and avoid new dependencies for operators.
The coordinator permits three additional agents, one timed workload at a time, three CPU
workers total, 2 GiB combined working memory and 1 GiB temporary storage. Use Python 3.12,
SQLite, sqlite-vec, one Ryzen AI Max+ 395 host under Ubuntu WSL and the existing development
dependencies. Budget two hours for timed panels including replication and a separate CI run.
No GPU, model download, external inference, private evidence or production changes.
No model prompts or generated context. The context budget is counted in evidence records.
Dense semantic quality, reader accuracy, token counts, concurrency scaling, extraction cost
and comparisons to running third-party services are outside these two timing hypotheses.
