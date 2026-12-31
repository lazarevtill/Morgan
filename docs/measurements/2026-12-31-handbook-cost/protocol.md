# Handbook lexical search cost

Maintainers can use this protocol to decide whether skipping BM25 arithmetic for absent
terms saves enough time to change the lexical ranker. Compare Morgan
`7fba46a7cb65dfb284112edf94a7161494351449` with one candidate. Keep tokenization, positive
term arithmetic and summation order, complete rank order, exact identifier counts, fusion,
citations and space boundaries unchanged. No new index, dependency or model.

## Workloads

Benchmark engineers should freeze the runner before measuring either workload. These two
panels separate long public passages from short synthetic lookups. Neither estimates a
customer query distribution or answer quality.

- **Development.** Use the [ArguAna selector](../../../morgan_brain/eval/handbook_arguana.py)
  and [pinned archive](../2026-12-team-handbook-public-arguana.md). Preserve the order of
  all 96 queries, the 496 sections, one target per query, k=10 and `score_ranks`.
  The [BEIR release](https://huggingface.co/datasets/BeIR/arguana) is labelled CC BY-SA
  4.0. Keep all text outside receipts. The pool includes judged targets by construction.
  This previously measured selection cannot serve as a new quality holdout.
- **Confirmation.** Only after development passes, generate two separate synthetic spaces.
  Use 32 Markdown files per space and 32 sections per file, 64 files and 2,048 sections
  in total. Use the production Markdown splitter, shared incident numbers and distinct
  source, path and content per space. Check the production file and section limits.
  Use k=8 and eight rounds of eight short requests, alternating spaces within each round
  and reversing their order on alternate rounds. In order, test sparse combinations,
  ubiquitous single words, completely unseen words, bare identifiers (four hits and four
  misses), mixed identifier queries, repeated terms, multilingual case folding and ties.
  Validate citations, identifier precedence, empty results and deterministic ties.
  Synthetic source digests identify the fixtures and do not represent real Git commits.

## Measurement

Reproduction engineers should time the complete `HandbookIndex.search` call to include
the work that remains after lexical scoring. Exclude loading, construction, eight warmup
queries, output checks and serialization. Run lexical only, without preparation, embeddings
or reranking. Fail on any model call. No decision metadata is present, so dates do not
affect payloads. No network access, private inputs or model downloads are required.

Use one pinned CPU under Ubuntu, Python 3.12, hash seed 0 and no concurrent timing jobs.
Run eight paired blocks per panel with fresh processes, alternating main first and
candidate first. Keep query order fixed. Save integer nanoseconds, Git revisions, host
and interpreter details, runner and input hashes. Outside timing, compare SHA-256 over
complete lexical ranks, per-section identifier counts and complete search responses
including mode, ordered citations and text for every query in every run. Keep public
ranks and metrics. Report nearest-rank block p50, p95 and p99 summarized by their medians.

## Decision

Reviewers should apply all gates on both panels and independent reproduction at the exact
revisions. Short queries have fewer absent terms and less opportunity for savings. The
group checks prevent long or unusually sparse queries from masking those costs.

- Require identical rankings, responses and metrics. Reject any isolation, correctness
  or lifecycle regression. Separate service tests cover authorization and decision metadata.
- Compute each pair's saving as one minus candidate block total divided by main total.
  Require at least 20% median saving, at least seven wins and a positive lower bound of
  the 95% percentile interval. Resample eight whole pairs 10,000 times with seed 301
  and use the median statistic. These intervals describe repeated trials on one host.
- Median block p95 must be at most 110% of main. On confirmation apply the same ratio
  of medians separately to the block totals of the eight ubiquitous and eight unseen
  queries. Aggregating the probes limits sensitivity to short-call jitter. Keep failures
  and stop without tuning or substituting another panel.
