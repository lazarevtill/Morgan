# Do postings save time on authenticated handbook requests?

Use this protocol to decide whether the team service should change its private BM25
representation. Engineers should measure the whole authorized read. The earlier
[search study](../2026-12-31-handbook-cost/README.md) saved 37.76% on short synthetic
queries, while [authenticated requests](../2026-12-31-handbook-requests/README.md)
saved 18.15% on a different public workload. Neither establishes this change's effect.

## Candidates and boundaries

Maintainers can separate cheap early exits from the cost of a new index. Freeze the
following arms on `f2d8857d41928d60f456461b61afdf7f076c91cc` before timing.

- A is the existing per-section counter scan.
- B returns an empty lexical order and full zero vector when no terms occur. It skips
  identifier intersections when the query has none. The semantic path still runs.
- C uses per-term postings of section positions and counts with the same shortcuts.
  It can skip sections with no hits. Bound request scratch by section and query counts.
  Keep the original [BM25](https://doi.org/10.1561/1500000019) expression, sorted distinct
  terms and one floating-point sum per scoring section. Preserve identifier-only lookup,
  document normalization, path, title, content, stable ties and the full count vector.

Change only the private lexical index. No new configuration, dependency, cache, model,
eligibility rule or persistent state. An immutable index lives in one space. The service
owns the grants, decisions, reranking and citation payloads. Git remains the source.

## Workload and parity

Benchmark engineers should generate local, pinned synthetic Git handbooks. Keep other
studies' confirmation cases sealed. Freeze the generator and checks before timing.

- Development seed 3709 has 2,048 sections. Confirmation seed 8101 has 3,072 with new
  vocabulary and incident prefixes. Each also has a 128-section space rich in singleton
  terms. Use 32 sections per file with headings and bodies between 220 and 800 characters
  combined and at most 1,600 UTF-8 bytes. Record corpus, query and Git hashes.
- Use eight queries per class in each space. Include three-to-five sparse terms, ubiquitous
  words, unseen words, bare incident IDs (four hits and four misses), mixed identifiers,
  repeated or case-folded Unicode words, ties extending past eight and long queries of
  30 to 60 terms with sparse and dense matches. Report hit volume. Freeze a seeded order
  shared by all arms per round. Use eight results throughout.
- Serve a local HTTPX ASGI client through the actual team app with scoped synthetic grants,
  a new private store per worker and an embedder stub that times out once per space.
  Require lexical mode, exactly two attempted calls in total, no real inference, denied
  cross-space access, a valid reload and refusal after revocation. Fail on a missed
  cooldown. Check every authorized JSON response and citation, plus complete lexical
  orders and identifier counts before truncation. Exclude result checks from timings.
- Check punctuation, path-only terms, repeated and overlapping identifiers, semantic-only
  hits, near ties, historical cutoffs, successors, reranking and recovery on fixtures.
  Reject on any difference in evidence, grants, provenance, ordering or failure behavior.

## Paired measurements

Use this design to keep cache state, order and startup trade-offs visible. Run 12 rounds
of three fresh processes serially on one CPU. Shuffle the six permutations twice with the
split seed. Share a read-only Git source. No concurrent measurements.

1. Time service construction from configuration through app creation including Git, and
   cold elapsed time through the first authenticated result. Exclude interpreter startup.
2. Warm with eight requests per space. Record each of 64 big and 64 small requests per
   process using monotonic nanoseconds, including local HTTP transport, authentication
   and response serialization. Report totals and nearest-rank p50, p95 and p99. Also
   report big totals without the long and unseen classes to expose mixture sensitivity.
3. Record cumulative Linux peak RSS after startup, warm blocks and reload, when old and
   new service objects can coexist. Measure one isolated large lexical build plus first
   sparse query separately after these checks. Two evaluation callers rebuild per query.
4. Pin Ryzen AI MAX+ 395 CPU 4, independent CPU 9, Ubuntu 24.04 WSL2, Python 3.12.3,
   hash seed zero, one thread. Budget each split 30 minutes, 512 MiB RAM and 100 MiB
   temporary disk, no GPU, downloads or inference costs. Archive raw observations.

## Decision rules

Reviewers should prefer the smaller change unless the new representation earns its
complexity. For each pair use the fractional time saved on 64 big requests. Compare
unrounded medians and resample whole rounds 10,000 times with seed 301, taking samples
250 and 9,750 in ascending order. Hold the same comparisons fixed on confirmation.

- C must save at least 20% against A and at least 10% against B. B on its own must save
  at least 20% against A. Require at least ten wins in 12 and a positive lower 95% bound
  on each required comparison. These hurdles target service time and incremental value.
- Against A cap median startup, cold time, one-shot build plus query, big p95, small
  total, common and unseen big group totals at 110%. Cap median peak RSS at each stage
  at 110% of A and 8 MiB above A. No individual process may exceed 192 MiB.
- Select C if eligible, else B if eligible. If neither passes, stop before confirmation.
  Run all three on confirmation for a selected arm. Do not switch arms on confirmation.
  Require independent development and confirmation passes on the exact revisions before
  recommending adoption. Keep all failures. Results apply only to this synthetic mix.
