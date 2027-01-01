# Can fact recall avoid sorting a pair of words on every comparison?

Core maintainers can use this protocol to decide whether a smaller lexical comparison
earns its place in full recall. At `9226100f5596468749b3f58f12690eca59c704ae`,
`_matching_facts` scores every current fact with `shared_words`. The inner predicate sorts
two tokens by length before testing equality and a prefix. The [projection study][prior]
kept full row validation. So will this experiment. No ranking or information loss is allowed.

## Alternatives

Reviewers can compare two implementations against A, the unchanged gate. Neither may change
the tokenizer, stop words, fact text, timestamps, support checks, order, budgets or storage.

- B checks exact membership in the fact word set, then uses direct string comparisons
  for prefixes. The shorter string must have at least four code points. Count each distinct
  query word once even if several fact words match it.
- C groups query terms by their first four code points once per request, then checks
  actual equality and prefixes within matching groups. Group membership alone cannot score.
  Short terms still need exact equality. No cross-request state.

Before timing, compare with the original sorted predicate on off-panel generated combinations
including no terms, repeats, short prefixes, inflections in both directions, multiple matches,
Unicode and collisions. Independently compare whole ordered responses, reasons, abstentions,
provenance, tied ranks, owner and project selection, time cutoffs, conflicted support and
restart. Retain a regression for malformed nonmatches. A mismatch rejects the arm.

## Frozen workloads

Benchmark engineers can reproduce question costs separately from answer quality. Measure
`await gate.recall` through the real SQLite stores, keyword-only top eight, no inference.
Seed once through the gate per panel, reopen query-only per worker. Fix the public instant
at 2025-01-01 UTC and use the [projection fixture][fixture] clock for its controls.

Development uses the [pinned FreebaseQA dev transformation][fq] from
`293e628ef0098fc8b543db82da235e46e9cbaa29`. Verify the input files, grouping and
inventory. Use all 944 edges in ingestion order 301. Take the first 48 of 965 queries
ordered by SHA-256 of compact UTF-8 JSON `[4199,question_id]`. Ignore ranks and labels.
Record input, inventory and selected query hashes. The earlier ranking screen saw this
development corpus. Evaluation contributes only to grouping. Keep all source text local.

Confirmation uses independent synthetic data, seed 10957. Generate 1,024 distinct fact keys
with 5, 7 or 9 content words (205, 614, 205 facts). The 10th, 50th and 90th percentiles
on development were 5, 7 and 9 words. Generate 48 queries, four per combination of 4, 7
or 12 terms and four classes (exact, inflections in both directions, misses, shared-prefix
collisions). Include multilingual text. Freeze and unit-test the generator off panel before
opening development timings. Only run confirmation after selection.

Each split also runs the 24 small-scope probes at 64 facts per owner and project from the
projection fixture (seed 4199, then 10957). They include shorter queries, absent terms,
sourced facts, historical and mixed episodic results. Keep guards separate from primary
totals. These synthetic cases check behavior and cost under controlled conditions.

## Selection and vetoes

Performance reviewers should use fresh workers on one core under Linux with Python 3.12.3,
SQLite 3.45.1 and sqlite-vec 0.1.9. Use 12 paired blocks across hash seeds 0 and 301.
Run all six ABC permutations per seed in development. Shuffle the 48 queries identically
within each block with seed 301 plus its zero-based index. For confirmation alternate AB
and BA for a B selection, or keep all three arms for C. Warm up four times per panel.
Retain every timing, digest and worker order. Exclude fixture creation, validation and
tracing from elapsed times. Report nearest-rank p50, p95 and p99. Measure peak traced
Python allocations separately on the first eight unshuffled probes of each panel in
each worker. Record fixture construction time, database size, process RSS and hardware.

Require at least 20% median paired block-total saving versus A with 10 of 12 wins, a positive
median at each hash seed and positive 95% lower bound. Use 10,000 bootstrap samples of whole
pairs, median within each draw, percentiles at ranks 250 and 9,750, seed 301. C must also
save at least 10% against B with a positive lower bound. This pays for the extra request
state and second call site. Prefer B if C misses this bar and B qualifies. Veto any
regression above 10% versus A in median block p95, median control total, or median of block
median traced peaks, checking each panel separately. This guards small and short queries
while requiring substantial overall gains for changing a scoring primitive.

Freeze one choice after both development runs. Require the same gates on confirmation,
including the extra B comparison for C. No reselection. Reproduce independently on CPU 9
after CPU 4, on the same host. Intervals describe timing variation on fixed panels. Neither
run estimates answer quality or deployment-wide gains. Limit each run to 600 seconds,
512 MiB RAM and 100 MiB temporary disk. No GPU, model calls or private data.

[prior]: ../2026-12-31-fact-projection/README.md
[fixture]: ../../../tests/benchmarks/fact_projection.py
[fq]: https://github.com/lazarevtill/Morgan/blob/293e628ef0098fc8b543db82da235e46e9cbaa29/docs/measurements/2027-01-01-fact-ranking/protocol.md
