# Explicit revision control

Use this separate synthetic comparison to see what Morgan's existing eligibility step buys.
Reviewers should distinguish the effect of explicit revision data from ranking or QA quality.

## Frozen comparison

Reproduction engineers should use the generator in `scoped_recall.py` at
`6fbb065b3708fefb4e7a8161c6d58310f2c8c547`, with 8,192 rows in eight projects, seed 5621.
Run all 32 named-project queries at k=8. Compare three paths against one FTS5 snapshot.

1. Rank by the existing keyword score and apply owner, project, status, effective time and
   procedural visibility without following revision edges.
2. Apply those same filters and also subtract parents of active in-scope events before
   truncation. Use a simple independent set difference. Procedural children suppress parents.
3. Run main through keyword-only MemoryGate. Keep the same terms, clock and slot count.

For each group of 32 events the expected active target slots are 30, 30, 31 and 31 at
offsets −2, −1, 0 and +1 microseconds. The anchor slots are 1, 7, both 7 and 15, then 23.
Derive live sets independently from the slot rules. No model, private content or inferred links.

## Acceptance

Readers should count a query as contaminated when any returned ID is superseded.
On the 16 exact queries require at least two fewer contaminated queries than plain scoped
BM25, no losses and complete active evidence for Morgan. Require zero stale or out-of-scope
IDs across all queries and zero false returns on the eight lexical misses. Report the eight
broad probes separately, including completeness even when all valid IDs cannot fit. Investigate
every difference from the simpler revision-aware control. A tie credits the explicit filtering
rule. The comparisons do not support inference about user prevalence, latency or answer quality.
