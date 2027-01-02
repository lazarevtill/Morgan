# Returning the right handbook replacement

Handbook maintainers can use this protocol to test a required ordering property
without changing scope, data formats, models, or the retrieval budget. On
`d046439ec52519357627ae08ec51989b933b0056`, an exploratory search of
three accepted documents returned an intermediate policy for three of six file
orders. C superseded B and A. B superseded A. Only A contained the query word.
This motivates the development set. The [documented behavior][contract] and
[latest-first traversal][log] supply the contract. The [earlier ID study][id]
concerns a different request.

## What constitutes a correct result

Reviewers should check ordinary undated prose requests separately from requests
for a named old decision, a literal incident or a historical answer. For each
non-exempt matched decision, follow only effective, adopted replacements.
If one terminal replacement exists, rank its best hit or first titled passage
before the decision it replaces. In a returned set, descendants must precede
their ancestors. Preserve the matching section of a replacement when available.
Do not add every unmatched branch. Keep at most one extra opening per matched
decision, with duplicates suppressed, then take the requested prefix.

Compare current Morgan with a candidate that respects transitive precedence,
a date-only ordering control and a caller using the full local decision list
and explicit edges to select the latest reachable opening. The caller has
the whole graph and the matched sections. A remote caller at limit one may
lack both. Derive the correct answer by graph closure from the fixture edges.
Use adopted date and the existing topological order for ties when selecting
among replacements. Equal-date incomparable tips carry no unique policy
priority. Do not infer that a deprecated replacement is in force today.

## Matched workloads

Benchmark engineers should freeze the generator and its hash before comparing
implementations. Use synthetic reviewed Markdown, fixed UTC time after the
adoptions, deterministic lexical search and no live settings, model, provider
or generated answer. Preserve source, commit, path, heading, line range, text
and direct replacement metadata. Hash the full matched outputs. Use each
permutation once, without sampling or seeds.

* Development uses A → B → C plus A → C, both orders of C's two parents,
  all six document orders, increasing or identical dates, matching only A
  or matching A and B, and limits 1 and 8. This gives 96 requests.
* Confirmation uses distinct IDs and wording, four-node diamond A → B,C → D
  and chain A → B → C → D plus A → D. Cross both graphs with 24 file orders,
  both date schedules, the same two match patterns and limits. This gives
  384 requests. Do not run this panel until development passes.
* Fork control uses A → B → C and A → D with dates A < B < C < D, then all
  equal, 24 orders, all 15 nonempty match subsets, limits 1, 2 and 8.
  This gives 2,160 requests. With both A and B matching, sorting just the
  traversal can move B ahead of its own replacement C. Check every prefix
  against the complete order. Also check the independent branch case with
  no calendar tie. Use the existing direct metadata and historical controls.

## Acceptance and stop rule

The validation team should require 100% correct outcomes on development and
confirmation, a strict improvement in each over the existing implementation,
no missing or inverted required pair in the fork control, unchanged citations
and independent reproduction on the exact candidate. A local graph caller
may tie. The advantage must be visible at limit one in the existing API.
These are exhaustive finite cases, so report paired outcome counts. Repeated
orderings of one graph are not independent real questions. Claim no gain in
real-world relevance or speed.

Before proposing a merge check linear chains, equal dates, unlisted IDs,
future, rejected, proposed and unknown-end decisions, cycles, reversed dates,
ordinary unrelated sections, named old IDs, exact incidents and UTC cutoffs.
Run authorized local isolation and pinned Git tests. Preserve every known
failure. Reject any violation of scope, lifecycle or provenance.

Use the local CPython 3.12 environment, one thread, 256 MiB and two minutes
per panel per run. Keep generated receipts under 5 MiB. No new dependencies.

[contract]: https://github.com/lazarevtill/Morgan/blob/d046439ec52519357627ae08ec51989b933b0056/docs/TEAM_MEMORY.md#decisions-in-the-handbook
[log]: https://github.com/lazarevtill/Morgan/blob/d046439ec52519357627ae08ec51989b933b0056/morgan_brain/team_decisions.py#L126-L131
[id]: https://github.com/lazarevtill/Morgan/blob/e5cd07c99b98d2e7ded923f7514e774add37228f/docs/measurements/2027-01-01-decision-lookup/README.md
