# Dated browser observations with two citations

Benchmark engineers can test whether Morgan recovers both released observations for
a known interface, full member path and browser. The strongest control is an indexed
key lookup. This measures citation retrieval from typed data with synthetic queries.
Release dates identify documented states. They cannot date browser implementation,
recover prior knowledge or represent how users ask natural questions.

## Inputs and representation

Reviewers should replay [admission](admission.md) at
`2dd6ab6d848ce756f4528b653dec2b57ae77a4e7`. Keep the [receipt](admission.json),
reader, exclusions and alternating component split unchanged. Use only eligible
observations in each panel, including all unchanged and absent controls. Build separate
corpora. Development has 753 keys in 77 components and 1,491 source rows. Confirmation
has 799 keys in 76 components and 1,547 rows. Freeze the driver before development.
Open confirmation only after separate review of development. Never tune on either panel.

A key is the full case-sensitive path joined by dots, a space and the browser.
Reject duplicate keys. Every source appends a space and JSON `version_added` to the
key. Each ID hashes the release commit, API filename, path and browser. Import older
observations first, then newer ones, in key order per release. Every newer observation
with a predecessor links to it, even if the value stayed constant. The observation
date is the release timestamp in [admission](admission.md). Use one synthetic owner
and project. One input per lookup supplies only the key and an inclusive date cutoff.
Return at most one complete record per cutoff, two per key, with no second search.

## Controls

System designers can compare these five readers over the same admitted observations.
Use SQLite in memory, one connection for the conventional readers and a separate one
for Morgan. No external service, model, vector, prompt, inference cost or reranker.

| Method | Selection |
| --- | --- |
| Empty | Abstain at both dates. |
| Key | Indexed equality on the key and latest release at or before the cutoff. |
| FTS | SQLite FTS5 BM25 ignoring release. |
| Dated FTS | The same BM25 ranking after requiring an active observation interval. |
| Morgan | `MemoryGate.recall` with `effective_at`, keyword only, one slot, no facts. |

Use Morgan `d046439ec52519357627ae08ec51989b933b0056` with embedding disabled.
Store tool observations through the gate. The SQL readers know the same links as
half-open intervals. In both FTS controls use Morgan's `to_match_query` and
`unicode61 remove_diacritics 2`. Keep native `ORDER BY rank` tie behavior, the same
insertion order and no post-filtering. Ties may behave differently on other versions.
Check returned text and linked parent against the source. An abstention means no hit.

## Decision and uncertainty

Maintainers should count a key as correct only if both source IDs match exactly,
including abstention for a missing earlier record. Equal values in two releases still
require distinct citations. Average first within each component, then equally across
components. Report raw and weighted success overall and by category. Also count correct
citations at rank one, wrong keys, older or newer observations of the requested key,
correct abstentions and false returns on missing observations. With one slot, hit,
reciprocal rank and binary nDCG coincide for lookups with an expected record.

For each comparator subtract its overall component scores from Morgan's. Draw
10,000 paired bootstrap samples of whole components with replacement, using Python
`random.Random(9381)` reset per comparison and sorted indices 249 and 9,749 for
the 95% interval. These intervals characterize this sample only. Sparse earlier
absences and heavy reuse of browser and member names prevent broad claims.

Claim a quality gain against a comparator only if **both** panels improve by at
least five points with a positive lower bound and no additional false returns on
missing observations or wrong-date hits on the requested key. Five points correspond
to roughly four component equivalents per panel. Prefer exact lookup on ties.
Any change in scope, provenance, eligibility or order on repeat invalidates that
comparison. An ID mismatch against the requested key is a scored error. A returned
ID with altered content or lineage is a failure. No production change is under test.

## Execution budget

Operators should use clean Linux checkouts on WSL2, AMD Ryzen AI Max+ 395, CPython
3.12.3, SQLite 3.45.1 and sqlite-vec 0.1.9. Pin one CPU per operator, hash seed zero
and numerical threads to one. Use at most 550 MiB peak RSS, 90 MiB scratch and
300 seconds per run, with a private home and no network. Primary uses CPU 11.
Keep data and all generated input text outside receipts. Replay every panel using
the same driver on a different CPU in an independent checkout.

Use two complete passes over keys in sorted order, earlier then later cutoff.
Reverse reader order on the second pass. Require exact repeated results and matching
behavior digests across operators. Time lookup and result materialization with the
monotonic performance counter, excluding scoring and cross-checks. Report pooled
nearest-rank p50, p95 and p99, input and output digests and row counts. These timings
include different validation and storage contracts, with warm and cold data mixed.
No latency decision or comparison of total system cost follows.
