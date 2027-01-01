# Canonical spelling in exact fact lookup

Retrieval maintainers can use this protocol to test whether the same name yields the
same ordered fact IDs when a keyboard or an existing database uses another Unicode
representation. [Python word characters][word] omit combining accents. For example,
`Lo\u0301pez` can match an unrelated word `pez` while missing `López`.
Test canonical composition ([NFC][forms]) before lowercasing only in fact word
matching. Preserve stored evidence, fact keys and existing ranking policy. Prior
[accent tests][prior] concerned episodic FTS, a separate path.

[word]: https://docs.python.org/3.12/library/re.html#regular-expression-syntax
[forms]: https://www.unicode.org/reports/tr15/
[prior]: ../2026-12-31-accented-queries/protocol.md

## Workload

Benchmark engineers can reproduce each panel using public labels with synthetic spelling
changes. Use [CLDR 47][src], [Unicode License v3][license], and [driver hashes][driver].
Download LICENSE and each `cldr-json/cldr-localenames-full/main/LOCALE/territories.json`
as `LOCALE.json` from commit `16f6b8578ba5fe98959034706f337674f816fc3f`.
Keep source text out of receipts.

[src]: https://github.com/unicode-org/cldr-json/tree/16f6b8578ba5fe98959034706f337674f816fc3f
[license]: https://github.com/unicode-org/cldr-json/blob/16f6b8578ba5fe98959034706f337674f816fc3f/LICENSE
[driver]: bench.py.txt

- Use every two-letter uppercase code in each locale. Remove queries with NFC case-folded
  labels in fr, pt, cs, vi, es or tr. Develop on de, hu and it. Also exclude every
  development label from confirmation queries in pl, ro and sk. Keep every distractor.
  Codes and geographic entities can recur. This tests transfer to other spellings.
- Use one isolated in-memory database per locale and storage form. Insert via the gate
  in code order. Keep the same subject `refCODE`, predicate `cldr`, ID, owner,
  project, UTC clock and author. Only the object varies. Fixing the keys avoids
  attributing changes in SQLite traversal of tied rows to spelling.
- Write C for NFC and D for NFD. In CC, CD, DC and DD, storage comes first.
  Query with the entire label at eight slots through keyword-only gate recall.
  Accept any code with that canonical case-folded name. Each question has one
  required label. A repeatable first hit answers the lookup.
- Compare main `d046439ec52519357627ae08ec51989b933b0056` (A), caller NFC
  (reuse A's C query for each storage form), and NFC at both matching points (B).
  Verify compatibility separately with [#204][grouped], which changes the scorer.
  Use the same budget for native SQLite FTS5 BM25, Unicode61 diacritics mode 2,
  native tokens joined by OR with row ID ties. Include empty retrieval and a specialist
  exact NFC case-folded object index. The latter assumes the query names the full object.

[grouped]: https://github.com/lazarevtill/Morgan/pull/204

## Decision

Reviewers should require both operators to clear these gates on development before
opening confirmation. Require identical rankings across runs for each revision and
apply the same rules independently to confirmation. Freeze candidate SHA before scoring.

1. Require every B order to match A's CC order for that query, including names
   unchanged under decomposition. Check raw object text and provenance on every
   returned fact. Reject any scope, integrity, lifecycle or compatibility regression.
2. Primary queries differ between C and D. Require at least 50 distinct primary
   codes overall and a primary contribution from every locale. On CD and DC averaged
   equally, B must gain at least five percentage points in Hit@1 over A, one extra
   top answer per 20 affected queries. Also require a positive gain over caller NFC
   on existing D storage. Both paired lower bounds must exceed zero.
3. Resample ordered code groups with replacement 10,000 times, seed 1647 per
   comparison. Keep all locale observations and form pairs in a group. Use the
   ratios of summed gains to summed trial counts at sorted indices 249 and 9749
   for the central 95% interval. These describe variation across codes.
4. Protect the full evidence budget. Permit at most one percentage point of Hit@8
   loss against A per locale and form among primary queries, less than one fifth
   of the targeted top-hit gain. Report losses as well as wins at rank one,
   including DD. Report counts and ranking metrics for all eligible names too.

Before implementing B, the reporting code separated an empty result from a miss at
rank eight. A miss includes every empty result as well as nonempty incorrect lists.
The input format, retrieval method, primary scores and decision rules stay fixed.

Performance reviewers should reject added models, indexes, writes or dependencies.
Budget one NFC operation per query or fact text, same eight slots and zero inference.
This study does not test speed. A timing decision would require a separately registered
paired study with repeated runs. Exact lookup cannot measure general question quality,
the frequency of decomposed input, or the cost of losing fragment matches inside
compound names such as `Cafe\u0301_Paris`. Keep these limitations visible.
