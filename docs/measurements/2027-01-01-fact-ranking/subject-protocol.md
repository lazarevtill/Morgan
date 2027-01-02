# Can the subject of a fact resolve enough ties?

Retrieval maintainers can use this one exploratory follow-up to the
[whole-fact word screen](README.md). Its unrestricted tie ceiling left room for a
different rule. The [data construction][paper] favors explicit names, so a result on
this panel would first have to survive controls that have the same subject field.
This reuses development labels. The original decision and confirmation set stay intact.

## One proposed rule

Reviewers should order positive primary overlaps exactly as Morgan does, then break ties
by how many distinct question content words occur exactly in the subject. Preserve the
observed order after those two keys. Use no aliases, answer labels as features, manual
field weights, synonyms, recency or persistent indexes in Morgan.

Use the same [protocol](protocol.md), 965 questions, 944 edges, 930 groups and two orders.
Reconstruct the observed gate order from each insertion seed. Require identical grouping,
inventory, observed-order and full original ranked-list hashes against [the receipt][dev].
The last check includes current Morgan, empty, exact overlap and unweighted BM25.
Stop on any mismatch. Keep every miss. Hold evaluation scores back.

Compare all original controls with [SQLite FTS5 column weighting][fts] on the same facts.
Use ID unindexed, subject, rendered predicate and object with weights (0, w, 1, 1) for
w = 1, 2 and 4. Order by BM25 then rowid. Require w = 1 to reproduce the unweighted lists.
Add a control that promotes any match whose complete nonempty subject occurs contiguously
in the question, then uses unweighted BM25 and rowid. Consider all BM25 matches before
taking eight. Use `words` on NFC case-folded text including stop words for the phrase.

## Stop before a product candidate

Benchmark engineers can reject this rule with the previous stable upper-bound calculation
using the subject score in place of whole-fact exact overlap. Require a mean nDCG@8 gain of
0.020 over the strongest mean control and positive gains in both orders. Require positive
lower 95% bound for the gap, resampling 10,000 whole-component sets as before with the best
control reselected per draw. Allow at most 0.010 Hit@8 loss against the highest coverage
control. Report Hit@1 and MRR@8 too. Stop before scoring the actual rule if its optimistic
bound fails. Report whole-subject phrase exposure as a limitation, never as a selection rule.

If the bound passes, score only that frozen rule in the benchmark under the same gates.
Report how many gold ranks improve and worsen. Rerun with only the final predicate segment
as a sensitivity check. No inference or latency claims. Budget 600 seconds, 512 MiB RAM and
100 MiB scratch per CPU. Replicate independently on the same host. Neither a positive nor a
negative result here settles transfer to questions asking about objects instead of subjects.
A pass requires a separate direction check and fresh preregistered confirmation before any
product decision. Defer further tuning on these questions.

[dev]: development.json
[paper]: https://aclanthology.org/N19-1028.pdf#page=3
[fts]: https://www.sqlite.org/fts5.html#the_bm25_function
