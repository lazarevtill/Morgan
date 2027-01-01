# Can an exact-word tie break improve fact recall?

Retrieval maintainers can use this development screen to rule out an edit to
`MemoryModule._matching_facts` before writing it. The control is
`9226100f5596468749b3f58f12690eca59c704ae`. It counts shared query terms, accepting
common prefixes where the shorter word has at least four letters. This can recover inflections
and can also equate distinct terms. Equal counts inherit the store's order. The hypothesis is
that preferring more exact terms inside ties can gain 0.020 nDCG@8 over the strongest control.

## Evidence and admission

Reviewers can reconstruct a fact-only task from [FreebaseQA v1.0][data] by Kelvin Jiang,
Dekun Wu and Hui Jiang, distributed under [CC BY 4.0][license]. The [paper, §3.2][paper]
describes how question mentions were aligned with names or aliases. Lexical matches may be
unusually easy. This measures retrieval of a known edge from a small English trivia collection.
It cannot establish answer accuracy, private memory quality, safety or general QA performance.

Use JSON data only at commit `d16aae5149aaa25e43ff2a7bd00a06f280ca19b9`.
Before scoring, the structural survey counted 999 single-parse, single-edge, single-answer dev
questions after 1,451 direct dev/eval collisions. The stricter grouping below governs admission.

| File | Bytes | SHA-256 | Questions |
| --- | ---: | --- | ---: |
| [FreebaseQA-dev.json][dev] | 4656349 | `ec08abf2b0d89eca6eac02f6f5ae72f46211c256aadb51760e252eafce14e961` | 3,994 |
| [FreebaseQA-eval.json][eval] | 4660561 | `14d29d8180d2eaa44eda444debba08f292f42337e098e5b717455e462d278451` | 3,996 |

1. Verify files before use. Group all questions transitively by shared raw question, any
   topic entity MID or any topic name across both files. Ignore empty keys. Normalize text
   keys with NFC, case folding and whitespace collapse. Use separate key namespaces. Exclude
   every dev component touching eval. Use eval only for overlap counts and grouping.
2. Admit one parse, one relation (no `..`), one answer, nonblank question, IDs, subject,
   predicate and answer label. Trim NFC subject and choose the lexicographically first trimmed
   nonblank NFC answer name. Keep the original relation. Exclude all incompatible renderings
   of an edge or distinct edge identities mapping to one (subject, predicate). Deduplicate
   identical edges for ingestion, retain every admitted question and count each exclusion.
   Report residual shared predicates and answer IDs. Never use question text or alias lists
   in facts. Retain edge identity (subject MID, relation, answer MID) separately.
3. Require at least 600 questions and 400 subject/question groups. Below either count defer.
   Score every admitted dev question including misses against all dev facts. Publish aggregate
   transformations, counts and hashes only.

## Matched controls

Engineers can check the full path with a fresh private in-memory database per ingestion order.
Use Python 3.12.3, SQLite 3.45.1, no models, dimension 16 and a fixed UTC instant. Order edges
by SHA-256 of seed and canonical edge identity with seeds 301 and 853. Through `MemoryGate`
upsert each fact as tool-observed, enumerate current facts and recall the raw question at that
instant in one project with keyword-only top eight. Verify inventory and exact ordered returned
IDs against a stable reconstruction from `shared_words` and `fact_text`. Report whether the
observed order actually changed. Distinguish two runs of an identical order from a sensitivity
test. No episodes, updates, answer model, prompts, token truncation or network.

Compare the same eight slots with empty context, stable positive exact content-word overlap
and standalone SQLite FTS5 BM25 (`unicode61 remove_diacritics 2`, Morgan's `to_match_query`,
`ORDER BY rank, rowid`). Use identical fact text and observed order. Report Hit@1, Hit@8,
MRR@8 and nDCG@8 for the one gold edge. Hit@8 is also recall and all-evidence coverage.
Average the two orders within each question before taking means. Select the best mean nDCG
among controls. Dense or external comparisons need a separate matched and licensed setup.

## Stop rule

Reviewers can reject an insufficient change without using the confirmation set. For positive
primary overlap, the optimistic gold rank under any tie break is one plus the number of strictly
better primary scores. For a stable exact-word tie break, also keep ahead all preceding tied
rows whose exact overlap is at least the gold's. Ignore every possible demotion. A zero primary
score stays a miss. These bounds use gold labels and are never deployable rankings.

Reject if the tighter bound falls short of a 0.020 gain over the strongest control. Two points
correspond to moving about one in 18 questions from second to first, a meaningful minimum for
changing defaults on this proxy. Quantify paired uncertainty with 10,000 whole-component
bootstrap draws (seed 301, 95% percentiles, reselect the strongest control within each draw).
The point bound rules out the gain on this fixed panel irrespective of sampling uncertainty.

If feasible, freeze a separate benchmark-only candidate and predicate-label sensitivity test.
Require the same gain, a positive lower paired bound, no loss above 0.010 Hit@8 and positive
gain in both orders on development and then fresh eval. Require independent reproduction,
isolation, provenance, time and mixed recall checks before any product change. Limit each
screen run to one core, 512 MiB RAM, 100 MiB scratch and ten minutes. No provider costs.

[data]: https://github.com/kelvin-jiang/FreebaseQA/tree/d16aae5149aaa25e43ff2a7bd00a06f280ca19b9
[license]: https://creativecommons.org/licenses/by/4.0/
[paper]: https://aclanthology.org/N19-1028.pdf#page=3
[dev]: https://raw.githubusercontent.com/kelvin-jiang/FreebaseQA/d16aae5149aaa25e43ff2a7bd00a06f280ca19b9/FreebaseQA-dev.json
[eval]: https://raw.githubusercontent.com/kelvin-jiang/FreebaseQA/d16aae5149aaa25e43ff2a7bd00a06f280ca19b9/FreebaseQA-eval.json
