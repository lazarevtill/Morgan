# Keyword lookup for names with combining accents

Search maintainers can use this comparison to decide which accents should continue
a word. For a decomposed spelling of München, the original compiler searches for
`Mu` or `nchen`. SQLite indexes one word. The [revision][fts] lets SQLite fold its
25 supported combining marks within ordinary words. Terms containing underscores
keep their old boundaries. Stored text, embeddings and database schemas are unchanged.

| Hypothesis | Owner | Baseline | Candidate | Dataset | Quality delta | Cost delta | Security | Independent reproduction | Decision | Evidence | Next step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| U2/U3, keep folded accents within words | Retrieval | `98c4939` | `27299ab` → `88362d6` | CLDR 47, six locales | Fresh Hit@1 +15.36 points | No index rebuild, latency unmeasured | Scope, revisions and restart passed | CPU 9 matched all panels | Reject U2, accept U3 for review | [Protocol](protocol.md), [amendment](compatibility.md) | Estimate frequency in public natural queries |

## Exact-name results

Reviewers can check the [development](u3a-dev-score4.json), [regression](u3a-holdout-score4.json)
and [fresh](u3b-holdout-score4.json) scores against the paired rankings below.
A query is one public CLDR name in decomposed form (NFD). It runs twice, against
composed (NFC) and decomposed storage. The two runs always agreed on first hits.
The paired interval resamples whole territory codes 10,000 times, retaining both
storage forms and every eligible locale.

| Panel | Names / codes | Hit@1 before → after | Change, points (95% interval) | Hit@8 | MRR@8 | nDCG@8 | Empty |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| French, Portuguese | 526 / 263 | 786 → 1,052 of 1,052 | +25.29 (21.29–29.28) | 814 → 1,052 | .759 → 1 | .763 → 1 | 224 → 0 |
| Czech, Vietnamese | 327 / 189 | 504 → 654 of 654 | +22.94 (18.24–27.83) | 540 → 654 | .792 → 1 | .800 → 1 | 86 → 0 |
| Spanish, Turkish | 267 / 183 | 452 → 534 of 534 | +15.36 (10.99–19.85) | 468 → 534 | .859 → 1 | .863 → 1 | 62 → 0 |

With one relevant note per name, Hit@8 also measures complete evidence recall.
The supplementary nDCG@8 averages `1/log2(1+rank)` for a hit and zero for a miss.
On the new panel, 62 empty searches and 20 wrong first hits became correct.
Spanish went from 152/190 to 190/190 and Turkish from 300/344 to 344/344.
Single-token hits went from 198/260 to 260/260 and multi-token hits from 254/274
to 274/274. No incumbent first hit was lost across any query or storage form.
Composed queries already returned every name first.

| Panel | Prior names and tokens excluded | Tokens alone excluded | Ordered lists changed, all form pairs | Rankings |
| --- | ---: | ---: | ---: | --- |
| Development | 0 | 0 | 344 / 2,104 | [Main](u3a-dev-main4.json) · [Revision](u3a-dev-candidate4.json) |
| Regression | 162 | 37 | 240 / 1,308 | [Main](u3a-holdout-main4.json) · [Revision](u3a-holdout-candidate4.json) |
| Fresh | 202 | 57 | 106 / 1,068 | [Main](u3b-holdout-main4.json) · [Revision](u3b-holdout-candidate4.json) |

Each locale kept 263 notes. Czech and Vietnamese retained 184 and 143 query names.
Spanish and Turkish retained 95 and 172 after excluding matches to **all four**
earlier locales. Every eligible code recurred from development. No two names in
one locale had the same canonical key. There were no changes to unmarked queries.
These data measure exact names with controlled spelling changes. Natural question
quality, answer grounding, prevalence and performance on other scripts remain open.

[fts]: ../../../morgan_brain/memory/store/fts.py

## Why the first patch failed

Engineers changing query compilation need controls beyond public names.
Direct SQLite and normalizing the whole query to NFC tied both patches on CLDR.
Yet NFC rerouted decomposed Cyrillic, Greek and Hangul searches and failed six
of the 24 [synthetic checks](controls.py). Removing just the 25 marks tied on
the 24 result sets but lost the original spelling inside quoted terms.
[Main](control-base.json) matched 12 of 24. The [revision](control-final.json)
matched all 24, including explicit history, separate users and projects,
reopening, and a hybrid search using fixed synthetic vectors.

Python treats an underscore as part of a word. SQLite treats it as a separator.
The first patch joined the alternatives in `Cafe\u0301_Paris` inside one quoted
phrase, losing all three valid matches. The [boundary test](boundary.py)
covers 539 queries with both singleton witnesses, adjacent words and
distractors. [Main](u3-edge-base.json) missed 75 result sets, the [first
patch](u3-edge-rejected.json) missed 326 and the [revision](u3-edge-final.json)
missed none. The revision and main produced the same respective results on
Linux and native Windows (Python 3.12.10, SQLite 3.49.1). A term with an underscore
can still miss an accented identifier. A separate word in the same request
gets the fix.

## Replay from a full Git checkout

Benchmark engineers can check all 42 hashes in [the manifest](sha256.json) using
the [pinned inputs and environment](protocol.md), [development dependencies][dev]
and the [Bash replay](replay.sh). It downloads the Unicode license and six public
JSON files to a temporary directory. Use a full clone containing both runner
commits. No provider, downloaded model or private data is required.

```bash
bash docs/measurements/2026-12-31-accented-queries/replay.sh
python -B -m pytest -q tests/unit/memory/store/test_fts.py tests/unit/test_accented_queries.py
```

The replay reads [the earlier runner][prior] for `u2` (rejected) and `u3a` (revised).
The [amended runner][runner] uses `u3b` for the repeated development and fresh
Spanish/Turkish panel. Each file ending in 4 or 9 identifies the pinned CPU.
A separate validator on the same host rebuilt the SQLite rankings, exclusions
and intervals. Every result agreed after removing the CPU field. In each case
the four concatenated lists of two-letter IDs are ordered by query form then
storage form, NFC first. The script leaves its outputs in the printed directory.
The synthetic replay includes the two negative controls even though they fail the
proposed product criteria.

[dev]: ../../../CONTRIBUTING.md
[prior]: https://github.com/lazarevtill/Morgan/blob/cd41dbe296922e9ca84d4f6c5f2394d104a0ac75/tests/benchmarks/accented_queries.py
[runner]: ../../../tests/benchmarks/accented_queries.py
