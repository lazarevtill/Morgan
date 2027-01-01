# When should a lexical reader return nothing?

Retrieval engineers can use this study to screen a confidence rule on a known
section. Does the share of query words covered by two passages, weighted by
local inverse document frequency (IDF), improve abstention at nearly fixed
answerable evidence recovery? Freeze this test before downloading inputs.
The code baseline is Morgan `9226100f5596468749b3f58f12690eca59c704ae`.

## Data and independence

Auditors should use the [original QuAC distribution][quac], the
[validation JSON][download] and [Choi et al.][paper]. Verify 8,929,167 bytes
and the SHA-256 from the [archived manifest][hash] before parsing.

```text
09e622916280ba04c9352acb1bc5bbe80f11a2598f6f34e934c51d9e6570f378
```

The download page states [CC BY-SA 4.0][terms]. The [2018 datasheet][sheet]
lists MIT instead. Use the download terms. Keep the data local and publish
only code, hashes and aggregate results. This is a retrieval variant.
There is no leaderboard submission or generated answer.

Preserve all 1,000 section dialogues and 7,354 questions. Remove only the
terminal `CANNOTANSWER` marker and preceding separator from indexed text.
Retain original character offsets. Link sections transitively by identical
normalized article title or identical normalized section text. Normalize
each with NFKC, case folding and collapsed whitespace. Keep connected
components together. Sort by decreasing question count and then ascending
SHA-256 of UTF-8 `quac-301/` plus the component's smallest dialogue ID.
Greedily assign each group to the smaller split by question count, breaking
ties in favor of development. Freeze the assignment digest and counts
before scoring. Stop on duplicate question IDs or a dataset mismatch.

## Labels and windows

Benchmark authors should use only the human votes in `answers`. A strict
majority of `CANNOTANSWER` is a negative. Other turns stay positive. Retain
ties, disagreements and malformed spans in denominators. Count bad offsets
or mismatched text as unusable annotations. Never search for a replacement
offset. Keep any positive without a usable span as a miss. Never include
the original teacher answer as an extra vote.

Split each section at the starts of consecutive groups of 100 non-whitespace
runs. The first window starts at character zero and the last ends at the
cleaned length. Keep internal whitespace. Each arm may return at most two
distinct windows. A positive succeeds if their union covers one whole
valid reference span. Adjacent windows may jointly cover a span. A negative
succeeds only on an empty response. Report one-window and two-window success,
the oracle ceiling and answers that need a boundary crossing.

## Retrieval and calibration

Maintainers should use the prior question, a space and the current question.
Use only the current one on turn one. Repeat with current-only as a diagnostic.
Hide titles, answers, dialogue acts, references and future turns. Each call
sees only the selected section. This simulates a reader after source selection.

1. Include no retrieval and the first two windows without ranking.
2. Use Morgan's actual handbook lexical ranking with blank path and heading,
   no metadata and no model. Verify the reconstructed top BM25 score against
   the existing score order before applying any exact-key precedence.
3. Use an independent SQLite FTS5 index per section, default unicode61 and
   BM25. Combine distinct case-folded word terms with quoted OR. Use the
   negative of SQLite's rank for higher-is-better comparisons. Break ties
   by source order in both arms.

Compare no cutoff with four cutoffs applied to each order. A query with no
hits always returns nothing. Keep both results if the score reaches the
threshold. Otherwise withhold both.

- Negated one-based turn number, to test whether position alone explains the gain.
- Top raw BM25 relevance in that order, before reciprocal rank fusion.
- The fraction of distinct query words found in the union of the two windows.
- The same fraction with weights `log((N + 1) / (df + 0.5))`, where N is
  the number of windows in this section and df counts windows containing
  the word. Use df zero for unseen words. Weight every query word in the
  denominator. Use sorted distinct Morgan `WORDS` on case-folded text for
  both fractions. Score an empty vocabulary as zero. No stop list or stems.

Enumerate all distinct attainable development thresholds, including never
and always withholding. Define balanced utility as the mean of positive
success and negative success. Each cutoff may lose at most two percentage
points of positive success against its own raw ranking. Maximize balanced
utility within that limit. Break ties by higher positive recovery, then
lower threshold. Freeze each winning cutoff separately.

## Decision and resource limits

Reviewers should evaluate the contextual Morgan IDF rule against the
strongest raw, position, raw-score and unweighted control on either engine
under the same history. Include SQLite with IDF as a further rival for
any Morgan-specific claim. Report current-only controls separately.

Require at least ten percentage points more correct abstentions than raw
Morgan, at most two points lost positive recovery against the stronger
raw engine, and five points more balanced utility than the best simple
control. Five points means roughly ten points of specificity if coverage
is unchanged. This is a screen for meaningful improvements over a simpler
rule in a constrained task. Stop at development if any gate fails. Do not
open confirmation scores, select a new query policy or retune the budget.

If development passes, apply the same gates with frozen cutoffs to unseen
components. Require a positive 95% paired percentile lower bound on
balanced improvement. Resample whole components with replacement 10,000
times using seed 301. Recompute the strongest frozen rival in each draw.
Report strata by first and later turns, disputed votes, sections with at
most two windows and longer sections. Include both raw counts and rates.
Retain actual query counts, returned windows and words, false returns and
successful evidence hits among returned answers. Count retrieval only.

Use Python 3.12.3, SQLite 3.45.1, hash seed zero, one CPU per execution,
512 MiB RAM, 40 MiB of scratch per execution and ten minutes per split.
Reserve an additional 9 MB for the public file. Use no live inference,
embedding downloads, external evaluators or private data. Require an
independent run on a separate checkout. Any leak across splits or sections
invalidates the run. A positive result would still need transfer to a
separate handbook before changing product behavior.

[quac]: https://quac.ai/
[download]: https://s3.amazonaws.com/my89public/quac/val_v0.2.json
[hash]: https://huggingface.co/datasets/allenai/quac/blob/a2a4f46f4a6ad02897cc098d0b6c70cafa2b8ae2/dataset_infos.json
[paper]: https://aclanthology.org/D18-1241/
[terms]: https://creativecommons.org/licenses/by-sa/4.0/
[sheet]: https://quac.ai/datasheet.pdf
