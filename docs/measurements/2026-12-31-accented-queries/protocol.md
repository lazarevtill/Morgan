# Preserve SQLite word boundaries in decomposed names

Search maintainers can test whether the [keyword compiler][fts] splits a single indexed
term into fragments. [Python word characters][py] exclude combining accents. SQLite's
[unicode61 tokenizer][sqlite] accepts certain combining marks inside a token. For example,
a decomposed spelling of München currently produces the two alternatives Mu and nchen.
Keeping just those marks inside words might restore top hits without changing ordinary
requests or requiring an index rebuild. [Earlier compiler work][prior] changed general
ranking policy. We preserve term order, repetitions and OR semantics.

[fts]: ../../../morgan_brain/memory/store/fts.py
[py]: https://docs.python.org/3.12/library/re.html#regular-expression-syntax
[sqlite]: https://sqlite.org/fts5.html#unicode61_tokenizer
[prior]: ../2026-12-25-fts-query-quality.md

## Data and independence

Benchmark engineers should use the [CLDR 47.0.0 release][cldr] of the Unicode Consortium,
commit `16f6b8578ba5fe98959034706f337674f816fc3f`, with its [Unicode License v3][license].
Download the license with the four `territories.json` files. Do not redistribute these
files in Morgan. Read territory entries under each locale's display names.

[cldr]: https://github.com/unicode-org/cldr-json/releases/tag/47.0.0
[license]: https://raw.githubusercontent.com/unicode-org/cldr-json/16f6b8578ba5fe98959034706f337674f816fc3f/LICENSE

| Panel | Locale | SHA-256 |
| --- | --- | --- |
| Development | fr | `1d3958a3bc424d7793956edb9cd4cc0ab59555b058798494e85e4be17ade454a` |
| Development | pt | `00ed17b43b0e82c3fa8e241fff0a0e961d7d625160f635a6bf7d58a7e52ca549` |
| Confirmation | cs | `f0273a12952a3680bc1cc86b6f0e6852b4cb3f482823084e76d54b5614a1f39d` |
| Confirmation | vi | `26444cc1ce7ea0d8a088a5017172ff17b8e0d241b8701cf228d142a1c1a3c8d0` |
| License | All | `220ba0e1c43b99530d2d5bdb892a99dca0989414f51ab695ecd90163eaa1ec3b` |

Include every nonempty name with a code of two uppercase ASCII letters, including
special codes. Within a locale all codes for the same NFC case-folded name are relevant.
Keep every code as a distractor. Exclude confirmation queries if either the canonical
name or its SQLite token sequence in either form occurs in development. Count overlaps,
name collisions, shared codes and all excluded queries. Use each locale and code once
in the primary denominator. The holdout tests different languages and names, while
many geographic entities recur. No filtering by results.

## Comparison

Engineers should insert one note per code in lexical code order into independent
locale databases. Read both [NFC and NFD][forms] spellings against both storage forms.
Use project-scoped keyword-only `MemoryGate.recall` at eight slots, a fixed UTC clock,
a single synthetic owner, no facts and no embeddings. Compare the following policies.

[forms]: https://www.unicode.org/reports/tr15/

1. Main `98c49391e0e689aca86d11352760b2f4be01a54f` with unmodified query compilation.
2. Main with the query normalized to NFC before compilation, the simpler alternative.
3. Keep only the combining marks that unicode61 folds as word continuations during
   extraction. Preserve the actual text, OR policy, repetition and parameter binding.
4. Direct SQLite with the same columns, content, insertion order, tokenizer and rank
   limit. Extract reference terms using a temporary FTS5 table and `fts5vocab(instance)`
   in offset order. Quote each term and preserve duplicates. A whole phrase changes
   multiword OR semantics and is unsuitable as the primary control.

## Decision before scoring

Reviewers should require at least five percentage points higher NFD query Hit@1 over
main on each split. This equates to one additional exact name per 20 queries even
including unaccented names. Average both storage forms per query. Resample whole codes
across locales and storage forms with replacement 10,000 times, seed 301, and require
a positive paired lower bound at sorted index 249. Report index 9749 as the upper bound.
Show Hit@8, MRR@8, empty results, changed rankings, single and multi-token outcomes.
These are exact-name queries with synthetic normalization changes, not natural questions.

Require no lost incumbent top hits on any form pair, no primary deficit against the
NFC alternative, unchanged ordered ranks on unaffected requests and zero scope or
lifecycle regressions. Check direct SQLite agreement and explain differences.
Prefer a simpler policy if it also passes all controls. Stop before confirmation on
development failure. Repeat independently on the same machine.

Verify U+0300 to U+036F in the native vocabulary. The expected continuations are
0300–0304, 0306–030C, 030F, 0311, 031B, 0323–0328, 032D–032E and 0330–0331.
Compare stripping those marks on the small controls. Check composed and decomposed
Hangul, Cyrillic and Greek separately along with Hindi, unsupported marks, standalone
marks, punctuation, quoted operators, duplicate words, fragment distractors, foreign
owners and projects, explicit revisions, restart and a deterministic hybrid control.
Do not claim SQLite equates every canonical variant.

Use Python 3.12.3, SQLite 3.45.1, sqlite-vec 0.1.9 and Unicode 15.0.0 on Ubuntu WSL2
with hash seed zero. Use CPUs 4 and 9 on a Ryzen AI Max+ 395 for separate runs, one
CPU per process, 256 MiB, 25 MiB scratch and five minutes per split per run.
Also check the small controls on native Windows. No model, service, index migration
or new dependency. No answer quality, speed or prevalence claim.
