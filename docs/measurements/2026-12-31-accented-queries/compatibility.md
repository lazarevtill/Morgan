# Compatibility gate for underscores and a fresh confirmation

Search reviewers should reject `27299ab` as submitted. After the [first
protocol](protocol.md) passed on CLDR, two reviewers found a boundary regression
independently. SQLite separates words at underscores. Python counts them as word
characters. When a decomposed accent touches an underscore, putting the whole string
in quotes turns two alternatives into a phrase. For example, the three rows
`Cafe near station`, `Cafe in Paris`, `Paris` all disappear for `Cafe\u0301_Paris`.
The first public confirmation now serves as a regression panel for any revision.

## Admission before opening new data

Implementers may keep the existing split for terms containing an underscore. An
unrelated identifier must not disable the fix on a second word in the same query.
Keep all other constraints, including quoting, 25 supported continuations and no
change in stored data or scope. Do not attempt general underscore tokenization.

With every supported mark M, cover `x_MY`, `xM_Y`, `x_MMY`, `xMM_Y`, repeated
underscores, edge underscores and a mix with an unsupported mark. Check separate
notes for x, Y, adjacent and separated x and Y, and fused xY. Preserve both
single-word witnesses where the old compiler offers both and preserve `x_Y`.
Test quoting and repetition, scope, revisions, restart and the hybrid control on
Linux and Windows. Fail on any regression. Repeat the two original panels and
require the original gates independently on each before using fresh queries.

## New paired comparison

Benchmark engineers should use Spanish and Turkish as one new panel from the same
[CLDR 47.0.0 commit][src]. Only file sizes and hashes were collected before this
amendment. Use the same license, version checks, budgets and scoring. The six
input files are pinned. Freeze the runner and product commits before reading the
new language data. Do not replace a locale or tune on this panel.

| File | SHA-256 |
| --- | --- |
| es.json | `3fc689e846a0d691972bcd8b94116423da420a1587a9984eefec8f626a44c26f` |
| tr.json | `0f3d474d0d1b94d956b4a2d6dd749358317383ef462e39c1ee0c084f47909d0d` |

Exclude queries matching **any** French, Portuguese, Czech or Vietnamese name or
SQLite token sequence in either form, including previously excluded queries.
Keep all 263 codes where available as distractors. Count exclusions, collisions
and shared codes. Defer if a locale contributes no eligible names or if fewer
than 100 distinct codes remain overall. This requires at least 100 resampling
units for a new comparison. Reuse the original bootstrap, seed and decision
thresholds, including at least five points of gain on this panel alone.
Require the new panel and both replays to pass independently on CPUs 4 and 9.
Preserve the negative control if the boundary correction fails.

[src]: https://github.com/unicode-org/cldr-json/tree/16f6b8578ba5fe98959034706f337674f816fc3f
