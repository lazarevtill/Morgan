# Can release notes label a two-snapshot handoff?

Benchmark maintainers should count independent cases before testing retrieval. A Node.js
release summary can identify a deprecation through its pull request (PR). An engineer
looking up that change needs the notice in the next snapshot and its previous state,
or a justified absence in the older snapshot. This screen scores no retriever and
changes no Morgan behavior.

## Frozen sources

Reproducers should pin the [Node.js repository][src] at three tags.
Use `doc/api/deprecations.md` and the project LICENSE at each tag. Use
`doc/changelogs/CHANGELOG_V14.md` through `CHANGELOG_V22.md` from v22.14.0.
The [Node.js contributors' MIT terms][license] cover the project's own files.
Keep each license with the corresponding files. Exclude third-party packages.
Fetch only Markdown and license text, at most 9,000,000 bytes in total.
Keep source text local. Distribute only counts, hashes and reproduction instructions.

| Snapshot | Publication day | Project license |
| --- | --- | --- |
| [v14.0.0][s1] | 2020-04-21 | [MIT][l1] |
| [v18.0.0][s2] | 2022-04-19 | [MIT][l2] |
| [v22.14.0][s3] | 2025-02-11 | [MIT][license] |

These are document observations at day precision. A later release branch can
document a different state. The [version history][changes] supplies a query and
its date. No YAML field is used to infer the date a behavior actually changed.
The [explicit revision contract][revision] allows a correction to hold at an
effective cutoff. It cannot tell us when a reader first knew about it.

## Case construction before ranking

Dataset reviewers should reject a case with ambiguous evidence. Identify each
notice by its DEP code in a level-three heading and retain its published Type.
Use one Type family per notice, ignoring parentheses that qualify the same family.
Keep revocation separate. Reject duplicate codes within a snapshot. Take PR links
from the notice's change block only. Read the three snapshots as plain text.

- For each linked PR, use release commit bullets with matching official PR links.
  Require a dated release after the first snapshot through the third. Strip commit
  hashes, links and trailing author fields. Drop unsafe or ambiguous parses, direct
  DEP or PR identifiers and contact details. Keep no author or query text in outputs.
- Normalize titles by case folding and splitting punctuation. Collapse repeated
  titles on the same PR. Quarantine a title shared by different PRs. For each PR
  select the earliest dated surviving title, breaking ties by normalized text.
  The same PR can never count twice.
- Compare the snapshots surrounding that day, including the day in the later
  snapshot. Require one linked DEP across the source pool and the same link
  in the later notice. Require a Type there. If an earlier notice exists, require
  its Type too. Count cases separately for changed Type, unchanged Type and
  absent earlier notices. Absence calls for abstention on the earlier side only.
  Keep all notices in the retrieval corpus, including those without a query.
- Group the PR and DEP nodes of the matched pool into connected components,
  including ambiguous links before restricting to single-DEP queries. Group equal
  normalized notice headings across codes too. Ignore components with no surviving
  case. Sort by SHA-256 of the sorted labels of each component, joined by LF.
  Assign even positions from zero to development and odd positions to confirmation.

## Admission rule

Research leads should **defer** the handoff comparison unless each panel has at
least 30 independent components, at least ten components with prior evidence and
at least one component in each of the three categories. Thirty components limit
the weight of any one family to 3.34% under equal group weighting. The category
checks ensure the task includes both continuity and absence. They give no power
for subgroup claims. Do not change the tags or split after scoring eligibility.

For an admitted dataset, freeze a separate retrieval protocol before any ranking.
Compare independent searches at both cutoffs to following explicit family links,
including the same joins in SQLite. Count complete source pairs and correct abstentions.
[TEMPO][tempo] motivates checking support across periods. This screen uses no text
or examples from that benchmark.

[src]: https://github.com/nodejs/node
[s1]: https://github.com/nodejs/node/blob/v14.0.0/doc/api/deprecations.md
[s2]: https://github.com/nodejs/node/blob/v18.0.0/doc/api/deprecations.md
[s3]: https://github.com/nodejs/node/blob/v22.14.0/doc/api/deprecations.md
[l1]: https://raw.githubusercontent.com/nodejs/node/v14.0.0/LICENSE
[l2]: https://raw.githubusercontent.com/nodejs/node/v18.0.0/LICENSE
[license]: https://raw.githubusercontent.com/nodejs/node/v22.14.0/LICENSE
[changes]: https://github.com/nodejs/node/blob/v22.14.0/doc/changelogs/CHANGELOG_V22.md
[revision]: ../../REVISION_CLIENT.md
[tempo]: https://aclanthology.org/2026.emnlp-main.291/
