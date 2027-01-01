# A named intermediate decision must keep its place

Handbook reviewers should **revise** the first candidate
`d8f7933cb4bc453b02d1c219734a9d36ef571d0f`.
It passed all three [initial panels](protocol.md) and all 116 service
checks, with eight [receipt files](first.sha256) identical on two
detached checkouts. An independent reviewer then demonstrated an
uncovered regression. The original confirmation is now a regression set.

## Counterexample and boundary

Maintainers can reproduce the failure with accepted files a.md, c.md,
b.md in that order. Each uses its plain decision ID as its title.

| ID | Effective | Supersedes | Text |
| --- | --- | --- | --- |
| ORCHID | 2025-01-01 | None | timeout retry procedure |
| CEDAR | 2025-01-03 | ORCHID, BEECH | Current rules |
| BEECH | 2025-01-02 | ORCHID | Intermediate rules |

With `timeout retry in Beech`, ORCHID leads the raw ranking. On
`d046439ec52519357627ae08ec51989b933b0056`, BEECH's title comes
first in the answer. The first candidate puts CEDAR's metadata there.
The exemption for a named decision did not protect it when another hit
inserted its replacement first.

Protect a uniquely named, already matching successor within that
ancestor's reachable set. Preserve the best matching passage. Do not
promote unrelated names, insert an unmatched named document, relax
literal key priority or change the ranking of historical answers.
Do not infer a unique intention from multiple explicit names, names
differing only in case or ambiguous punctuation. Check these
separately. Changing global name parsing is outside this proposal.

## Fresh comparison

Benchmark engineers should freeze the new driver before scoring. Use
real Markdown splitting, lexical fallback, a fixed UTC date after all
adoptions and neutral filenames. Use the example graph for development.
For confirmation use two disjoint four-document families with fresh
names and prose. Both end at D. One is a diamond plus A → D. The
other is a chain with all three transitive shortcut edges. Keep both
families unseen until the updated development checks pass.

Cross every file order with two layouts (title and body together, or a
title and a separate matching section), increasing or identical dates,
and limits 1 and 8. Add a fixed unrelated decision named A to detect
global promotion of the English article. Ask six questions per case.
Use ordinary root prose, root prose plus a mixed-case intermediate
name, that plain name alone, a literal incident, prose with that incident
and prose containing the article. Keep the exact counterexample as
a separate control if adding an incident would change the text.

This gives 288 development and 2,304 confirmation requests. Compare
main, the first candidate and the revision. Use the full graph and raw
matched sections to specify the answer independently. A named request
must lead with its best matching passage, an incident with the literal
hit and ordinary root prose with the unique terminal replacement.
Retain the unrelated article hit in its prior position relative to the
substantive family. Verify exact citation and metadata, matching
passages, no repeated section and identical first hits at both limits.

## Decision

Validators should require all specified answers on both panels, a strict
gain on named requests over the first candidate and ordinary requests
over main. Reproduce all prior candidate successes on the original
panels and service controls. Require independent execution from the
same commit. Keep all failures. A scope, lineage or compatibility
regression blocks acceptance. Use the original resource limits and
make no claims about general relevance or timing.
