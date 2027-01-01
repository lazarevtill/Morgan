# Does a bare decision ID lead to useful evidence?

Handbook maintainers can use this result to decide whether to change the order of literal hits.
**Reject server promotion.** It put the declaring file first for every tested ID. On the public
sample a client could do just as well, and readers still got no passage from the declaring file.
This study leaves Morgan unchanged.

| HYPOTHESIS | OWNER | BASELINE | CANDIDATE | DATASET | QUALITY DELTA | COST DELTA | SECURITY | INDEPENDENT REPRODUCTION | DECISION | EVIDENCE | NEXT STEP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Promoting the declaration improves bare ID lookup | Handbook retrieval | A, literal ranking | C, server promotion | 2 × 48 synthetic families and 57 adapted AIPs | +4.35 pp on 46 cited IDs, zero public passage gain | Extra scan, unchanged model inputs, latency unknown | 40 service controls matched | CPU 9 matched 12 hashes | REJECT | [Public scores](public.json) and [replay](replay.md) | Test access to cited passages |

## What the rankings compare

Reviewers can use the [protocol](protocol.md) to distinguish file identity from passage access.
A (`9226100f5596468749b3f58f12690eca59c704ae`) lets mentions in paths, headings and bodies
compete with declarations. The client promotes the first declaring hit within A's top 20,
the largest service read. C (`42b69f21849797682009afae116d9ea069231065`) survives here only
as an [archived patch](candidate.patch.txt).

C scans declarations for a unique case-insensitive match within the space, only for undated,
trimmed, bare ASCII keys. It promotes the file's first literal hit and can recover a hit from
before reranking if the file dropped out. A direct map of declarations in the space found
every file on both panels and the public sample. That control measures identity alone.

## Public transfer check

Teams evaluating cross-references can use the [public plan](public.md) and
[file hashes](manifest.json) to check how far the synthetic results transferred.
The [original 60-file request](requested.json)
was incomplete. The pinned Git tree lacked `0184.md`, `0185.md` and `0190.md`. Before public
scoring, the [inventory amendment](inventory.md) at `1d3945e29bfa65b480cd9e45115ca53e0d94a8d2`
froze all 57 available files without replacements.

Google's API Improvement Proposals supplied 657 sections in one space. Filenames and bodies
stayed intact. We replaced front matter with synthetic `AIP-N` declarations derived from file
IDs and a uniform `proposed` status. These labels say nothing about Google's review decisions.

Both file orders gave the same [lexical results](public.json). Only AIP-159 and AIP-217 moved
from second to first. All declaring files were already in A's first three results.

| Targets | A Hit@1 | Client Hit@1 | C Hit@1 | Document MRR@20, A to C |
| --- | --- | --- | --- | --- |
| Referenced by another file | 44/46 | 46/46 | 46/46 | 0.9783 to 1 |
| Unreferenced | 11/11 | 11/11 | 11/11 | 1 to 1 |
| All | 55/57 | 57/57 | 57/57 | 0.9825 to 1 |

Even perfect ordering could gain only 4.35 percentage points on referenced IDs, below the
five-point requirement. A, client and C each returned substantive text from the declaring file
for **0/57** IDs at limits 1, 3 and 20, excluding metadata and headings alone. Four undeclared
references stayed unchanged and a guaranteed absent key returned nothing. This fixed sample
cannot estimate how often real users encounter competing mentions.

## Synthetic results by file order

Benchmark engineers can compare [development](dev.json) and [confirmation](held.json) without
pooling repeated queries. Each row counts 48 superseded IDs, eight per condition. Fixtures vary
successor references, repeated mentions, headings, filenames, moves and crowded rankings.
Half of the files declare the ID only in metadata. The other half repeat it in a titled passage.

The first three counts are document Hit@1. The difference and 95% interval are C minus A
in percentage points, paired by family with 10,000 bootstrap draws per row and seed 301.
The last column counts first hits in titled sections with body text from the declaring file.
Hybrid uses a constant embedding. Reverse adds a fixed reranker that reverses the order.

| Panel | Files | Mode | A | Client | C | Gain | 95% interval | Passage Hit@1, A to C |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dev | normal | lexical | 0 | 40 | 48 | 100.00 | 100.00 to 100.00 | 0 to 0 |
| dev | normal | hybrid | 14 | 47 | 48 | 70.83 | 58.33 to 83.33 | 0 to 0 |
| dev | normal | reverse | 29 | 47 | 48 | 39.58 | 27.08 to 54.17 | 19 to 23 |
| dev | reversed | lexical | 0 | 40 | 48 | 100.00 | 100.00 to 100.00 | 0 to 0 |
| dev | reversed | hybrid | 17 | 41 | 48 | 64.58 | 50.00 to 77.08 | 0 to 0 |
| dev | reversed | reverse | 29 | 41 | 48 | 39.58 | 25.00 to 54.17 | 19 to 21 |
| held | normal | lexical | 0 | 48 | 48 | 100.00 | 100.00 to 100.00 | 0 to 0 |
| held | normal | hybrid | 21 | 48 | 48 | 56.25 | 41.67 to 70.83 | 0 to 0 |
| held | normal | reverse | 22 | 48 | 48 | 54.17 | 39.58 to 68.75 | 16 to 23 |
| held | reversed | lexical | 0 | 48 | 48 | 100.00 | 100.00 to 100.00 | 0 to 0 |
| held | reversed | hybrid | 18 | 48 | 48 | 62.50 | 47.92 to 75.00 | 0 to 0 |
| held | reversed | reverse | 22 | 48 | 48 | 54.17 | 39.58 to 68.75 | 14 to 21 |

C cleared all synthetic document thresholds. The client missed up to eight files in development
and tied C on every confirmation row. In lexical and hybrid modes, passage Hit@3 and MRR@20
also stayed unchanged. Only the reverse reranker showed first-passage gains. The client matched
C on passage scores. These results do not establish a general passage benefit.

## Service checks and limits

Operators can inspect the [fixture](guard.py.txt) and compare [A](guard-a.json) with
[C](guard-c.json) to see what the service checks covered. Thirteen reads exercised one key,
`KIT-61`, across two spaces with overlapping IDs, spelling variants and Git reloads. The declaring
file came first on 0/13 reads with A and 13/13 with C. All 40 controls matched, including
ambiguous and missing keys, incidents, mixed queries, historical cutoffs, denied and revoked
access, and retention of the old pin after a failed reload.

The fixture checked source, commit, path, heading, line range, exact text and supersession.
Ranking checks preserved citation fields, relative order apart from promotion and displacement,
prefixes at 1, 3, 8 and 20, and embedding and reranker call inputs. Independent replay on CPU 9
matched all 12 hashes from CPU 4 on the same host. No live model, latency or answer quality
was measured. A future test should require a useful cited passage and recheck access and
effective dates before returning it.
