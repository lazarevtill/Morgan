# Which decision comes first in a handbook answer?

Team maintainers can use these comparisons to review [the ordering fix][pr].
**Accept the last revision for review.** When a policy supersedes both its
original and an intermediate policy, a one-result query can now show the
latest replacement. A question naming an older decision can still retrieve
the matching passage. This result applies to explicit reviewed links.
It says nothing about inferring which policy is current from prose.

## Why file order mattered

Reviewers can follow this example through the [original protocol](protocol.md).
All three policies took effect before the query. Only ORCHID contains the
requested words. CEDAR explicitly supersedes both ORCHID and BEECH.

```mermaid
flowchart LR
  A[ORCHID] --> B[BEECH]
  A --> C[CEDAR]
  B --> C
```

With files ordered ORCHID, CEDAR, BEECH, the original walk discovered
CEDAR before BEECH, then reversed that order. It added the first
replacement even when none of its words matched. BEECH appeared first
and CEDAR could be omitted entirely. Reordering files changed the answer.

The fix orders reachable adopted decisions by date and their existing
topological position. Before returning any sections, it selects the best
matching passage for each decision and any needed opening. This keeps
each matched branch's own replacement eligible. A uniquely named match
within that branch has priority. Case aliases in the space block this
special priority. Literal keys and historical requests keep their own rules.

## Results by panel

Engineers can compare the paired requests below and [replay all revisions](replay.md).
Each cell counts correct requests. A dash means the driver did not run on
that revision. Each confirmation was used once for a decision, then kept
as a regression check. The panels include repeated permutations of the
same graphs. They are not a random sample of team questions.

| Panel | Requests | Main | First | Second | Final |
| --- | ---: | ---: | ---: | ---: | ---: |
| Replacement order | 96 | 48 | 96 | 96 | 96 |
| Branches | 2,160 | 1,584 | 2,160 | 2,160 | 2,160 |
| Original confirmation | 384 | 192 | 384 | 384 | 384 |
| Named decisions | 288 | 216 | 240 | 288 | 288 |
| Named confirmation | 2,304 | 1,536 | 1,920 | 2,304 | 2,304 |
| Unrelated name | 48 | 24 | — | 0 | 48 |
| Unrelated name confirmation | 384 | 64 | — | 0 | 384 |
| Service responses | 116 | 100 | 116 | 116 | 116 |

The final revision passed all 5,780 requests. Two additional counterexamples
checked at both limits are outside the table. At limit one, the original
confirmation moved from 96/192 to 192/192. A caller with the complete graph
tied the final code on all three original graph panels. Sorting by date
alone got 72/96, 2,064/2,160 and 288/384. Dates cannot settle same-day
dependencies. Ordering one branch can also displace another's replacement.

## Why two passing versions were revised

Maintainers should keep the two rejected revisions as controls. Initially
a reviewer asked about an intermediate decision by name. Then the reviewer
combined that name with the article “a” and an unrelated policy named A.
Each test had passed in isolation. Combining them exposed the global name
check. The final comparison limits that check to reachable matches.

| HYPOTHESIS | OWNER | BASELINE | CANDIDATE | DATASET | QUALITY DELTA | COST DELTA | SECURITY | INDEPENDENT REPRODUCTION | DECISION | EVIDENCE | NEXT STEP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Put replacements first | Handbook | [Main][main] | [First][first] | Original graphs | +192 confirmation successes, displaced BEECH when named | One bounded read | Stable controls unchanged | Eight files matched | REVISE | [First](first.sha256) | Protect the explicit name |
| Give a unique match priority | Handbook | First | [Second][second] | Named intermediate | +384 confirmation successes, lost the combined article case | Same response limit | Unrelated name changed priority | Ten files matched | REVISE | [Named](named.md) and [hashes](named.sha256) | Check each branch |
| Restrict name priority to the family | Handbook | Second | [Final][final] | Two new four-node graphs | +384 confirmation successes, +320 over main | No extra reads or model calls | 100 controls stable and 16 responses corrected | Twelve files matched | ACCEPT for review | [Family](family.md) and [hashes](family.sha256) | Review [#223][pr] |

## Integrity and limits

Operators should use this matrix to distinguish the checked contract from
claims requiring a live deployment. The tests used isolated synthetic spaces.
A local clock adjustment produced a negative elapsed reading in one replay.
Timing was outside the decision. No latency or relevance gain is inferred.

| Property | Verified by the [service fixture](service.py.txt) |
| --- | --- |
| Scope | Two spaces with identical IDs and different pinned content. Twelve expected denials, including unauthenticated, write-only, wrong-space and revoked access. |
| Provenance | Exact Git commit, path, heading, lines, text and direct replacement metadata. Uncommitted edits stayed out. |
| Time | UTC boundaries with offsets, future and unadopted decisions, unknown ends, historical withholding and direct listings. |
| Lifecycle | Valid reload, cyclic replacement refused with prior state retained, restart and grant removal across restart. |

The original graphs score ordered payloads. The name panels check the full
ordinary and article order. For named and incident requests they check
the leading passage, retained matches, exact citations and no duplicates.
Each service trial used an offline embedding stub. These checks do not
cover model ranking quality, delivery to other tools or recall of already
exported information after revocation.

Both operators used separate checkouts on the same host. Replaying the
published recipe matched all 30 comparisons. The [submitted revision][head]
also matched every final receipt. It adds only a guide edit to the final
measured code. The original, named and family receipts reuse identical
earlier files where the output did not change.

[pr]: https://github.com/lazarevtill/Morgan/pull/223
[main]: https://github.com/lazarevtill/Morgan/commit/d046439ec52519357627ae08ec51989b933b0056
[first]: https://github.com/lazarevtill/Morgan/commit/d8f7933cb4bc453b02d1c219734a9d36ef571d0f
[second]: https://github.com/lazarevtill/Morgan/commit/6345b05fee8535385c067001484f22a56a80be04
[final]: https://github.com/lazarevtill/Morgan/commit/676fb13b0ca3a33b3139f1f10212696d9249437e
[head]: https://github.com/lazarevtill/Morgan/commit/be0e3015211d45d71efd1760e6e0cc13f27e4b83
