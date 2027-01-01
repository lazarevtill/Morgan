# Can dense prefix groups or small scopes reverse the saving?

Performance reviewers should apply this additional veto before accepting the selected
scorer. The [original comparison](protocol.md) tests collisions against only one port
identifier per fact. An independent review noted that C builds groups even in empty
projects and keeps visiting terms after a hit. A can stop at the first prefix match.
This check can only block adoption. It cannot rescue a failed comparison or select B.

## Workload and decision

Reproducers should keep A and C, the same fixed primary clock, keyword-only retrieval,
validation and eight slots. Use a fresh synthetic database per worker. Include zero facts,
one fact with 1, 64 and 128 distinct identifiers, and 16 facts with 128 identifiers each.
A fact has its own subject, predicate `lists` and identifiers `user0000` onwards in
its object. Ask `user`, `user profile`, and the full exact identifier list. Use 128
identifiers in the empty-scope query. Require identical full replies and abstentions.

Run eight alternating AC and CA pairs of fresh workers per CPU with hash seeds 0, 301,
0, 301 in each order. Use four warmups then 24 measured gate calls per cell. Retain
all monotonic nanosecond samples. Compare medians of block means and block nearest-rank
p95s separately. A metric vetoes C if the increase in the same cell exceeds **both**
10% and 0.1 ms per call on both CPUs. The absolute bound avoids rejecting a useful change
over a few microseconds of empty-scope overhead. Report all one-sided failures too.

The extension follows development and the first confirmation run. It was fixed before
measuring these cases. It uses no evaluation labels, other models or user data. Apply
the same 600-second and 512 MiB caps per CPU. A failure requires a new design.
