# Stop after every distinct query word has matched

Maintainers should keep [the original results](results.md) separate from this revision.
C failed the [additional veto](collision-protocol.md) on both CPUs. The stem `user`
matched many identifiers. A stopped at the first hit while C kept testing the same term.
The mean rose 30.80% and 30.70%, and p95 rose 27.31% and 25.72% on that cell.

## One revision

Reviewers can check D against the same ordered response contract. Keep C's four-code-point
groups, skip query terms already matched and return immediately once every query term has
matched. A shorter term may match multiple words. A single fact word may still satisfy
multiple query terms. Keep the scorer local to one query and its matched set local to one
fact. Test partial matches, reuse, short terms and collisions. No ranking changes.

First rerun every veto cell with A and D, plus `user userzzzz` over 16 facts with 128
identifiers each. This second term shares a group and never matches. Apply the same
limits on both CPUs. A veto ends this revision without opening new timing panels.

## Independent confirmation

Benchmark engineers should retain [all primary gates](protocol.md), schedules, paired
uncertainty, guards and resources. Compare A, B and D. D is the only eligible candidate.
Require the full 20% saving against A and incremental 10% against B with their original
confidence and compatibility checks on every panel and each CPU. Never select B here.

1. Reuse the original development fixture as a regression test after the veto. Verify the
   original ordered answers. Freeze the selection before confirmation.
2. Run a synthetic confirmation with seed 19793 using the original generator.
3. Independently confirm on 48 additional public questions against the same 944 facts.
   Exclude all components represented by the earlier 48 questions. Sort remaining queries
   by SHA-256 of compact UTF-8 JSON `[19793,question_id]`. Keep the first in each group
   until 48 are selected. Use 19793 for the corresponding small-scope controls.

The exported second public input is 131,506 bytes with SHA-256
`f61818a00eb55be3a48461e292a30a8513257d17cc2e46e27a93af40fdb67320`.
The query array digest is
`bf6edc0210aa1d49398ed779fc096b400e98e901764d525782fb05af36a58bb5`.
These queries are new to the timer. All development questions were used in the
[ranking study][ranking]. The synthetic template is also familiar. No inference, answer
quality or cross-hardware conclusion follows. Keep the old drivers unmodified and
publish the exact changes to run D. Stop after one revision on these workloads.

[ranking]: https://github.com/lazarevtill/Morgan/pull/203
