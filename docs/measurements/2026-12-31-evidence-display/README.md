# Distinguishing fact intervals in CLI evidence

CLI readers can use the displayed query time, fact interval and quoted successor ID
to distinguish an open fact from a closed one or a scheduled replacement. A successor
can take effect later. The command neither fetches it nor declares the fact active.

| Hypothesis | Owner | Baseline | Candidate | Dataset | Quality delta | Cost delta | Security | Independent reproduction | Decision | Evidence | Next step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| X, show temporal fields | CLI | `f2d8857` | `b714767` | Three histories × four cutoffs | 1 → 12 distinct displays | 660 → 1,849 UTF-8 bytes | Same JSON and warnings | All 12 displays reproduced | Accept for review | [Baseline](baseline.json), [candidate](candidate.json) | Review shared quoting in proposal previews |

## Checks and limits

Reviewers can compare the [frozen criteria](protocol.md) with the rendered strings.
The candidate showed all 12 starts, eight ends, four successors and nine explicit
cutoffs. Bytes sum the 12 strings before JSON serialization. These synthetic checks
measure neither reader comprehension nor speed.

In the [independent CLI check](independent.json), 18 successes and two expected errors
gave the same aggregate JSON digest on both revisions. The candidate showed 11/11
explicit cutoffs, 12/12 starts, 5/5 ends and 4/4 successors. Both versions preserved
warnings for conflicted, inactive and unsupported evidence. Positive support labels and source
ID lists remain available in JSON and absent from the human display.

We rejected `c03aa83` because U+E0061 and U+E006 followed by the digit 1 rendered
identically. The shared [quoting helper](../../../morgan_brain/surfaces/cli/render.py)
now emits JSON surrogate pairs for nonprinting supplementary characters. This also
affects proposal previews. The independent fixture lost non-ASCII strings in transfer.
A [separate Unicode check](unicode.json) verified five distinct IDs, five round trips
and unchanged wire bytes. Both independent receipts are supplemental observations.
The candidate passed 134 focused tests including proposal and history checks. At
`7b8d33a` with main `cc91292`, the same tests, display bytes and CLI observations matched.

## Reproduce the twelve displays

Engineers can compare both files byte for byte from the repository root with the
[development dependencies](../../../CONTRIBUTING.md). The [observer](observe.py) used
Ubuntu on WSL2, Python 3.12.3 and SQLite 3.45.1, CPU only, with embeddings disabled.
The observer uses only explicit fixture settings and defaults, never ambient Morgan
configuration, so each history stays in its own temporary database.

```bash
set -eu
record=$PWD/docs/measurements/2026-12-31-evidence-display
work=$(mktemp -d)
git worktree add --detach "$work/baseline" f2d8857d41928d60f456461b61afdf7f076c91cc
git worktree add --detach "$work/candidate" b7147678e8390bd42068b44dce79254304c2de20
for tree in baseline candidate; do
  (
    cd "$work/$tree"
    PYTHONPATH=$PWD python -B "$record/observe.py" > "$work/$tree.json"
  )
  cmp "$record/$tree.json" "$work/$tree.json"
  git worktree remove "$work/$tree"
done
echo "$work"
```
