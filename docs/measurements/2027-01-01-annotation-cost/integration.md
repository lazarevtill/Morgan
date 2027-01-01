# Compatibility of 30 open proposals

Maintainers can check how the reviewed changes fit together using the
[pinned heads](combined.json). The test snapshot used main
`d046439ec52519357627ae08ec51989b933b0056`, included [#188][evidence]
and excluded [draft #218][draft]. The test snapshot confers no merge
approval. It predates the follow-up on handbook decision ordering.

## What ran

Reviewers can compare this tree with the [last reconstruction][prior].
The only additional runtime change was the [limit correction][limit].
It added four tests. Main already included the public QASC controls.
Ascending and descending PR order produced the same tree
`976a3221d625992a054dfa6b33ef095a3c143042`.

The [Ubuntu suite][run] passed 3,180 tests and ten subtests in 546.26 s
with seven skips and two warnings. Locally, 513 focused tests passed in
50.99 s. Ruff checks, formatting, mypy and Bandit passed. The [individual
PR run][single] for the limit correction passed 2,933 tests, with seven
skips. These results apply to the exact inputs only. The combined commit
is a temporary single-parent test snapshot. The individual submissions
still require their own reviews.

## Reproduce the tree

Engineers can run the following in a full Git checkout at this report.
Use Git 2.43 or later. Fetch any missing commits first. The script only
creates temporary Git objects and prints each tree and its local commit.
Commit IDs vary with the replay time. Use either printed commit in a
detached worktree for the [standard checks](../../../CONTRIBUTING.md).

```bash
python -B - <<'PY'
import json, subprocess
from pathlib import Path
m = json.loads(Path("docs/measurements/2027-01-01-annotation-cost/combined.json").read_bytes())
def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()

assert len(m["refs"]) == len({r["pr"] for r in m["refs"]}) == 30
for order in (m["refs"], reversed(m["refs"])):
    current = m["base"]
    for row in order:
        head = row["head"]
        assert git("rev-parse", "--verify", head + "^{commit}") == head
        tree = git("merge-tree", "--write-tree", current, head)
        current = git("-c", "user.name=Check", "-c", "user.email=review@example.test",
                      "commit-tree", tree, "-p", current, "-p", head, "-m", "Local check")
    assert tree == m["tree"]
    for folder, key in [("morgan_brain", "package"), ("tests", "tests")]:
        assert git("rev-parse", current + ":" + folder) == m["local"][key]
    print(tree, current)
PY
```

[evidence]: https://github.com/lazarevtill/Morgan/pull/188
[draft]: https://github.com/lazarevtill/Morgan/pull/218
[prior]: https://github.com/lazarevtill/Morgan/blob/09a12e72a20a19061796f3f58d7e002c9272d73b/docs/measurements/2027-01-01-quac-hybrid/integration.md
[limit]: https://github.com/lazarevtill/Morgan/pull/221
[run]: https://github.com/lazarevtill/Morgan/actions/runs/53110122397
[single]: https://github.com/lazarevtill/Morgan/actions/runs/53109750520
