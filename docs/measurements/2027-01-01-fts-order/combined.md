# Compatibility of 39 proposed revisions

Reviewers can use the [manifest](combined.json) to identify exactly which changes
passed together. It pins 39 PRs from [#188][first] through [#229][last] on main
`d046439ec52519357627ae08ec51989b933b0056`, including the revised [import preview][reader].
Combining them in ascending and descending PR order produced the same tree,
`b9686904e53b9cedaf3cce1b30556f6d5541b4f3`.

The [Ubuntu run][run] tested temporary commit
`7573ba8366f0e41da274c863a7d6423019f08d02` on Python 3.12.16.
It passed 3,189 tests and ten subtests in 700.10 seconds, with seven skips and
two warnings. The local selection passed 917 tests in 83.96 seconds. Ruff passed
and verified formatting on 558 files. Mypy checked 135 source files. Bandit
reported zero issues. The manifest lists the local commands and test selection.

The snapshot changed no PR or main branch. Each PR still requires its own review.
The results cover only the pinned revisions. This report and the experimental
keyword order are outside the snapshot.

## Check the later documentation correction

Maintainers can trace why a second tree appears in the manifest. The tested
snapshot included [#219][archive] at `632f7143`. Its [later change][change] at
`ad10a7e1` removed one blank line from the preview protocol. Substituting that
revision alone produced `00b06e5d5448dd87e47c485525a3bc3e195b263e` in both
orders. The package and tests kept their original tree IDs. The full combined
suite ran only on the first tree.

## Rebuild the trees

Reproducers can verify both orders and the package and test hashes after the
temporary branch is retired. Use Git 2.43 or newer and Python with assertions
enabled. Start at the root of a full clone containing this report and every
pinned commit. Fetch missing PR history first. The script creates Git objects
without moving refs or modifying the working tree.

```bash
python -B - <<'PY'
import json
import subprocess
from pathlib import Path

def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()

m = json.loads(Path("docs/measurements/2027-01-01-fts-order/combined.json").read_bytes())
heads = {row["pr"]: row["head"] for row in m["refs"]}
assert len(heads) == len(m["refs"]) == 39
later = m["later_check"]
assert later["pr"] in heads
for trial in (m, later):
    if trial is later:
        heads[later["pr"]] = later["head"]
    for reverse in (False, True):
        current = m["base"]
        for pr in sorted(heads, reverse=reverse):
            head = heads[pr]
            assert git("rev-parse", "--verify", head + "^{commit}") == head
            tree = git("merge-tree", "--write-tree", current, head)
            current = git("-c", "user.name=Check", "-c", "user.email=review@example.test",
                          "commit-tree", tree, "-p", current, "-p", head, "-m", "Local check")
        assert tree == trial["tree"]
        for folder, key in (("morgan_brain", "package"), ("tests", "tests")):
            assert git("rev-parse", current + ":" + folder) == m["local"][key]
        print(tree, current)
PY
```

The first column is the reproducible tree ID. The second identifies a local
commit whose timestamp may vary. Use a detached checkout of either commit
for the first tree to repeat the [standard checks](../../../CONTRIBUTING.md).

[first]: https://github.com/lazarevtill/Morgan/pull/188
[last]: https://github.com/lazarevtill/Morgan/pull/229
[reader]: https://github.com/lazarevtill/Morgan/pull/218
[archive]: https://github.com/lazarevtill/Morgan/pull/219
[change]: https://github.com/lazarevtill/Morgan/commit/ad10a7e1e62df5de1948f15d5bb8fec116764e6c
[run]: https://github.com/lazarevtill/Morgan/actions/runs/53120736707
