# Combined review of 29 open changes

Maintainers can use the [pinned list](combined.json) to check compatibility
with main `9226100f5596468749b3f58f12690eca59c704ae`. It includes the separate
evidence display PR and excludes [draft #218][draft] and this report. The
review does not authorize merging. The [prior check][prior] preserves an
earlier intermittent preview failure.

## Which files ran

Reviewers should distinguish the first combined tree from the subsequent
[receipt correction][repair]. Ascending and descending PR order produced
the same Git tree in each check.

| Inputs | Tree | Verification |
| --- | --- | --- |
| Original 29 heads | `5a8aeb0c4aee72a45c7a20404fd48b44237bb961` | [Combined Ubuntu run][combined], 3,176 tests passed in 698.44 s, seven skipped, two warnings, ten subtests passed |
| Replace only #219 with `88eebec0` | `028cdcffec9eb8447c59e43df684e7771debd3fc` | Eight evidence files changed. Identical Morgan and tests trees. [PR-only Ubuntu run][updated], 2,926 tests passed, seven skipped |

On the first tree 307 local tests passed in 25.73 seconds. Ruff checks,
formatting, mypy and Bandit passed. The combined commit was a single-parent
snapshot for testing. It did not validate every PR's commit history.
A [separate PR scan][scan] flagged six module checksum entries in #219.
Two reviewers compared the original driver literals and JSON values directly
with the Git blob for the public source file. All six matched its SHA-256.
The revised archive labels module names and hashes separately and recovers
all five historical files byte for byte. The unchanged PR scan passed.
The second combined tree was reconstructed locally. We did not rerun the
full Ubuntu suite on that exact documentation revision.

## Rebuild both trees

Engineers can run this block in a full Git checkout with the recorded commits
available and Git 2.43 or later. Fetch missing IDs from the upstream repository.
Run from the root. Only temporary Git objects are created. No branch moves.

```bash
python -B - <<'PY'
import json, subprocess
from pathlib import Path
p = Path("docs/measurements/2027-01-01-quac-hybrid/combined.json")
m = json.loads(p.read_bytes())
fix = m["after_archive_repair"]
def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()

assert len(m["refs"]) == 29
for repaired in (False, True):
    for order in (m["refs"], reversed(m["refs"])):
        current = m["base"]
        for row in order:
            head = fix["head"] if repaired and row["pr"] == fix["pr"] else row["head"]
            assert git("rev-parse", "--verify", head + "^{commit}") == head
            tree = git("merge-tree", "--write-tree", current, head)
            current = git("-c", "user.name=Check", "-c", "user.email=review@example.test",
                          "commit-tree", tree, "-p", current, "-p", head, "-m", "Local check")
        assert tree == (fix if repaired else m)["tree"]
        assert git("rev-parse", current + ":morgan_brain") == fix["package"]
        assert git("rev-parse", current + ":tests") == fix["tests"]
        print(tree)
PY
```

[draft]: https://github.com/lazarevtill/Morgan/pull/218
[prior]: https://github.com/lazarevtill/Morgan/blob/77f048ee745edd019ccb1b64c1bc40307aa543d3/docs/measurements/2027-01-01-turn-write/integration.md
[repair]: https://github.com/lazarevtill/Morgan/blob/88eebec03da7ec0521482fa1aad0cc52d46105e6/docs/measurements/2027-01-01-import-preview/replay.md#verify-the-original-split-receipts
[combined]: https://github.com/lazarevtill/Morgan/actions/runs/53105906330
[scan]: https://github.com/lazarevtill/Morgan/actions/runs/53105871292
[updated]: https://github.com/lazarevtill/Morgan/actions/runs/53106618575
