# Compatibility of 47 proposed revisions

Reviewers can use the [manifest](combined.json) to identify the revisions tested together.
It pins all 47 open PRs at collection, from [#188][first] through [#237][last], against
main `d046439ec52519357627ae08ec51989b933b0056`. Ascending and descending PR order
both produced tree `417e73b2671acd318ca0b85cf62973c754d0bf25`. No change to main or any
of the proposed heads was needed.

## Test results

For maintainers assessing interactions, the [Ubuntu job][job] passed **3,210 tests and ten
subtests** in 687.30 seconds on Python 3.12.16, with seven skips and two warnings. It ran
on temporary commit `401b4ff6eedb34711349651a269968a5fd9ae59d`. The local selection passed
956 tests in 136.41 seconds on Python 3.12.3 under WSL2. Ruff checked formatting on
559 files and passed lint. Mypy passed on 135 source files. Bandit found no issues.

The combined tree also reproduced all seven stored outputs below byte for byte. These
exercise [strict answer handling][strict], [dispatch and direct reads](README.md) and
[72 lifecycle controls](lifecycle.md). We did not repeat timing on the combined tree.
The results cover the listed revisions only. Each PR still needs its own reviews and
checks. This report and the experimental revocation fixture are outside the snapshot.

## Rebuild either way

Reproducers can recover the tree after the temporary branch is retired. Start in a full
clone containing this report, the pinned PR heads and their history. Fetch any missing
commits first. Use Git 2.43 or newer and Python with assertions enabled. These commands
write local Git objects without moving refs or changing any tracked files.

```bash
python -B - <<'PY'
import json
import subprocess
from pathlib import Path

def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()

m = json.loads(Path("docs/measurements/2027-01-01-turn-dispatch/combined.json").read_bytes())
heads = {row["pr"]: row["head"] for row in m["refs"]}
assert len(heads) == len(m["refs"]) == 47
for reverse in (False, True):
    current = m["base"]
    for pr in sorted(heads, reverse=reverse):
        head = heads[pr]
        assert git("rev-parse", "--verify", head + "^{commit}") == head
        tree = git("merge-tree", "--write-tree", current, head)
        current = git("-c", "user.name=Check", "-c", "user.email=review@example.test",
                      "commit-tree", tree, "-p", current, "-p", head, "-m", "Local check")
    assert tree == m["tree"]
    for folder, key in (("morgan_brain", "package"), ("tests", "tests")):
        assert git("rev-parse", current + ":" + folder) == m["local"][key]
    print(tree, current)
PY
```

The first column is the tree ID. The second is a local commit ID that varies with the
clock. Use a detached checkout of either local commit to rerun the
[standard checks](../../../CONTRIBUTING.md). For the local subset, append the literal
`local.selection` entries from the manifest to
`python -B -P -m pytest -q -p no:cacheprovider -o tmp_path_retention_policy=none --tb=short`
in Bash with glob expansion enabled.

## Replay the seven outputs

For engineers verifying the combined behavior, set `COMBINED` to that detached checkout.
Start in this report's checkout with LF line endings, the [same environment](README.md#reproduction)
and a fresh private temporary directory. The strict answer receipts come from [#236][prior].

```bash
set -euo pipefail
pvt=$(mktemp -d)
export HOME="$pvt" TMPDIR="$pvt" XDG_CONFIG_HOME="$pvt" MORGAN_DATA_DIR="$pvt/data"
d=$PWD/docs/measurements/2027-01-01-turn-dispatch
cd "$COMBINED"
test "$(git rev-parse 'HEAD^{tree}')" = 417e73b2671acd318ca0b85cf62973c754d0bf25
prior=$PWD/docs/measurements/2027-01-01-structured-records
export PYTHONPATH=$PWD PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for p in dev confirmation; do
  python -B -P "$d/chat.py.txt" "$p" B | cmp - "$d/chat-B-$p.json"
  python -B -P "$d/reads.py.txt" "$p" | cmp - "$d/reads-$p.json"
  python -B -P "$prior/completion.py.txt" "$p" | cmp - "$prior/completion-fix-$p.json"
done
python -B -P "$d/lifecycle.py.txt" | cmp - "$d/lifecycle.jsonl"
```

[first]: https://github.com/lazarevtill/Morgan/pull/188
[last]: https://github.com/lazarevtill/Morgan/pull/237
[strict]: https://github.com/lazarevtill/Morgan/pull/234
[prior]: https://github.com/lazarevtill/Morgan/pull/236
[job]: https://github.com/lazarevtill/Morgan/actions/runs/53199404383/job/164742817379
