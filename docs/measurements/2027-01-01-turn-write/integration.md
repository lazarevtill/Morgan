# Combined review of 24 open changes

Reviewers can reconstruct this compatibility check from the [input manifest](combined.json).
It used main commit `9226100f5596468749b3f58f12690eca59c704ae`
and 24 proposed heads including the separate evidence-display change.
No PR was merged. Ascending and descending PR order produced the same files,
Git tree `8da8c256fe8753d39581e726ce8ef868d1684bdd`.
A separate single-parent commit of that tree ran [Ubuntu CI][ci] on Python 3.12.16.
It passed 3,139 tests and 10 subtests in 670.65 seconds, with seven skips
and two warnings. It left the PRs open and the deployment unchanged.

## A preview refresh refused once

Operators investigating unexpected refusals should retain the first result.
Ruff, format, mypy and Bandit passed. The 257-test local selection passed
256 and failed once in [the writer refresh assertion][line]. The error was
`Context preview no longer matches current evidence`. The same complete
selection then passed all 257. No time or authorization check changed.

The fixture has a single capture without source IDs. The [preview optimization][preview]
requires at least one direct source. Its shorter read path did not apply.
The first failure recorded no observation timestamps. Its cause remains
unknown. We found no reproducible data or permission change.

| Follow-up | Main | Preview PR | Combined |
| --- | ---: | ---: | ---: |
| [Transport repeats](observe.jsonl) passing | 8/8 | 8/8 | 8/8 |
| [In-process reader after revocation](revalidate.json) | 401 | 401 | 401 |
| Other-space writer | 403 | 403 | 403 |
| Authorized writer, fresh observation 1 µs earlier | Refuse | Refuse | Refuse |
| Authorized writer, same instant or 1 µs later | Pass | Pass | Pass |

The [transport observer](observe.py.txt) records only timing differences and
comparison flags. A separate 75-second [host sample](clock.json) recorded
two backward UTC steps of about 2.47 seconds. This is a plausible mechanism
for refusal. No step was observed between the two previews in the 24 repeats.
The [independent control](revalidate.py.txt) supplies three fixed observation
times to an in-process app. It verifies isolation, unchanged evidence and
strict ordering with no change to the system clock. Keep rejecting older
observations even on a host with an unreliable clock.

## Rebuild the tree

Engineers can validate the exact files without installing, merging or pushing.
Use Linux, Bash, Git 2.43 or later, the offline development environment and
a full checkout containing all [pinned inputs](combined.json). If some commits
are absent, fetch their exact IDs from the upstream repository first. Review
each revision before running it. The script creates temporary Git objects
and detached checkouts. It does not update a branch.

```bash
set -euo pipefail
umask 077
work=$(mktemp -d)
evidence=$PWD/docs/measurements/2027-01-01-turn-write
mapfile -t inputs < <(python -B - "$evidence/combined.json" <<'PY'
import json, sys
for ref in json.load(open(sys.argv[1]))["refs"]:
    print(ref["head"])
PY
)
test "${#inputs[@]}" -eq 24
base=9226100f5596468749b3f58f12690eca59c704ae
preview=cdfc4a73f4a7f1d213d389f94a960692a60ce61f
product=$base
for input in "${inputs[@]}"
do
  test "$(git rev-parse --verify "$input^{commit}")" = "$input"
  tree=$(git merge-tree --write-tree "$product" "$input")
  product=$(git -c user.name=Check -c user.email=review@example.test \
    commit-tree "$tree" -p "$product" -p "$input" -m "Local combination check")
done
test "$tree" = 8da8c256fe8753d39581e726ce8ef868d1684bdd
git worktree add --detach "$work/A" "$base"
git worktree add --detach "$work/B" "$preview"
git worktree add --detach "$work/C" "$product"
```

## Repeat the two checks

Reviewers can run these actual tests on private disposable data. The transport
test starts a loopback service for each case. The independent service check runs
in process. The original [wall-clock sampler][clock] uses CPU 7 and the tests
use CPU 6. Neither adjusts clock settings. The recorded transport times are
observations, so compare invariants and counts instead of exact durations.

```bash
run_check() (
  cd "$work/$1"
  shift
  home=$(mktemp -d "$work/home.XXXXXXXX")
  mkdir "$home/tmp" "$home/config" "$home/data"
  env -i HOME="$home" PATH="$PATH" TMPDIR="$home/tmp" XDG_CONFIG_HOME="$home/config" \
    MORGAN_DATA_DIR="$home/data" PYTHONNOUSERSITE=1 PYTHONPATH="$PWD" PYTHONHASHSEED=0 \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 6 python -B "$@"
)
for arm in A B C
do
  run_check "$arm" "$evidence/revalidate.py.txt" > "$work/$arm.json"
  cmp "$evidence/revalidate.json" "$work/$arm.json"
done
taskset -c 7 python -B "$work/A/docs/measurements/2026-12-31-team-evidence/clock.py" \
  > "$work/clock.json" &
sample=$!
block=0
for order in 'A B C' 'C B A' 'B C A' 'A C B' 'C A B' 'B A C' 'A B C' 'C B A'
do
  block=$((block+1))
  for arm in $order
  do
    run_check "$arm" "$evidence/observe.py.txt" "$arm" "$block" >> "$work/observe.jsonl"
  done
done
wait "$sample"
echo "$work"
```

## Check outcomes and run the local selection

Maintainers can use these final assertions to detect refused refreshes or changed
content. If any assertion fails, keep the raw observations. The selection runs
inside the combined checkout and expands the recorded filenames there.

```bash
python -B - "$work/observe.jsonl" <<'PY'
import json, sys
from collections import Counter
rows = [json.loads(s) for s in open(sys.argv[1])]
assert Counter(r["arm"] for r in rows) == {"A": 8, "B": 8, "C": 8}
for r in rows:
    assert all(r[k] for k in ("passed", "current", "root", "references", "included", "namespace")), r
    assert r["previews"] == 2 and r["utc_us"] >= 0, r
PY
mapfile -t selection < <(python -B - "$evidence/combined.json" "$work/C" <<'PY'
from glob import glob
import json, sys
for pattern in json.load(open(sys.argv[1]))["local"]["selection"]:
    matches = sorted(glob(pattern, root_dir=sys.argv[2]))
    assert matches
    print(*matches, sep="\n")
PY
)
test "${#selection[@]}" -eq 26
run_check C -m pytest -p no:cacheprovider -o tmp_path_retention_policy=failed \
  -q --tb=short "${selection[@]}"
for arm in A B C
do
  git worktree remove "$work/$arm"
done
```

[ci]: https://github.com/lazarevtill/Morgan/actions/runs/53096612802
[line]: https://github.com/lazarevtill/Morgan/blob/9226100f5596468749b3f58f12690eca59c704ae/tests/integration/test_team_context_revalidation.py#L223
[preview]: https://github.com/lazarevtill/Morgan/blob/cdfc4a73f4a7f1d213d389f94a960692a60ce61f/morgan_brain/team_artifacts.py#L241-L278
[clock]: ../2026-12-31-team-evidence/clock.py
