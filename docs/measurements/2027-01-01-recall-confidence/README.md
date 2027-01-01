# A reported zero is different from absent confidence

MCP client authors can use this check to tell whether a compact recall result
preserves fact metadata. On [main][base], zero was absent from all nine
affected results. The [change][fix] keeps all nine numbers. An episodic
record without confidence still omits the key. Confidence is reported
metadata. It does not establish that a statement is true.

| Hypothesis | Owner | Baseline | Candidate | Dataset | Quality delta | Cost delta | Security | Independent reproduction | Decision | Evidence | Next step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Test confidence for presence | MCP recall | `9226100f` | `441e2565` | Two synthetic panels, 42 results | Zero preserved on 0/9 → 9/9 | +45 SDK bytes per restored value | Scope, support, reopen and refusal checks passed | CPU 9 reproduced both panels | Accept for review | [Receipts](receipts.json) | Keep the zero and unset regression test |

## What changed

Adapter maintainers can compare the [frozen contract](protocol.md) with the
[checker](check.py). Full recall, facts and evidence already retained zero.
Compact recall selected several optional fields by truthiness. The change
tests confidence separately for a non-null value. The other fields keep
their existing inclusion rules and order.

Each row covers one pass per arm. The first two rows reproduced independently
on CPUs 4 and 9. The last two are integration checks on CPU 4, using the
ordering from [#193][order] and the compact layout from [#198][layout].
The byte counts cover SDK recall results including text and structured
content. Each comparison uses its own layout before and after the change.

| Layout | Split | Queries | Omitted zeros | Positive values retained | Unset values omitted | Bytes before → after |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| SDK 1.30.0 | Development | 4 | 4 → 0 | 12 | 4 | 16,616 → 16,796 |
| SDK 1.30.0 | Confirmation | 6 | 5 → 0 | 13 | 4 | 22,085 → 22,310 |
| Compact | Development | 4 | 4 → 0 | 12 | 4 | 14,144 → 14,288 |
| Compact | Confirmation | 6 | 5 → 0 | 13 | 4 | 19,310 → 19,490 |

Normalizing only the missing zeros gave identical ordered digests within
each pair. Tool discovery matched throughout. We checked the CLI command's
JSON payload in process, direct dispatch and SDK text and structured
content. The held-out panel included a historical predecessor and successor
with 800 and 801 characters of full content. The compact layout added 36
bytes per zero. The results describe fidelity on controlled cases.
They do not measure answer quality, usage frequency or client costs.

## Lifecycle controls

Reviewers can inspect a separate [archived fixture](cf-offpanel.py.txt).
It exercised cutoffs one microsecond before, at and after a fork and a source
revision, including a UTC−07:00 representation. Inactive and conflicted
support excluded the facts from recall. Exact evidence still described
their support and branches. Named and all-project reads kept the other
owner out. The same checks ran again after reopening.

Per pass, 13 zero values were absent on main and present as numbers on
the candidate. All 18 positive values, 22 unset records and four refused
calls behaved as expected. The database and WAL file digests matched
before and after reads. These repeated observations overlap in scope.
We count them separately from the two panels.

## Replay on Linux

Benchmark engineers should use a full clone with the recorded commits,
[development dependencies](../../../CONTRIBUTING.md) and the [versions](receipts.json)
from the original WSL Ubuntu run on a Ryzen AI Max+ 395. Run from the repository
root in Bash. The block builds disposable worktrees, verifies both combined
tree IDs, isolates every database and checks the recorded counts and hashes.
It leaves the output folder for inspection. Set aside 100 MiB of scratch space.

After the original comparison, the checker switched to explicit checks
that remain active with Python optimization. The shell verifies the clean
revision on both sides of each call. The [isolation test][isolation] sets
a lowercase database override and verifies the database SQLite actually
opens. Direct runs now use only explicit Morgan settings, including the
database path. The receipt records all three checker versions. No original
counts, normalized hashes or product code changed.

The supplemental fixture is archived verbatim. It uses the checkout name
to select its expected result and writes to the supplied data directory.
Use the isolated command below. Never give it an existing memory directory.

```bash
set -euo pipefail
evidence=$PWD/docs/measurements/2027-01-01-recall-confidence
work=$(mktemp -d)
base=9226100f5596468749b3f58f12690eca59c704ae
fix=441e256540d06c1a9bea133bf9d5ca2469e45055
compact=b5709419f027e7b9d1703b4859bd98c8b1a13af0
order=ab7a10b319ca3e6760e5cc8fec8109b8c01dcf99
git worktree add -q --detach "$work/cf-main" "$base"
git worktree add -q --detach "$work/cf-fix" "$fix"
git worktree add -q --detach "$work/compact-main" "$compact"
git worktree add -q --detach "$work/compact-fix" "$compact"

combine() {
  git -C "$work/$1" -c user.name=Replay -c user.email=replay@example.invalid \
    merge -q --no-edit --no-ff "$2"
}
combine compact-main "$order"
combine compact-fix "$order"
combine compact-fix "$fix"
test "$(git -C "$work/compact-main" rev-parse 'HEAD^{tree}')" = \
  4a0d02470a210fac08de8c015ef975ee12faabc8
test "$(git -C "$work/compact-fix" rev-parse 'HEAD^{tree}')" = \
  6659c1e56aa3f3a62230bb1a3a381c44f7fc5e9e

run() (
  cd "$work/$1"
  dir=$(mktemp -d "$work/data.XXXXXXXX")
  shift
  head=$(git rev-parse --verify HEAD)
  state=$(git status --porcelain)
  test -z "$state"
  if test "$1" = "$evidence/check.py"; then
    set -- "$@" --revision "$head"
  fi
  env -i PATH="$PATH" HOME="$dir" MORGAN_DATA_DIR="$dir" XDG_CONFIG_HOME="$dir" \
    TMPDIR="$dir" PYTHONPATH="$PWD" PYTHONHASHSEED=0 \
    timeout 60 taskset -c "$cpu" python -B "$@"
  state=$(git status --porcelain)
  test -z "$state"
  test "$(git rev-parse --verify HEAD)" = "$head"
)

(
  cd "$evidence"
  sha256sum --check <<'HASHES'
9ca10ad9fd80ec04daa2d4f077ae0f1aa87f0ea17755bedea9b0075d02cd1b96  check.py
fff0c4eed8f1d5678cf21da6cace69398d0bafa7b28bf64ee42ea795f8d85085  cf-offpanel.py.txt
HASHES
)
for cpu in 4 9; do
  for split in dev held; do
    for arm in main fix; do
      run "cf-$arm" "$evidence/check.py" "$split" > "$work/$cpu-$split-$arm.json"
      if test "$cpu" = 4; then
        run "compact-$arm" "$evidence/check.py" "$split" --compact \
          > "$work/compact-$split-$arm.json"
      fi
    done
  done
done
for arm in main fix; do
  run "cf-$arm" "$evidence/cf-offpanel.py.txt" > "$work/extra-$arm.json"
done
python -B - "$evidence" "$work" <<'PY'
import json, sys
from pathlib import Path
src, work = map(Path, sys.argv[1:])
receipt = json.loads((src / "receipts.json").read_bytes())
extra = receipt["supplement"]
def check(ok):
    if not ok:
        raise SystemExit("Replay differs")
for i, arm in enumerate(("main", "fix")):
    counts, digest = json.loads((work / f"extra-{arm}.json").read_bytes())
    check(digest == extra["normalized_sha256"])
    check(counts == {k: extra["per_pass"][k] for k in ("zero", "positive", "unset")})
    for block in receipt["blocks"]:
        for cpu in block["cpus"]:
            prefix = "compact" if block["compact"] else str(cpu)
            stem = f"{prefix}-{block['split']}-{arm}"
            got = json.loads((work / (stem + ".json")).read_bytes())
            head = got.pop("head")
            if prefix != "compact":
                check(head == receipt[("control", "candidate")[i]])
            expected = dict(block)
            del expected["cpus"]
            for field in ("omissions", "recall_bytes"):
                expected[field] = block[field][i]
            check(got == expected)
print("All confidence receipts matched")
PY
for name in cf-main cf-fix compact-main compact-fix; do
  git worktree remove "$work/$name"
done
echo "$work"
```

[isolation]: ../../../tests/unit/test_recall_confidence_replay.py
[base]: https://github.com/lazarevtill/Morgan/blob/9226100f5596468749b3f58f12690eca59c704ae/morgan_brain/surfaces/cli/payloads.py
[fix]: https://github.com/lazarevtill/Morgan/commit/441e256540d06c1a9bea133bf9d5ca2469e45055
[order]: https://github.com/lazarevtill/Morgan/pull/193
[layout]: https://github.com/lazarevtill/Morgan/pull/198
