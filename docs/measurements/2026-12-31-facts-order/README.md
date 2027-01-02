# Bounded MCP facts across UTC offsets

MCP maintainers should sort by recording instant before applying the page limit.
On each split, sorting timestamp strings gave the wrong facts on 12 of 25 mixed-offset
requests. For example, 18:00 at UTC+09:00 precedes 10:00 UTC by one hour. Sorting by
instant kept the newer fact and preserved the original offset in the response.

| Hypothesis | Owner | Baseline | Candidate | Dataset | Quality delta | Cost delta | Security | Independent reproduction | Decision | Evidence | Next step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E2, sort by recording instant | MCP | String sort `cc91292` | Stable instant sort `5e19cde` | Two synthetic histories, UTC and mixed offsets | 30/50 → 50/50 exact pages per split | One parse per populated row | Scope, provenance and counts matched | CPU 9 matched both splits | Accept for review | [Protocol](protocol.md), [hashes](sha256.json) | Review timestamp parsing separately |

## Which records changed

Reviewers can compare ordered IDs against integer microsecond ranks assigned before formatting.
Each split used two databases with the same 64 facts. Five scopes crossed with limits 1, 2, 7,
50 by default and 200 gave 25 requests per database. Counts below refer to requests.

| Split | UTC exact, both | Mixed wrong membership | Mixed wrong order only | Mixed exact | CPU 4 receipts |
| --- | --- | --- | --- | --- | --- |
| Development, 6203 | 25/25 | 12 → 0 | 8 → 0 | 5 → 25 | [Main](e2-dev4-main.json), [candidate](e2-dev4-candidate.json) |
| Held out, 9151 | 25/25 | 12 → 0 | 8 → 0 | 5 → 25 | [Main](e2-holdout4-main.json), [candidate](e2-holdout4-candidate.json) |

All four nonempty scopes lost expected IDs at limits 1, 2 and 7. Larger limits kept all IDs
in the wrong order. Empty results stayed empty. Checks covered the personal default, project
and subject filters, explicit cross-project reads and another owner's records. Full CLI
hashes matched across revisions. The first preflight incorrectly expected the inherited
`created_at` field in CLI output. We corrected the fixture before scoring.

The [sort key](../../../morgan_brain/surfaces/cli/payloads.py) treats naive times as UTC,
preserves incoming order at ties and places missing times last. It parses every nonempty
timestamp, even at limit one. These deterministic cases measure neither latency nor the
frequency of mixed offsets in use. The second CPU repeated the cases on the same host.

## Independent checks and limits

Maintainers can compare the supplemental [baseline](e2-guard-base.json) and
[candidate](e2-guard-candidate.json) for CPU 9. The fixture injected historical metadata
and used 219 facts per insertion order, forward and reverse. Across both orders, incorrect
pages fell from 52/72 to zero, including ten misses at limit one. The [archived script](e2-guard.py.txt)
generates those rows and checks ordering against integer microseconds. Its exact bytes
match the SHA-256 recorded before review. They are stored as text because the original
uses ambient settings. Run it only in the empty environment shown below. Inherited
database overrides could otherwise point its synthetic writes at an unrelated file.

Both revisions lost a timezone offset consisting solely of a fraction of a second during
parsing, before comparison. The sort cannot recover that precision. This limitation concerns
the offset itself. The frozen histories include recording instants one microsecond apart.

## Replay both splits and the supplemental checks

Engineers can verify all ten output hashes from the repository root on Linux with CPUs 4 and 9.
Use the [development environment](../../../CONTRIBUTING.md) with Python 3.12.3, SQLite
3.45.1, MCP 1.30.0 and sqlite-vec 0.1.9 as on Ubuntu WSL2. Assertions must remain enabled.
The [runner](../../../tests/benchmarks/facts_order.py) uses no models. Independent runs
on CPU 9 differed from the archived CPU 4 outputs only in the CPU field.

```bash
set -eu
record=$PWD/docs/measurements/2026-12-31-facts-order
work=$(mktemp -d)
runner=$work/facts_order.py
rev=07b06eb611d4828e36b307dd97cfef07bf2c1435
git show "$rev:tests/benchmarks/facts_order.py" > "$runner"
echo "09af841d8170f6727242b9fef6906f69f72719d342900a24dd674b1e6f7a5ce0  $runner" | sha256sum -c -
git worktree add --detach "$work/main" cc91292269b1dabc168dab2a748d94d210746565
git worktree add --detach "$work/candidate" 5e19cdef2bec986dfd2cc4ce6c85f59dff4a560b
for split in dev holdout; do
  for cpu in 4 9; do
    for arm in main candidate; do
      name=e2-$split$cpu-$arm.json
      run=$work/$name.env
      mkdir -p "$run"/{home,config,data,tmp}
      (
        cd "$work/$arm"
        env -i PATH="$PATH" HOME="$run/home" XDG_CONFIG_HOME="$run/config" \
          MORGAN_DATA_DIR="$run/data" TMPDIR="$run/tmp" PYTHONPATH="$PWD" \
          timeout 120 taskset -c "$cpu" python -B "$runner" "--$split"
      ) > "$work/$name"
      digest=$(python -c 'import json,sys; print(json.load(sys.stdin)[sys.argv[1]])' \
        "$name" < "$record/sha256.json")
      echo "$digest  $work/$name" | sha256sum -c -
    done
  done
done
# Copy the original fixture unchanged and verify the historical hash.
guard=$work/e2-guard.py
cp "$record/e2-guard.py.txt" "$guard"
verify() {
  digest=$(python -c 'import json,sys; print(json.load(sys.stdin)[sys.argv[1]])' \
    "$1" < "$record/sha256.json")
  echo "$digest  $work/$1" | sha256sum -c -
}
verify e2-guard.py
supplement() {
  local arm=$1 name=e2-guard-$2.json
  shift 2
  local run=$work/$name.env
  mkdir -p "$run"/{home,config,data,tmp}
  (
    cd "$work/$arm"
    env -i PATH="$PATH" HOME="$run/home" XDG_CONFIG_HOME="$run/config" \
      MORGAN_DATA_DIR="$run/data" TMPDIR="$run/tmp" PYTHONPATH="$PWD" \
      timeout 120 taskset -c 9 python -B "$guard" "$@"
  ) > "$work/$name"
  verify "$name"
  cmp "$record/$name" "$work/$name"
}
supplement main base
supplement candidate candidate --ordered
git worktree remove "$work/main"
git worktree remove "$work/candidate"
echo "$work"
```
