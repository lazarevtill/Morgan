# Reject a fixed effective time for the revocation fixture

Test maintainers should **keep the current fixture**. A historical start time kept all
three synthetic records active across the two earlier cutoffs. An independent run of the
unchanged baseline stopped unexpectedly. The [protocol](protocol.md#acceptance) required
both operators to pass development. Confirmation stayed closed. B changed only the test.

## What the development schedules showed

Reviewers can compare the [frozen observer](observe.py.txt) and [schedules](schedules.json)
against the primary receipts. Main (A) published three records with implicit effective times.
[B][candidate] supplied 2020-01-01 00:00 UTC only on the test writer's three publications.
It retained `publish_artifact`, live recording times, full row comparisons and real
authorization. P combined B with [#208][preview]. All three passed the five unwrapped
integration tests on the primary run.

Each injected schedule supplied `as_of` for 2026-12-01 00:00 UTC on one of five direct
three-ID evidence reads. Portable observations stayed live. No clock was changed.

| Arm | No cutoff | Earlier read 2, inherited grants | Earlier read 5, restarted writer | Evidence calls in schedule order |
| --- | --- | --- | --- | --- |
| [A, main](main-dev.json) | Complete | Expected stop at line 94 | Expected stop at line 135 | 22, 8, 19 |
| [B, fixture only](candidate-dev.json) | Complete | Complete | Complete | 22, 22, 22 |
| [P, combined](preview-dev.json) | Complete | Complete | Complete | 18, 18, 18 |

Only `revision_state`, `eligible_leaf_ids` and `eligible_leaf_count` changed on the two
earlier A reads. Active rows dropped from three to zero. Read 2 stopped after two portable
successes and before any denials. Read 5 stopped after three portable successes and all
five denials. Each complete run checked five direct reads, four portable successes, one
foreign 403 and four 401 responses. P reduced discovery calls. B's separate boundary
repeat found zero active records one microsecond before its start time and three at the
instant, both before and after restart. Those four extra reads are outside the table.

## Why the independent run vetoed B

Validation engineers can inspect the [incident transcription](incident.json) to separate
an unexpected observer failure from the two expected comparison stops. The primary A result
matched the benchmark engineer's initial run. The independent operator reproduced B byte
for byte. On A the observer's own `revision_state` assertion failed during direct read 5
at the restarted writer. No partial JSON or row values were available. Either a live
read or an injected cutoff could have been in progress. GNU time printed a negative
elapsed value that gives no usable duration or clock trace.

A separate [diagnostic](diagnostic.jsonl) ran A/B/B/A without injecting cutoffs. All 20
direct reads retained three active rows. Sampling detected no backward step. The
[trace script](trace.py.txt) was formatted after execution. The incident remains unresolved.

## Reproduce development

Independent engineers can use one Bash session from this report's repository root on
Ubuntu WSL2 with Python 3.12, [test dependencies](../../../CONTRIBUTING.md) and LF files.
Use a local clone with the three commits and their ancestry, including the archived
`lab/revocation-clock-a4458c6f` branch. Choose one available CPU. The incident used CPU 9.
Use synthetic loopback services, 512 MiB RAM, 40 MiB of temporary data and a ten-minute
limit per panel. Stop on any unexpected failure.

```bash
set -euo pipefail
umask 077
repo=$PWD
d="$repo/docs/measurements/2027-01-01-revocation-time"
work=$(mktemp -d)
a=d046439ec52519357627ae08ec51989b933b0056
b=a4458c6fe735823587729e94550f3174822932cf
p=cdfc4a73f4a7f1d213d389f94a960692a60ce61f
for k in A B P; do git clone -q --shared --no-checkout "$repo" "$work/$k"; done
git -C "$work/A" checkout -q --detach "$a"
git -C "$work/B" checkout -q --detach "$b"
cd "$work/P"
tree=$(git merge-tree --write-tree "$b" "$p")
test "$tree" = 133dab4a1cec0f29dc86591e130d52543eed42c6
head=$(git -c user.name=Check -c user.email=check@example.test \
  commit-tree "$tree" -p "$a" -m Control)
git checkout -q --detach "$head"
study() (
  cd "$work/$1"
  shift
  env -i PATH="$PATH" HOME="$work" TMPDIR="$work" XDG_CONFIG_HOME="$work" \
    MORGAN_DATA_DIR="$work/data" PYTHONPATH="$PWD" PYTHONHASHSEED=0 PYTHONNOUSERSITE=1 \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    taskset -c "${CPU:-4}" python -B -P "$@"
)
for k in A B P; do
  study "$k" -m pytest -q -p no:cacheprovider -o tmp_path_retention_policy=none \
    tests/integration/test_team_{portability_revocation,context_preview,artifact_portability}.py
done
study A "$d/observe.py.txt" --manifest | cmp - "$d/schedules.json"
for k in A B P; do study "$k" "$d/observe.py.txt" dev "$k" > "$work/$k.json"; done
cmp "$work/A.json" "$d/main-dev.json"
cmp "$work/B.json" "$d/candidate-dev.json"
```

P's local commit ID can differ. Check its tree above and compare every other field.
Run the optional diagnostic separately. Inspect each `failure` field even on exit zero.

```bash
study P - "$work/P.json" "$d/preview-dev.json" "$head" <<'PY'
import json
import sys
from pathlib import Path

actual, expected = (json.loads(Path(p).read_bytes()) for p in sys.argv[1:3])
assert actual == dict(expected, head=sys.argv[3])
PY
for k in A B B A; do study "$k" "$d/trace.py.txt" "$(git -C "$work/$k" rev-parse HEAD)"; done
```

[candidate]: https://github.com/lazarevtill/Morgan/commit/a4458c6fe735823587729e94550f3174822932cf
[preview]: https://github.com/lazarevtill/Morgan/pull/208
