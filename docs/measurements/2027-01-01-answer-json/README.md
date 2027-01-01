# Ambiguous fields in strict model answers

Strict chat maintainers can use this [contract check](protocol.md) to see which generated
answers reached the database. **Accept the shared validator for review.** Unchanged Morgan
could commit a response with two different citation lists, even when one list used an
unknown ID. The candidate refused every repeated field, including equivalent escaped names
and identical values. Neither version checks whether a valid citation supports a claim.

## Count outcomes before saving the turn

Reviewers should compare each API on identical text, evidence and generation metadata.
The table applies separately to the development and confirmation panels. Each panel has
36 scripted cases across two public calls, or 72 observations. The cases use 30 distinct
raw strings. Reversing equal values repeats the input and audit tests reuse three inputs.

| Per panel | Unchanged Morgan | Early backend check | Shared validator |
| --- | ---: | ---: | ---: |
| Correct outcomes | 44/72 | 66/72 | 72/72 |
| Repeated fields refused with the expected reason | 8/36 | 36/36 | 36/36 |
| Ambiguous turns saved | 28 | 0 | 0 |
| Expected successes, including abstentions | 12/12 | 12/12 | 12/12 |
| Other invalid answers refused | 18/18 | 18/18 | 18/18 |
| Correct reasons on three generation faults | 6/6 | 0/6 | 6/6 |
| Development | [Receipt](main-dev.json) | [Receipt](adapter-dev.json) | [Receipt](candidate-dev.json) |
| Confirmation | [Receipt](main-held.json) | [Receipt](adapter-held.json) | [Receipt](candidate-held.json) |

The early check reports invalid citations before Morgan can report incomplete generation,
an output overrun or an input count mismatch. An adapter reproducing the audit order could
tie the shared validator. A caller inspecting the returned answer is too late to prevent
persistence. The simpler integration point is the existing application check.

Both runs used a synthetic backend. Every call used two request counts and one generation.
The request fingerprints were identical across arms. Every refusal left the serialized
database, total changes and empty history intact, without calling persistence. Every success
preserved the reply and attribution and added two memories and two history rows. Three direct
checks covered the 8,192-character and 32-citation limits.

## What the extra parse costs

Operators can use the [supplemental timing protocol](parse.md) to estimate the cost of
checking the original JSON after Pydantic validation. Each CPU ran eight alternating pairs
of fresh processes. Each process timed 1,000 calls per case for eight cases, including three
refusal cases. The measurements exclude generation and retrieval.

| Median of paired differences | [CPU 4](parse-4.json) | [CPU 9](parse-9.json) |
| --- | ---: | ---: |
| 80 characters, p50 in µs (paired 95% interval) | +2.07 (2.03 to 2.15) | +2.16 (2.10 to 2.20) |
| 512 characters, p50 in µs (paired 95% interval) | +2.40 (2.36 to 2.47) | +2.51 (2.42 to 2.54) |
| Maximum valid input, p95 in µs | +7.93 | +8.87 |
| Maximum valid input, p99 in µs | +15.75 | +20.80 |
| Mixed CPU time per call | +2.17 µs (+73.1%) | +2.25 µs (+73.0%) |

The extra work is measurable. Neither local review flag fired. The timing rules were fixed
in `db11c872294482851fe0806cca7992e52b5f7b12` after the implementation and before
timing. These synthetic frequencies cannot estimate the cost or error rate in production.

## Reproduce the paired checks

Reproducers should use a clean Linux clone containing the report and both revisions,
an activated [development environment](../../../CONTRIBUTING.md), CPython 3.12.3,
Pydantic 2.14.4, pydantic-core 2.50.5, sqlite-vec 0.1.9 and SQLite 3.45.1. Runs used
one AMD Ryzen AI Max+ 395 under WSL2. Select available CPUs if needed. The command
retains receipts in a private directory and removes clean worktrees.

```bash
env -i PATH="$PATH" CPU="${CPU:-4}" TIMING="${TIMING:-0}" bash --noprofile --norc <<'REPLAY'
set -euo pipefail
umask 077
study=$PWD/docs/measurements/2027-01-01-answer-json
(cd "$study" && sha256sum -c answers.sha256 parse.sha256)
work=$(mktemp -d)
echo "$work"
export HOME=$work/home TMPDIR=$work/tmp XDG_CONFIG_HOME=$work/config MORGAN_DATA_DIR=$work/data
mkdir "$HOME" "$TMPDIR" "$XDG_CONFIG_HOME" "$MORGAN_DATA_DIR"
export GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
git worktree add --detach "$work/main" d046439ec52519357627ae08ec51989b933b0056
git worktree add --detach "$work/candidate" 15ce1e50350212a124695e1b958fc9da164a7b4c
trial() (
  cd "$work/$1"
  export PYTHONPATH=$PWD
  file=$3-$panel
  taskset -c "$CPU" python -B -P "$study/answers.py.txt" "$panel" "$2" \
    > "$work/$file.json" 2> "$work/$file.log"
  cmp "$work/$file.json" "$study/$file.json"
)
for panel in dev held; do
  trial main native main
  trial main adapter adapter
  trial candidate native candidate
done
if [[ $TIMING == 1 ]]; then
  taskset -c "$CPU" python -B -P "$study/parse.py.txt" "$work/main" "$work/candidate" \
    > "$work/timing.json"
fi
git worktree remove "$work/main"
git worktree remove "$work/candidate"
REPLAY
```

Run with `TIMING=1` to collect fresh block timings. The command compares all six
deterministic receipts byte for byte. Timings will vary. An independent run on CPU 9
matched the CPU 4 receipts. The [submitted revision][head] reproduced both candidate
receipts and preserved the runtime and test trees of the measured commit.

The [input digests](inputs.json) and [runner](answers.py.txt) were first frozen at
`0f181114400accd1f00890b3e5fdb910e5f13521`. The first development run included logs on
standard output. Commit `36f91d937f08c008e9eeb6d5c5ad19d5b287a2a9` redirected those
logs to standard error. Every generated input digest and expected result stayed fixed.
The earlier outcome matched after accounting for the script hash. Confirmation used
separated, escaped fields with a different order, language and IDs after development passed.
Both panels share the same design. This verifies the contract on a finite matrix and gives
no estimate of provider behavior. No provider, external data or model was needed.

[head]: https://github.com/lazarevtill/Morgan/commit/a77d37b9e0ce4e753ff50a99358b4078f5de9a44
