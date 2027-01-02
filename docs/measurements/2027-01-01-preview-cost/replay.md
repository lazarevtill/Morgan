# Reproduce the portable preview experiments

Engineers can check the request sequences, record sizes and integrity gates before
spending time on repeated latency measurements. Use Linux Bash on a checkout of this
evidence branch with the project dependencies in an isolated Python environment.
Use LF checkouts, CPython 3.12.3, SQLite 3.45.1 and CPUs 4, 7, 8 and 9.
The [attribution replay](attribution.md) uses a separate fixed revision.

## Pin the two comparisons

Reviewers need local Git history for [main][main], the [first version][first],
the [revision][revision] and both evidence drivers. Use a full clone containing
both PR histories. Each driver runs on its own detached tree. The public SDK
and service run from the chosen product tree. The only difference between the
second measured package and the proposed release is documentation outside
`morgan_brain` and tests. The local files [shallow.diff](shallow.diff) and
[wire.diff](wire.diff) retain the two successive runtime and unit-test changes.

Run the following blocks from the repository root in one Bash session. If a check
fails, stop and retain the printed working directory for inspection.

```bash
set -euo pipefail
umask 077
record="$PWD/docs/measurements/2027-01-01-preview-cost"
A=9226100f5596468749b3f58f12690eca59c704ae
B=b40aa6306e4d73e8bb13d8f412bd98a634a54283
C=c1c0bf635b514211e4e38fe99eb3073dc8f95a26
driver=9dfa49f174b7ffbc9cbea8c1779cc2507bea0969
revised=66078d8e4e0fd4a164ff4368937b9c1ac891dc7b
test "$(git rev-parse "$A:morgan_brain")" = 5748509d27dc91e2bedda633afb2a0568148e0f2
test "$(git rev-parse "$B:morgan_brain")" = 25eea7e111b623d91473f20271ea005f893e0f91
test "$(git rev-parse "$driver:tests/benchmarks")" = be54e20eff7ed07b89c03176ddf38caad9456484
test "$(git rev-parse "$C:morgan_brain")" = 0fd6c3926886ec3527a4c706abc611724d12e0e3
test "$(git rev-parse "$revised:tests/benchmarks")" = 2315d3ac689270c69ab3b0233f0b6645808ae836
(cd "$record" && sha256sum --check - <<'PINS'
2f332cb10d85f1c1952f3d0d34e0cff3c8a7ac760b030c154bedc68549a6e4be  loopback.py.txt
ae058d477219e9b6071bfaeb5602132d8092b26dd984bdf75f2bf28e387c7bae  observe.py.txt
a2bdf5f2ce52854a10202aecc6b0c84c2f492f77d6ca22071790ccc6f1a415f2  shallow-guard.py.txt
957ba11a75440ec50d2c98aa9017b814eaf1594a8802fbc5d6f93ad3b3dff6a6  shallow.diff
f9afe999167a74a4ff73ebb7109f6762da087a56c771a0ab95c9c2edd32066d6  escaped.py.txt
ebf5b06dfe8800b70103c1d514a87157986bca2ece796a9cbb7c8c881c3c8c61  wire.diff
PINS
)
work=$(mktemp -d)
echo "$work"
git worktree add --detach -q "$work/A" "$A"
git worktree add --detach -q "$work/B" "$B"
git worktree add --detach -q "$work/driver" "$driver"
git worktree add --detach -q "$work/C" "$C"
git worktree add --detach -q "$work/revised" "$revised"
git -C "$work/B" apply --check "$record/wire.diff"
git diff --no-ext-diff --no-color --full-index -U3 "$B" "$C" -- \
  morgan_brain tests/unit/test_team_artifacts.py | sed 's/^ $//' | cmp - "$record/wire.diff"
git -C "$work/A" apply --check "$record/shallow.diff"
git diff --no-ext-diff --no-color --full-index -U3 "$A" "$B" -- \
  morgan_brain tests/unit/test_team_artifacts.py | sed 's/^ $//' | cmp - "$record/shallow.diff"
```

## Check behavior without timing

SDK maintainers can verify the controlled cases on the original code A, the
envelope-only change B and the revised byte check C. The [guard](shallow-guard.py.txt)
and [HTTP test](loopback.py.txt) use B as the name of a read plan. C follows that
same plan on these controls. See [C and the submitted revision](checks-C.json).
The HTTP test starts a disposable service on loopback
with synthetic credentials. It checks shallow and deep reads, a wrong-space denial,
a correction and refusal to refresh a stale preview.

The [quoted chain](escaped.py.txt) distinguishes the two versions. Then the
[boundary runner][boundary] requires exact equality on all unchanged fallback
cases. Its clock has a fixed timestamp width. These untimed comparisons use
the two completed sets of receipts. They grant no permission to transfer a preview.

```bash
run_probe() {
  local checkout=$1 cpu=$2 scratch
  shift 2
  scratch=$(mktemp -d "$work/home-XXXXXXXX")
  (
    cd "$work/$checkout"
    env -i PATH="$PATH" HOME="$scratch" TMPDIR="$scratch" XDG_CONFIG_HOME="$scratch" \
      MORGAN_DATA_DIR="$scratch/data" PYTHONPATH="$PWD:$work/driver/tests/benchmarks" \
      PYTHONHASHSEED=0 PYTHONNOUSERSITE=1 LANG=C.UTF-8 OMP_NUM_THREADS=1 \
      MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 timeout 600 taskset -c "$cpu" python -B "$@"
  )
}
for arm in A B C; do
  plan=$arm
  if [[ $arm = C ]]; then plan=B; fi
  run_probe "$arm" 7 "$record/shallow-guard.py.txt" "$plan" | cmp - "$record/guard-$plan.json"
  run_probe "$arm" 7 "$record/loopback.py.txt" "$plan" | cmp - "$record/loopback-$plan.json"
  run_probe "$arm" 7 "$record/escaped.py.txt" "$arm" | cmp - "$record/escaped-$arm.json"
done

bytes="$work/revised/tests/benchmarks/preview_bytes.py"
for split in dev holdout; do
  run_probe A 8 "$bytes" "--$split" > "$work/bytes-A.json"
  run_probe C 8 "$bytes" "--$split" --candidate-sha "$C" --baseline "$work/bytes-A.json" \
    > "$work/bytes-C.json"
  for arm in A C; do
    cmp "$work/bytes-$arm.json" "$record/bytes-$split-$arm.json"
  done
done
```

## Repeat the timing comparison

Benchmark engineers can repeat the [first driver][driver] or the [revised driver][revised].
Each series runs both CPUs serially, with fresh workers. Use 600 seconds, 512 MiB
RAM and 100 MiB temporary storage per run. Run only one timing job at a time.
Each driver checks exact previews within its own temporary deployment. New deployments
produce different namespaces, timestamps, storage hashes and response digests. Compare
the fixture digest and eligibility across runs. Latencies can vary. Stop on a failed
development gate. The code below checks the thresholds again on each new run.

```bash
time_series() {
  local label=$1 engine=$2 arm=$3 rev=$4 split cpu script
  script="$work/$engine/tests/benchmarks/shallow_preview.py"
  for split in dev holdout; do
    args=("--$split")
    if [[ $split = holdout ]]; then
      args+=("$work/$label-dev-4.json" "$work/$label-dev-9.json")
    fi
    for cpu in 4 9; do
      out="$work/$label-$split-$cpu.json"
      run_probe "$engine" "$cpu" "$script" "${args[@]}" --candidate-sha "$rev" \
        "$work/A" "$work/$arm" > "$out"
      python -I -B - "$out" "$record/$label-$split-$cpu.json" <<'PY'
import json, sys
from pathlib import Path
got, old = [json.loads(Path(f).read_bytes()) for f in sys.argv[1:]]
for key in ("cpu", "source", "seed", "groups", "fields", "fixture", "eligible"):
    assert got[key] == old[key], key
print(got["cpu"], got["seed"], got["score"]["passed"])
assert got["score"]["passed"]
PY
    done
  done
}
time_series wire revised C "$C"
# Historical timing comparison only. B failed the independent byte control.
time_series shallow driver B "$B"
```

## Investigate a CLI refusal

Integrators investigating clock behavior should keep one earlier refusal separate from
the timing results. The local 57-test suite passed on B. On [the same package with
revised documentation][preliminary] it passed 56 tests and failed
`test_cli_selective_context_workflow` during refresh. The failing run recorded no
observation timestamps. An isolated repeat and a full repeat passed. Morgan refuses
a refresh when the effective time moves backwards. The cause of this failure is unknown.

The [diagnostic](observe.py.txt) observes UTC and monotonic differences without changing
the server clock. The [12 rows](observed.json) alternate A and B, then B and A, three
times. Each row gives the run name, success, failure line if any and the portable
calls. Each call shows UTC and monotonic microseconds relative to the selected preview
and the three revision states. All twelve refreshes succeeded before correction and
refused the stale preview after correction. The 62-test run on C and the 62-test run
on the proposed head passed with the unmodified host clock.

```bash
for arm in A B B A A B B A A B B A; do
  label=cf-main
  if [[ $arm = B ]]; then label=ts-release; fi
  run_probe "$arm" 7 "$record/observe.py.txt" "$label"
done
```

## Release the temporary worktrees

After checking the results, maintainers can remove only the five detached checkouts
created above. The printed directory keeps the receipts for comparison.

```bash
for dir in A B C driver revised; do
  git worktree remove "$work/$dir"
done
echo "$work"
```

[main]: https://github.com/lazarevtill/Morgan/tree/9226100f5596468749b3f58f12690eca59c704ae
[first]: https://github.com/lazarevtill/Morgan/tree/b40aa6306e4d73e8bb13d8f412bd98a634a54283
[preliminary]: https://github.com/lazarevtill/Morgan/tree/2dbb3acf9b670e28cd21b5a97ef9ab4edfb88d37
[revision]: https://github.com/lazarevtill/Morgan/tree/c1c0bf635b514211e4e38fe99eb3073dc8f95a26
[driver]: https://github.com/lazarevtill/Morgan/blob/9dfa49f174b7ffbc9cbea8c1779cc2507bea0969/tests/benchmarks/shallow_preview.py
[revised]: https://github.com/lazarevtill/Morgan/blob/66078d8e4e0fd4a164ff4368937b9c1ac891dc7b/tests/benchmarks/shallow_preview.py
[boundary]: https://github.com/lazarevtill/Morgan/blob/66078d8e4e0fd4a164ff4368937b9c1ac891dc7b/tests/benchmarks/preview_bytes.py
