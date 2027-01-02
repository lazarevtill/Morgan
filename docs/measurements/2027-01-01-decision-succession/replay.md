# Replay the handbook succession comparisons

Reviewers can use this recipe to reproduce the recorded failures and check each correction.
The [initial matrix](protocol.md), [named decisions](named.md) and [family test](family.md)
use synthetic Markdown and fixed dates. The [service fixture](service.py.txt) exercises the
in-process API with temporary Git repositories and an offline embedding stub.

## Check the inputs and run all four revisions

Reproducers need a full Linux clone containing this report and the history of
`fix/handbook-succession`. Start Bash at the report checkout root with a local
`.[dev,slack]` environment active. The runs used CPython 3.12.3 on WSL2 with a Ryzen AI MAX+ 395.
Set `CPU` to one available logical CPU. Run the block once per independent checkout. Allow 256 MiB
of RAM and two minutes per panel. The script checks all three manifests and verifies that
the only change after the final measured code was the handbook guide.

```bash
set -euo pipefail
umask 077
study=$PWD/docs/measurements/2027-01-01-decision-succession
(cd "$study" && sha256sum -c first.sha256 named.sha256 family.sha256)
base=d046439ec52519357627ae08ec51989b933b0056
first=d8f7933cb4bc453b02d1c219734a9d36ef571d0f
revised=6345b05fee8535385c067001484f22a56a80be04
final=676fb13b0ca3a33b3139f1f10212696d9249437e
guide=be0e3015211d45d71efd1760e6e0cc13f27e4b83
test "$(git diff --name-only "$final" "$guide")" = docs/TEAM_MEMORY.md
cpu=${CPU:-4}
work=$(mktemp -d)
echo "$work"

compare_panel() {
  local expected=$1 driver=$2
  shift 2
  local output="$run/${expected##*/}"
  env -i PATH="$PATH" HOME="$run/home" TMPDIR="$run/tmp" \
    XDG_CONFIG_HOME="$run/config" MORGAN_DATA_DIR="$run/data" \
    PYTHONPATH="$PWD" PYTHONHASHSEED=0 PYTHONNOUSERSITE=1 \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    timeout -k 10 120 taskset -c "$cpu" python -B "$study/$driver.py.txt" "$@" > "$output"
  cmp "$study/$expected" "$output"
}

replay_revision() {
  local arm=$1 sha=$2 run="$work/$1"
  mkdir -p "$run"/{home,tmp,config,data}
  git worktree add --detach "$run/src" "$sha"
  (
    cd "$run/src"
    test "$(git rev-parse HEAD)" = "$sha"
    matrix=fix
    service_args=()
    if [[ $arm == base ]]; then
      matrix=base
      service_args=(--baseline)
    fi
    for panel in dev fork held; do
      compare_panel "first/$matrix-$panel.json" matrix "$panel"
    done
    compare_panel "first/$matrix-service.json" service "${service_args[@]}"
    names=$arm
    if [[ $arm == final ]]; then names=revised; fi
    for panel in dev held; do
      compare_panel "named/$names-named-$panel.json" named "$panel"
      if [[ $arm != first ]]; then
        compare_panel "family/$arm-family-$panel.json" family "$panel"
      fi
    done
  )
  git worktree remove "$run/src"
}

replay_revision base "$base"
replay_revision first "$first"
replay_revision revised "$revised"
replay_revision final "$final"
echo "All 30 comparisons matched"
```

A successful replay includes the baseline and intermediate failures. The revised and final
trees must reproduce the first fix's matrix and service bytes. The final tree must also
reproduce the revised named results. The family comparison covers the baseline, revised
and final trees. On a mismatch, inspect the output in the printed directory and keep the
original receipts intact.
