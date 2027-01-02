#!/usr/bin/env bash
# From a full checkout with the pinned Linux environment. Only fetch public data.
set -euo pipefail
record=$PWD/docs/measurements/2026-12-31-accented-queries
work=$(mktemp -d)
echo "Replay directory $work"
src=https://raw.githubusercontent.com/unicode-org/cldr-json/16f6b8578ba5fe98959034706f337674f816fc3f
curl -fsSL "$src/LICENSE" -o "$work/LICENSE"
for lang in fr pt cs vi es tr; do
    curl -fsSL "$src/cldr-json/cldr-localenames-full/main/$lang/territories.json" \
        -o "$work/$lang.json"
done
base=98c49391e0e689aca86d11352760b2f4be01a54f
initial=27299ab8180985e48182fddb8f3cffc79205e2a4
revision=88362d6ddc1fbe487e0aed1095162ab48cc5135f
path=tests/benchmarks/accented_queries.py
git show cd41dbe296922e9ca84d4f6c5f2394d104a0ac75:"$path" > "$work/prior.py"
git show 39db65a737f04dfba58d4edb6d3ae5941e1cd8e5:"$path" > "$work/fresh.py"

git worktree add --detach "$work/base" "$base"
git worktree add --detach "$work/rejected" "$initial"
git worktree add --detach "$work/final" "$revision"
(
    export HOME=$work XDG_CONFIG_HOME=$work/config MORGAN_DATA_DIR=$work/data TMPDIR=$work
    export PYTHONHASHSEED=0 PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    for tree in base rejected final; do
        cd "$work/$tree"
        export PYTHONPATH=$PWD
        args=(--observe)
        if [[ $tree == final ]]; then args=(); fi
        python -B "$record/boundary.py" "${args[@]}" > "$work/u3-edge-$tree.json"
        python -B "$record/controls.py" > "$work/control-$tree.json"
    done

    run_pair() {
        local key=$1 runner=$work/$2.py tree=$3 head=$4 phase cpu dest
        for phase in dev holdout; do
            for cpu in 4 9; do
                dest=$work/$key-$phase
                args=("--$phase" "$work")
                if [[ $phase == holdout ]]; then
                    args+=(--development "$work/$key-dev-main$cpu.json" \
                        "$work/$key-dev-candidate$cpu.json")
                fi
                cd "$work/base"
                PYTHONPATH=$PWD timeout 300 taskset -c "$cpu" python -B "$runner" \
                    "${args[@]}" --revision "$base" > "$dest-main$cpu.json"
                cd "$work/$tree"
                PYTHONPATH=$PWD timeout 300 taskset -c "$cpu" python -B "$runner" \
                    "${args[@]}" --revision "$head" > "$dest-candidate$cpu.json"
                PYTHONPATH=$PWD python -B "$runner" --compare "$dest-main$cpu.json" \
                    "$dest-candidate$cpu.json" > "$dest-score$cpu.json"
            done
        done
    }
    run_pair u2 prior rejected "$initial"
    run_pair u3a prior final "$revision"
    run_pair u3b fresh final "$revision"
)
python -B - "$record" "$work" <<'PY'
import hashlib, json, sys
from pathlib import Path
record, work = map(Path, sys.argv[1:])
manifest = json.loads((record / "sha256.json").read_bytes())
for name, expected in manifest.items():
    data = (work / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise SystemExit(f"Different result for {name}")
    if (record / name).exists() and json.loads(data) != json.loads((record / name).read_bytes()):
        raise SystemExit(f"Different published receipt for {name}")
print(f"{len(manifest)} receipts reproduced")
PY
for tree in base rejected final; do git worktree remove "$work/$tree"; done
