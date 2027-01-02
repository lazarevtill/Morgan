# Repeat the offline Chinese retrieval checks

Benchmark maintainers can use this recipe to verify all development results on a
clean checkout. Both reviewers used CPython 3.12.3, Unicode 15.0 and SQLite 3.45.1
with FTS5. Install Morgan's [test dependencies][setup]. These scripts do not
need a model endpoint, configured handbook or existing memory. See the
[protocol](protocol.md) for the custom task and source attribution.

## Pin the local code and public inputs

Run these commands in Bash from the checkout containing this report.
Use the package from `9226100f5596468749b3f58f12690eca59c704ae` even after a squash.
The original [score](dev.json) and [bound](ceiling.json) used commits
`0ed5449992ba2677327a96a400a17caf66a00e27` and
`0d1fc2b4f2093159afdc95da27320fe69c282707` respectively.
A detached worktree keeps later runtime changes out of this reproduction.
The two source files total 4.31 MB and remain outside the checkout.

```bash
set -euo pipefail
umask 077
run=$(mktemp -d)
echo "$run"
folder=docs/measurements/2027-01-01-han-lookup
report=$(git rev-parse HEAD)
git worktree add --detach "$run/src" 9226100f5596468749b3f58f12690eca59c704ae
cd "$run/src"
git restore --source="$report" --worktree -- "$folder" \
  tests/benchmarks/han_{panels,ranking,lookup,ceiling}.py
test "$(git rev-parse HEAD:morgan_brain)" = 5748509d27dc91e2bedda633afb2a0568148e0f2
git diff --exit-code HEAD -- morgan_brain
sha256sum -c <<'HASHES'
f4f196b5a7fa3b694342b9452366577fe20b3f911a5ecfddcba13d11ba4a5c38  tests/benchmarks/han_ceiling.py
131f2b5d4143be6a6bfeef398b3f38466ed8a756c18b5cadb9d287d90d69a80a  tests/benchmarks/han_lookup.py
c84941f3bc170b444e9b9c8e00ce5b0a9415b8fab7197f30037c31dfeddc58c6  tests/benchmarks/han_panels.py
742b0fd4c89a39d6329d6afaad10c89ee142df36162f67c40e8ee6c74cbf9d65  tests/benchmarks/han_ranking.py
e4fdb439729155c8ac6b5973d36904c9b366cac56aa0fe8c17cef61f614a9ebe  docs/measurements/2027-01-01-han-lookup/scan.py.txt
HASHES
src=https://raw.githubusercontent.com/DRCKnowledgeTeam/DRCD/b944790de5af02c5fbb7cd9cb1473d27d169eebf
for name in DRCD_dev.json DRCD_test.json; do
    curl --fail --silent --show-error --max-filesize 2200000 "$src/$name" -o "$run/$name"
done
```

## Reproduce development scores

Run the following in the same shell to verify both partitions' counts and
hashes. Only the development rows reach scoring. The two JSON files should
match byte for byte on the recorded environment, including script digests.

```bash
export HOME="$run" TMPDIR="$run/tmp" XDG_CONFIG_HOME="$run/config"
export MORGAN_DATA_DIR="$run/data" PYTHONHASHSEED=0 PYTHONPATH="$PWD"
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$TMPDIR" "$XDG_CONFIG_HOME" "$MORGAN_DATA_DIR"
cpu=4
taskset -c "$cpu" python -B -m tests.benchmarks.han_panels "$run" > "$run/panels.json"
echo "e6bdbd90342750f3d6ea1eede7d6cea5676c94ce9c1784d7dfade70839cc9430  $run/panels.json" | sha256sum -c -
taskset -c "$cpu" python -B -m tests.benchmarks.han_lookup "$run" > "$run/dev.json"
cmp "$folder/dev.json" "$run/dev.json"
taskset -c "$cpu" python -B -m tests.benchmarks.han_ceiling "$run" > "$run/ceiling.json"
cmp "$folder/ceiling.json" "$run/ceiling.json"
```

## Time the scan separately

Benchmark engineers can repeat this [cost screen](scan.md) without downloading
DRCD. Use the same paths and environment as above, changing CPU 4 to 9 for
the second run. The [script](scan.py.txt) at
`be1eb6812f2b79f5b9fdce31f58abd355e6c9c16` records all samples and checks every rank.
Compare the fixture digest and per-cell p95 with [CPU 4](scan4.json) and
[CPU 9](scan9.json). Timing varies even on one machine.

```bash
taskset -c "$cpu" python -B "$folder/scan.py.txt" > "$run/scan$cpu.json"
```

[setup]: ../../../CONTRIBUTING.md
