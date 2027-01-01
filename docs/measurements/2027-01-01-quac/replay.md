# Repeat the QuAC development screen

Engineers can run these blocks from a clean repository root on Linux.
Use Bash with the [development dependencies][setup] and the versions in
the [protocol](protocol.md). The measured package tree is
`5748509d27dc91e2bedda633afb2a0568148e0f2`. Use one available CPU
such as 4 or 9 on the measured Ryzen AI Max+ 395 under WSL2.

## Verify input and scripts

Begin with the official [QuAC validation release][release] by Choi et al.
Supply `QUAC` as its absolute local path to avoid a download. Keep the
file outside the repository. Review the [source license and split rules](protocol.md)
before using the data.

```bash
set -euo pipefail
umask 077
work=$(mktemp -d)
echo "$work"
dir=docs/measurements/2027-01-01-quac
test "$(git rev-parse HEAD:morgan_brain)" = 5748509d27dc91e2bedda633afb2a0568148e0f2
if [[ -z ${QUAC:-} ]]
then
  QUAC=$work/quac.json
  curl --proto '=https' --max-filesize 9000000 -fsS \
    https://s3.amazonaws.com/my89public/quac/val_v0.2.json -o "$QUAC"
fi
echo "09e622916280ba04c9352acb1bc5bbe80f11a2598f6f34e934c51d9e6570f378  $QUAC" | sha256sum -c -
sha256sum -c "$dir/scripts.sha256"
```

## Run and compare

Benchmark maintainers can compare byte-for-byte aggregates. The original
inventory and development run used
`75969bcbdddda5f39445913bfb008b604379f1f7`.
The conditional resampling check came later at
`84db805e09d7dc99ce17df2fbe7a42bb826fab0f`.
The [script hashes](scripts.sha256) pin both parts. The screen produced no
confirmation scores. Neither block computes labels for the held-out split.

```bash
mkdir "$work/config" "$work/data" "$work/tmp"
run() (
  ulimit -v 524288
  timeout 600s env -i HOME="$work" PATH="$PATH" TMPDIR="$work/tmp" \
    XDG_CONFIG_HOME="$work/config" MORGAN_DATA_DIR="$work/data" \
    PYTHONNOUSERSITE=1 PYTHONPATH="$PWD" PYTHONHASHSEED=0 \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    taskset -c "${CPU:-4}" python -B "$@"
)
run -m pytest -q -p no:cacheprovider tests/unit/test_quac*.py
run -m tests.benchmarks.quac "$QUAC" --inventory > "$work/manifest.json"
cmp "$work/manifest.json" "$dir/manifest.json"
run -m tests.benchmarks.quac "$QUAC" --dev "$work/manifest.json" > "$work/dev.json"
cmp "$work/dev.json" "$dir/dev.json"
run "$dir/paired.py.txt" "$QUAC" "$work/dev.json" > "$work/paired.json"
cmp "$work/paired.json" "$dir/paired.json"
```

The [input code][inputs] hashes sorted triples of dialogue ID,
component ID and split as compact UTF-8 JSON. The [screen][reader]
hashes the ordered question identities, vote decisions, valid spans,
rankings and scores. Run time for the first development pass was 1.40 s
and peak RSS was 82,736 KiB. The second checkout used up to 83,100 KiB.
These are whole-process observations on one machine.

[release]: https://quac.ai/
[setup]: ../../../CONTRIBUTING.md
[inputs]: ../../../tests/benchmarks/quac_inputs.py
[reader]: ../../../tests/benchmarks/quac.py
