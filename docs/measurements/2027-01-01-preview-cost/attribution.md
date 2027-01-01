# Keep both checks on a fresh team preview

Team SDK maintainers can rule out one proposed shortcut on this workload. The second
bundle verification took **2.26%** of a fresh preview on CPU 4 and **2.22%** in the
independent run on CPU 9. Even removing the full measured cost falls far short of
the [25% requirement](protocol.md). No caller bypass or retained verification state
was implemented. Leave seed 13729 unused here.

## Where the time went

Reviewers can compare 56 previews per block on two synthetic spaces, eight alternating
pairs per CPU. In ordinary mode both verifiers run unchanged. In instrumented mode
we time the public projector's verification and check that the export already verified
that same object and digest. Divide the sum of these costs by the sum of instrumented
preview time within a block, then take the median. Intervals resample eight whole
blocks 10,000 times with seed 301.

| Records | CPU | Share and 95% interval | Instrumented / ordinary | Ordinary p50/p95/p99 ms | Second check p50/p95/p99 ms |
| --- | --- | --- | --- | --- | --- |
| All | [4](dev-4.json) | 2.259% (2.221–2.316%) | 0.9880 | 9.578/19.983/49.577 | 0.217/0.504/0.570 |
| All | [9](dev-9.json) | 2.220% (2.179–2.244%) | 1.0029 | 9.514/15.318/18.892 | 0.215/0.480/0.555 |
| 1 | 4 | 0.661% (0.608–0.758%) | 1.0104 | 4.770/6.063/18.671 | 0.030/0.062/0.092 |
| 1 | 9 | 0.695% (0.613–0.743%) | 0.9968 | 4.898/5.613/8.253 | 0.030/0.060/0.097 |
| 5 | 4 | 1.098% (1.077–1.155%) | 1.0029 | 7.830/14.702/24.875 | 0.081/0.142/0.174 |
| 5 | 9 | 1.074% (1.003–1.144%) | 1.0011 | 7.893/8.852/9.894 | 0.081/0.127/0.201 |
| 17 | 4 | 2.370% (2.358–2.505%) | 1.0142 | 9.755/23.009/39.584 | 0.230/0.302/0.324 |
| 17 | 9 | 2.343% (2.252–2.526%) | 1.0127 | 9.908/12.053/13.138 | 0.226/0.327/0.351 |
| 32 | 4 | 3.085% (2.958–3.149%) | 0.9581 | 14.384/36.942/59.921 | 0.445/0.548/0.581 |
| 32 | 9 | 2.996% (2.880–3.129%) | 1.0033 | 14.466/17.021/19.751 | 0.428/0.539/0.613 |

Each CPU made 448 timed previews per mode, 64 on singleton captures and 128 at each
other width. Each block required 176 authenticated SDK evidence requests per mode.
Ordinary p99 was much higher on CPU 4. All observations remain in the calculation.
These fixed in-process calls exclude network time. Exact response replay was untimed.

## Integrity and reproduction

Engineers can rerun the [original driver][runner] at its exact revision on a Linux host
with CPUs 4 and 9. The harness used random local credentials. The driver checked
the source namespace, observation window, ordered references, exact included rows,
digests, and unchanged storage. Each run also
checked one forbidden read in a different space. Provisioning and validation
ran outside timed calls. A fresh observation grants no authority to transfer or execute.

```bash
set -eu
work=$(mktemp -d)
git worktree add -q --detach "$work/src" c9e0f20131bd5c25146638d45ea3212172a639bf
for cpu in 4 9; do
  (
    cd "$work/src"
    home="$work/$cpu"
    mkdir "$home"
    env -i PATH="$PATH" HOME="$home" XDG_CONFIG_HOME="$home" MORGAN_DATA_DIR="$home" \
      TMPDIR="$home" PYTHONNOUSERSITE=1 PYTHONPATH="$PWD" PYTHONHASHSEED=0 \
      OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
      timeout 600 taskset -c "$cpu" python -B tests/benchmarks/preview_cost.py --dev \
      > "$home/result.json"
  )
done
git worktree remove "$work/src"
echo "$work"
```

Both runs used CPython 3.12.3, SQLite 3.45.1, sqlite-vec 0.1.9, Pydantic 2.14.4,
HTTPX 0.29.0 and Starlette 1.11.2 on one Ryzen AI Max+ 395 under WSL2.
They took 13.88 and 16.69 seconds with peak RSS 69,960 and 69,704 KiB. Each used
10,601,216 bytes of fixture files. The ordered workload digest in both runs was
`df9d4e99170aa35c60d43cf8cbb95d804642d52fe393807f03ce39fa9fd76266`.

[runner]: https://github.com/lazarevtill/Morgan/blob/c9e0f20131bd5c25146638d45ea3212172a639bf/tests/benchmarks/preview_cost.py
