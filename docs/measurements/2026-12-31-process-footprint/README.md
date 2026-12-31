# Process memory after deferred fact projection

Operators sizing a local Morgan process can use these measurements to judge how much the
[earlier allocation result](../2026-12-31-fact-projection/) changes the whole working set.
On this host the independently repeated reduction in Linux peak resident memory was
**8.37%** at 1,024 current facts per project. Neither smaller panel reached the
[preregistered thresholds](protocol.md) for a useful saving.

| Hypothesis | Owner | Baseline | Candidate | Dataset | Quality delta | Cost delta | Security | Independent reproduction | Decision | Evidence | Next step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| J, fewer projected facts reduce process memory | Memory core | `7fba46a` | Merged `6293b51` | Three synthetic sizes, 24 probes each | Same checked replies | 8.34% lower large-panel peak | Same scoped IDs and support states | 8.37% lower, 8/8 wins | Accept at the largest size only | [First](j-detached.json), [repeat](independent-j-detached.json) | Keep the original core change |

## Measurements

Reviewers can use this table to compare final high-water marks in KiB. Each run used
eight fresh processes per arm and size, alternating execution order. Each reader did two
warmups and 24 checked reads in a fixed sequence of named, named with personal and all-project
queries. Each panel had 192 measured calls per arm. Synthetic setup ran separately.

The first comparison and its independent repeat ran on a disposable clone whose control
checkout still named the local branch `main`. Both revisions were clean and pinned. The
protocol called for two detached checkouts, so both engineers repeated the full comparison
with detached sources. The decision uses only the detached runs. All four receipts are
shown separately, with identical input and checked response digests for each size.

| Run | Facts per project | Original KiB | Merged KiB | Paired KiB saved | Paired reduction | 95% interval | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [j-first](j-first.json) | 16 | 51,306 | 51,202 | 96 | 0.19% | -0.01 to 0.28% | 6/8 |
| [j-first](j-first.json) | 128 | 53,090 | 52,350 | 756 | 1.42% | 1.37 to 1.53% | 8/8 |
| [j-first](j-first.json) | 1,024 | 67,062 | 61,512 | 5,562 | 8.30% | 8.22 to 8.46% | 8/8 |
| [independent-j](independent-j.json) | 16 | 51,316 | 51,226 | 94 | 0.18% | 0.01 to 0.25% | 7/8 |
| [independent-j](independent-j.json) | 128 | 53,110 | 52,356 | 768 | 1.44% | 1.29 to 1.56% | 8/8 |
| [independent-j](independent-j.json) | 1,024 | 67,060 | 61,552 | 5,594 | 8.33% | 8.09 to 8.47% | 8/8 |
| [j-detached](j-detached.json) | 16 | 51,330 | 51,250 | 98 | 0.19% | 0.01 to 0.30% | 7/8 |
| [j-detached](j-detached.json) | 128 | 53,150 | 52,332 | 792 | 1.49% | 1.31 to 1.68% | 8/8 |
| [j-detached](j-detached.json) | 1,024 | 67,106 | 61,530 | 5,594 | 8.34% | 8.16 to 8.39% | 8/8 |
| [independent-j-detached](independent-j-detached.json) | 16 | 51,306 | 51,246 | 22 | 0.04% | 0.02 to 0.20% | 7/8 |
| [independent-j-detached](independent-j-detached.json) | 128 | 53,166 | 52,352 | 814 | 1.53% | 1.38 to 1.55% | 8/8 |
| [independent-j-detached](independent-j-detached.json) | 1,024 | 67,058 | 61,428 | 5,612 | 8.37% | 8.21 to 8.69% | 8/8 |

The arm columns are medians. Differences and percentages are medians of the paired
observations. The interval resamples eight pairs and measures run variation on this
host. The small cases stayed inside the 5% regression guard. At size 16, one named
query had seven eligible results for eight slots. Both versions returned those seven.

The [Linux high-water mark](https://docs.kernel.org/filesystems/proc.html) is an
approximate cumulative peak for one process. The first recorded peak, including imports
and the open gate, was already around 49 MiB. An improvement in allocations inside a
single recall therefore has a smaller impact on this measure. At size 1,024 the input
hash matches the earlier confirmation corpus. This checks a different metric on known
data. It gives no estimate for a model process, production traffic or native macOS.

## Reproduce

Benchmark engineers should use the [runner](../../../tests/benchmarks/fact_footprint.py)
from this report with its unmodified sibling `fact_projection.py`. Run under the
[development environment](../../../CONTRIBUTING.md) on Linux. The measured kernel
was 6.18.58.1-microsoft-standard-WSL2. The initial runs used CPU 4 and the independent
runs used CPU 9 on the same host. Select an idle CPU on the machine under test.
The runner checks the pinned revisions and clean package sources; checkout mode and full
worktree cleanliness are operator checks. Retain the check outcomes with the run receipt.

```bash
set -eu
work=$(mktemp -d)
git worktree add --detach "$work/base" 7fba46a7cb65dfb284112edf94a7161494351449
git worktree add --detach "$work/merged" 6293b51420f7e36554d40e276e5dc9274c2d8455
runner=tests/benchmarks/fact_footprint.py
echo "ed129b8cf4006c331eb23f4ce169d1d78321e46e56c5ad6e5e29ee77fbcfb7fd  $runner" | sha256sum -c -
export PYTHONHASHSEED=0 PYTHONNOUSERSITE=1
export XDG_CONFIG_HOME="$work/config" MORGAN_DATA_DIR="$work/scratch"
for root in "$work/base" "$work/merged"; do
  if git -C "$root" symbolic-ref -q HEAD; then exit 1; fi
  test -z "$(git -C "$root" status --porcelain)"
  git -C "$root" rev-parse HEAD
done
taskset -c 4 python -B "$runner" "$work/base" "$work/merged" > "$work/j.json"
git worktree remove "$work/merged"
git worktree remove "$work/base"
echo "$work/j.json"
```

The following command recomputes the gates from a single receipt. Substitute either
committed JSON file to audit the reported measurements without running the workload.

```bash
python - "$work/j.json" <<'PY'
import json, random, sys
from statistics import median

run = json.load(open(sys.argv[1], encoding="utf-8"))
small_ok = True
for size in ("16", "128", "1024"):
    pairs = run["panels"][size]["pairs"]
    assert len(pairs) == 8
    a, b = zip(*[(left[2], right[2]) for left, right in pairs])
    gains = [(x - y) / x for x, y in zip(a, b)]
    saved = median(x - y for x, y in zip(a, b))
    rng = random.Random(301)
    samples = sorted(median(rng.choices(gains, k=8)) for _ in range(10000))
    wins = sum(value > 0 for value in gains)
    passes = saved >= 4096 and median(gains) >= 0.05 and wins >= 7 and samples[249] > 0
    if size != "1024":
        small_ok &= 100 * median(b) <= 105 * median(a)
    print(size, median(a), median(b), saved, median(gains), wins,
          samples[249], samples[9749], passes)
print("Primary RSS gate", passes and small_ok)
PY
```
