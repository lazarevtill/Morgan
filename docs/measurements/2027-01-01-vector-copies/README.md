# Vector metadata storage decision, 1 January 2027

Storage maintainers should **retain [A][base] and reject [C][compact]**. Compact UTF-8 saved
15.25% of the combined long-file database bytes. Both operators recorded write times above the
[development limits](workload.md) for English imports and mixed notes. The experiment stopped
there. The [manifest](manifest.json) pins both panels. Confirmation was never run.

[B][empty] measures the space available by dropping the content and owner fields on new gate
writes and first backfill. Direct vector readers then receive `{}` for those rows. This changed
contract makes B a control only. C preserves decoded fields and escapes lone surrogates. Neither
experiment rewrites old metadata.
The archival branches are `lab/vector-space-fde1fde0` for B and `lab/vector-utf8-2409e781` for C.

## Storage and allocation

Operators can use these byte counts to separate file savings from changes in JSON length.
Each cell gives **closed database / verified snapshot** after a successful WAL checkpoint.
The [first](dev-4.jsonl) and [independent](dev-9.jsonl) measurements agree across all repeats.
The totals sum only the two long files. Pre-checkpoint WAL lengths are separate in the receipts.

| Synthetic file | A | B | C | C savings vs A |
| --- | ---: | ---: | ---: | ---: |
| Mixed notes, 128 | 4,755,456 / 4,722,688 | 4,685,824 / 4,653,056 | 4,718,592 / 4,685,824 | 0.78% / 0.78% |
| English, 512 | 12,382,208 / 12,013,568 | 10,178,560 / 9,809,920 | 12,378,112 / 12,009,472 | 0.03% / 0.03% |
| Russian, 512 | 21,557,248 / 21,204,992 | 12,820,480 / 12,468,224 | 16,384,000 / 16,031,744 | 24.00% / 24.40% |
| Long files, 1,024 | 33,939,456 / 33,218,560 | 22,999,040 / 22,278,144 | 28,762,112 / 28,041,216 | 15.25% / 15.59% |
| Russian, 1,023 | 37,552,128 / 37,548,032 | 20,275,200 / 20,271,104 | 27,332,608 / 27,328,512 | 27.21% / 27.22% |
| Russian, 1,025 | 41,840,640 / 41,828,352 | 24,530,944 / 24,518,656 | 31,600,640 / 31,588,352 | 24.47% / 24.48% |

C cleared the 20% Russian and 10% combined thresholds on both measures. No file grew.
The [CPU 4](boundary-4.jsonl) and [CPU 9](boundary-9.jsonl) checks repeated each arm once
per size around the 1,024-vector chunk boundary. Those overlapping Russian prefixes count
only as allocation checks. Input, record, ordered recall, packed vector and raw score digests
agreed across arms at each size.

## Timing vetoes

Reviewers can trace the rejection to six paired process triplets per CPU. Each process wrote
all three files and timed 32 distinct recalls per file. The second operator reversed the order.
Each entry gives the median signed difference in microseconds and median percentage change
for C against A. A veto requires both **over 5%** and **over 50 µs per write or 100 µs per
process recall p95**, assessed separately for each file and operator. One veto stops promotion.

| CPU | File | Write per event | Recall p95 | Veto |
| --- | --- | ---: | ---: | --- |
| 4 | Mixed notes | +170.0 / +9.98% | +493.4 / +6.79% | Both |
| 4 | English | +407.4 / +11.97% | +2,125.4 / +12.70% | Both |
| 4 | Russian | +326.4 / +9.47% | +4,395.5 / +37.32% | Both |
| 9 | Mixed notes | +350.8 / +18.33% | +3,559.2 / +39.39% | Both |
| 9 | English | +303.1 / +6.57% | −393.7 / −3.48% | Write |
| 9 | Russian | +160.8 / +4.32% | −550.9 / −2.81% | None |

The [CPU 4 scores](dev-4-score.json) and [CPU 9 scores](dev-9-score.json) include ranges,
throughput and pooled p50/p95/p99 for 192 calls per arm and file on each CPU. B also failed
timing on both CPUs. Every C timing range spans zero. These repeats on one host cannot isolate
the serializer's cost. The synthetic vocabulary and hash embeddings limit extrapolation to
real archives, semantic quality and other hardware.

## Compatibility and recovery

Maintainers can check the [lifecycle matrix](lifecycle.md) for the scope of the safety evidence.
Two operators on CPUs 9 and 12 ran all three arms. All six outputs matched the
[shared receipt](lifecycle.json) for fresh and mixed databases, including scoped forget.
The [fixture](lifecycle.py.txt) separately asserts each arm's expected payloads, custom insert
and update round trips, failed embedding rollback, replay, re-embedding, reopen and restore.
The shared digest excludes payloads. The separate assertions account for B's changed fields.
The fixture covers caller-supplied scopes and leaves team grants and concurrent writes untested.

## Recheck the decision

Reproducers can rescore both saved development runs without building databases. Use Bash at
the report checkout root with LF files and the [workload environment](workload.md).
The [frozen harness][harness] checks the input and driver hashes. Both outputs must show
`size_and_timing_pass` false for B and C. A zero exit status alone indicates successful scoring.

```bash
set -euo pipefail
d=docs/measurements/2027-01-01-vector-copies
b=fde1fde089f8152bd4bcdf07d38e53d5c24a9674
c=2409e781c5ab237b530a2353a1d504b04df3bc2e
for cpu in 4 9; do
  PYTHONPATH="$PWD" python -B -P "$d/measure.py.txt" score dev "$d/dev-$cpu.jsonl" "$b" "$c" |
    cmp - "$d/dev-$cpu-score.json"
done
```

[base]: https://github.com/lazarevtill/Morgan/tree/d046439ec52519357627ae08ec51989b933b0056
[empty]: https://github.com/lazarevtill/Morgan/tree/fde1fde089f8152bd4bcdf07d38e53d5c24a9674
[compact]: https://github.com/lazarevtill/Morgan/tree/2409e781c5ab237b530a2353a1d504b04df3bc2e
[harness]: https://github.com/lazarevtill/Morgan/tree/a5a8539cfe7822fb1f5e0409c0ac19784d013649
