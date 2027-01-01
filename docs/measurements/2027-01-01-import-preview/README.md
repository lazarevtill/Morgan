# Import preview under an address-space limit

Import maintainers can use these results to decide how to read exports for a count-only preview.
The [revised reader](../2027-01-01-preview-buffer/README.md) passed a separate experiment.
The following decisions apply to the original revisions. **Revise the first bounded reader.**
It fixed all 48 failures in the original constrained trials.
A [further replay](#additional-replay-changed-the-decision) failed a latency limit.
[A size hint](hint-result.md) missed its separate confirmation target. **Reject a splitter
rewrite** on the separate time study.
See the [protocol](protocol.md), [replay instructions](replay.md) and
[follow-up rules](hint.md).

| HYPOTHESIS | OWNER | BASELINE | CANDIDATE | DATASET | QUALITY DELTA | COST DELTA | SECURITY | INDEPENDENT REPRODUCTION | DECISION | EVIDENCE | NEXT STEP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Small previews can run with less address space | Import | A, one read | C, bounded reads | Two synthetic panels | 24/72 to 72/72 exact CLI reports, ties B | 255.94 MiB lower traced peak at 1 KiB | 8 stream and 11 CLI checks passed | CPU 9 passed both panels | REVISE | [Capacity](capacity.py.txt) | Retain the draft |
| Size hint cuts latency over C | Import | Bounded C | First-read hint D | Fresh exports, 144 reduced-cap calls per arm | Same reports | +1.35% p95 saving, interval includes slowdown | 33 controls passed | Dev repeated, confirmation rescored only | DEFER | [Hint trial](hint-result.md) | Keep D archived |
| Splitting offers 20% of preview time | Benchmark | A, current splitter | O, precomputed counts | Four forms at 87,000 characters | Counts matched | Estimated 16.96% and 17.41% | Screening retained | CPU 9 also below gate | REJECT | [Splitter](split.py.txt) | Keep current splitter |

## Why the small file failed

Operators can use the [development](capacity-16711.json) and [confirmation](capacity-57203.json)
manifests to check fixture sizes, hashes and expected counts for both destination projects.
A (`9226100f5596468749b3f58f12690eca59c704ae`) requests 256 MiB plus one byte in one read.
B gives A each fixture's known length as a diagnostic cap. It requires advance knowledge of
the file length, which could change during reading. C (`ae2b3fa9d2edbae854d1ae24daf8b770140cb227`)
reads at most 64 KiB at a time into one buffer, rejects the first excess byte and decodes once.

Each cell counts successful CLI reports in fresh processes. After imports, each process had
64, 128 or 384 MiB of extra virtual address space. Each level had two trials per file at 1,
512 and 96 KiB. The 96 KiB file split a UTF-8 character across reads. A raised `MemoryError`
in every 64 and 128 MiB trial without partial output. All arms passed every 384 MiB trial.

| Panel and CPU | A | B | C | Function latency |
| --- | --- | --- | --- | --- |
| Dev 4 | [6/18](A-16711-4.json) | [18/18](B-16711-4.json) | [18/18](C-16711-4.json) | [Samples](time-16711-4.json) |
| Dev 9 | [6/18](A-16711-9.json) | [18/18](B-16711-9.json) | [18/18](C-16711-9.json) | [Samples](time-16711-9.json) |
| Held 4 | [6/18](A-57203-4.json) | [18/18](B-57203-4.json) | [18/18](C-57203-4.json) | [Samples](time-57203-4.json) |
| Held 9 | [6/18](A-57203-9.json) | [18/18](B-57203-9.json) | [18/18](C-57203-9.json) | [Samples](time-57203-9.json) |

On 1 KiB, peak traced bytes fell from 268,440,294 to 72,451 (99.97%) in every comparison.
Separate untraced workers showed peak virtual size rising by 262,148 KiB in A and zero in C.
The largest increase in resident peak across all cases was 440 KiB, below the 4 MiB and
10% veto, checking both Linux VmHWM and ru_maxrss. These results show an allocation issue.
They provide no evidence of a 256 MiB saving in physical RAM.

## Latency checks

Reviewers can use the [timing driver](timing.py.txt) to check each regression limit separately.
CPU 4 and the independent CPU 9 run shared one Ryzen AI MAX+ 395 host under WSL2 with
CPython 3.12.3 and SQLite 3.45.1.
Each warm-cache comparison used eight alternating AC and CA blocks with fresh workers and
one warmup per case. Each arm supplied 96 measured previews per ordinary input and 24 at
8 MiB. Change is the median of paired block median ratios C/A minus one. Intervals use
10,000 resamples of whole paired blocks with seed 301. Negative values mean faster previews.
Times show medians of block medians and pooled nearest-rank tails. Here p99 is the maximum.

| Panel and CPU | Input | Change % | 95% interval % | Median ms A → C | p95 ms A → C | p99 ms A → C |
| --- | --- | --- | --- | --- | --- | --- |
| Dev 4 | 1 KiB | -40.37 | -41.77 to -33.04 | 0.043 → 0.026 | 0.075 → 0.046 | 0.113 → 0.115 |
| Dev 4 | 512 KiB | -8.80 | -9.50 to -7.15 | 2.059 → 1.873 | 2.211 → 2.079 | 2.310 → 2.188 |
| Dev 4 | 96 KiB UTF-8 | -18.33 | -21.08 to -11.41 | 0.408 → 0.337 | 0.465 → 0.409 | 0.522 → 0.474 |
| Dev 4 | 8 MiB | 0.87 | -3.47 to 4.78 | 33.045 → 33.431 | 35.993 → 38.806 | 36.754 → 41.637 |
| Dev 9 | 1 KiB | -40.36 | -47.26 to -37.56 | 0.043 → 0.025 | 0.085 → 0.044 | 0.152 → 0.068 |
| Dev 9 | 512 KiB | -8.49 | -11.59 to -5.88 | 2.022 → 1.835 | 2.171 → 1.953 | 2.420 → 2.106 |
| Dev 9 | 96 KiB UTF-8 | -15.14 | -19.61 to -11.02 | 0.385 → 0.330 | 0.461 → 0.383 | 0.494 → 0.427 |
| Dev 9 | 8 MiB | 0.92 | -0.91 to 2.53 | 32.332 → 32.640 | 34.866 → 36.004 | 37.289 → 36.338 |
| Held 4 | 1 KiB | -41.16 | -44.02 to -39.11 | 0.040 → 0.024 | 0.063 → 0.054 | 0.140 → 0.120 |
| Held 4 | 512 KiB | -9.48 | -11.18 to -7.94 | 1.942 → 1.769 | 2.116 → 1.893 | 2.201 → 1.973 |
| Held 4 | 96 KiB UTF-8 | -13.31 | -17.08 to -12.39 | 0.363 → 0.311 | 0.437 → 0.370 | 0.486 → 0.406 |
| Held 4 | 8 MiB | 2.46 | -1.49 to 3.91 | 31.474 → 32.097 | 32.968 → 34.321 | 33.905 → 35.767 |
| Held 9 | 1 KiB | -41.67 | -44.41 to -33.38 | 0.047 → 0.027 | 0.102 → 0.055 | 0.118 → 0.084 |
| Held 9 | 512 KiB | -7.86 | -14.87 to -5.46 | 2.207 → 1.972 | 2.415 → 2.164 | 2.562 → 2.310 |
| Held 9 | 96 KiB UTF-8 | -21.18 | -23.37 to -19.33 | 0.447 → 0.349 | 0.512 → 0.408 | 0.560 → 0.485 |
| Held 9 | 8 MiB | -6.54 | -8.97 to 1.92 | 38.140 → 35.311 | 48.897 → 38.343 | 49.356 → 39.045 |

In the planned runs, no increase exceeded both 10% and its absolute limit of 0.25 ms at 1 KiB,
1 ms at 512 or 96 KiB, or 5 ms at 8 MiB. The 8 MiB file exactly matched a **reduced 8 MiB cap**.
Its traced peak rose by 532,509 bytes and three paired point estimates were slower. All four
intervals included zero. Inputs near the default 256 MiB cap remain unmeasured. The full
export still has to fit in memory.

## Additional replay changed the decision

Reviewers should include the execution of the [published recipe][original] on CPU 4.
The earlier tables describe the two planned runs. On replay, [A](replay-A-57203-4.json)
again failed 12 of 18 constrained calls per panel. [B](replay-B-57203-4.json) and
[C](replay-C-57203-4.json) passed all 18 on each panel. The independent guard matched
byte for byte. The [splitter estimate](replay-split-dev4.json) was 15.70%, again below target.

The [development timings](replay-time-16711-4.json) passed.
The [confirmation timings](replay-time-57203-4.json) crossed the 8 MiB veto.
**P95 rose from 36.816 to 42.373 ms** across 24 calls per arm, an increase of
5.557 ms (15.09%). The median paired change was +3.13% (95% interval −0.96% to
+6.72%). The three slowest candidate calls occurred in one block. The p95 estimate
depends on the second slowest call in this small sample. The result still fails
the registered rule. Keep [the patch][bounded] in draft after the [follow-up](hint-result.md).
All additional files use the `replay-` prefix.

[original]: https://github.com/lazarevtill/Morgan/blob/816b3e840c79a8c77330bd6015bda4789e7f3ff4/docs/measurements/2027-01-01-import-preview/replay.md
[bounded]: https://github.com/lazarevtill/Morgan/pull/218

## Integrity checks

Reviewers can inspect the [independent checks](guard.py.txt) and [CPU 6 receipt](guard.json)
for short reads, growth, exact and excess lengths, broken UTF-8, malformed JSON and read errors.
They checked credential refusal, role filtering, both destinations and sanitized CLI errors,
with settings, SQLite connections and network connections blocked. Related tests passed on
Linux (119) and Windows (five preview tests), along with static checks. The mutating import
path was outside this experiment.

## Splitter decision

Benchmark engineers can compare [CPU 4](split-dev4.json) and [CPU 9](split-dev9.json) against
the [generated inputs](split-manifest.json). The [existing test comment][length] motivated
87,000 characters as a long turn. It supplies no estimate of how often such turns occur.
O substitutes known piece counts and retains screening. It estimates available time without
producing usable pieces. Values are median paired savings in percent, CPU 4 / CPU 9.

| Form | 87,000 characters | 1 million | 3 million |
| --- | --- | --- | --- |
| Unbroken ASCII | 19.02 / 17.69 | 55.08 / 54.32 | 75.70 / 75.92 |
| English paragraphs | 6.72 / 8.49 | 49.94 / 47.99 | 76.98 / 77.32 |
| Cyrillic lines | 18.36 / 18.92 | 66.71 / 67.22 | 83.54 / 84.35 |
| Mixed whitespace and emoji | 22.43 / 22.83 | 77.75 / 79.62 | 92.92 / 93.29 |

Eight balanced blocks used 16 calls per arm and form at 87,000 characters and two at stress
sizes. Giving forms equal weight within each block yielded 16.96% (95% interval 14.54–17.71%)
and 17.41% (13.32–19.33%). Instrumentation added 0.39% and 1.69%, with split fractions of
13.40% and 13.22%. Savings on the 128-turn control were 0.42% and 1.44%.

Both primary upper bounds fell below 20%. Stress results could not override that rule.
Neither alternative splitter advanced to implementation. Seed 60337 remains unmeasured.

[length]: https://github.com/lazarevtill/Morgan/blob/9226100f5596468749b3f58f12690eca59c704ae/tests/unit/app/test_chatgpt_import.py#L154
