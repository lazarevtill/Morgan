# Why the import preview should release its input buffer

Import maintainers can use this report to review [#218][pr]. **Accept the revised
reader for the measured workload.** The CLI reported the correct counts in all 90
constrained trials, up from 30. Peak traced allocation fell by 30.62–30.71% on
two 8 MiB exports with 2,032 short ASCII turns. The reduction **did not carry over
to literal non-BMP text**. Both findings repeated independently on the same host.

The [original trial][original] found a capacity problem. Its first bounded reader
failed a further latency check (+15.09%, +5.56 ms p95). A file size hint missed its
separate target. Those decisions stand. This [new experiment](protocol.md) kept
the original latency vetoes and tested a different change with new synthetic files.

## Which change helped

Reviewers can separate the cost of requesting bytes from the cost of keeping them.
[Main A][a] asks for 256 MiB plus one byte. [Draft C][c] grows a bytearray in
requests of at most 64 KiB. [Revision E][e] makes the same requests, decodes once
and lets the buffer leave scope before calling the JSON parser.

```mermaid
flowchart LR
    File[Caller-selected export] --> Limit[Read up to cap plus one byte]
    Limit -->|Oversized| Refuse[Sanitized failure]
    Limit -->|Fits| Decode[Decode complete UTF-8]
    Decode --> Release[End buffer lifetime]
    Release --> Parse[Validate JSON and conversation IDs]
    Parse --> Count[Screen and count by destination]
    Decode -->|Invalid| Refuse
    Parse -->|Invalid| Refuse
```

At the production cap, every 64 and 128 MiB headroom trial failed with
`MemoryError` on A. Both C and E completed 30/30 trials at each level. All three
completed 30/30 at 384 MiB. Each trial used a fresh CPython process, with the limit
set relative to its virtual address size after imports. Reports had to match exactly.
The independent [A](confirm-9/A.json), [C](confirm-9/C.json) and [E](confirm-9/E.json)
receipts include the actual limits.

Giving A the [known file length](confirm-9/B.json) as its cap also passed 90/90.
A length sampled in advance cannot prove the stream ended. A separate one-read
[early release control](confirm-9/controls.json) matched E's 8 MiB ASCII peak
exactly but still failed all ten 1 KiB trials at 64 MiB headroom. Smaller read
requests solve the early reservation. Earlier release explains the ASCII saving.

## Allocation and counterexamples

Operators can use these peak traced **bytes** from independent confirmation to see
when JSON shape matters. The first three rows use the normal cap. The last four
use an exactly matching **reduced** 8 MiB cap. Positive percentages mean a saving.
See [frozen counts and hashes](inputs-73513.json) and [extra shapes](confirm-9/controls.json).

| Export | A | C | E | E vs A | E vs C |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 KiB | 268,440,294 | 72,451 | 73,067 | 99.97% | -0.85% |
| 512 KiB | 268,440,294 | 1,694,323 | 1,169,466 | 99.56% | 30.98% |
| 96 KiB, UTF-8 boundary | 268,440,294 | 616,969 | 590,862 | 99.78% | 4.23% |
| 8 MiB, short ASCII turns | 27,393,503 | 27,926,012 | 19,004,350 | 30.62% | 31.95% |
| 8 MiB, many escaped fragments | 24,313,157 | 24,845,666 | 17,310,679 | 28.80% | 30.33% |
| 8 MiB, literal non-BMP text | 50,332,662 | 50,865,171 | 50,865,171 | -1.06% | 0.00% |
| 8 MiB, one escaped metadata value | 21,992,672 | 22,525,181 | 17,310,679 | 21.29% | 23.15% |

The primary saving exceeded 20% in all 30 matched trios against both controls.
The ranges were 30.62–30.71% against A and 31.95–32.04% against C. The six orders
per panel test repeatability on the same input. They add no independent documents.
A large intermediate string can set the peak before a buffer can be released.
The literal case ties C and uses 532,509 more bytes than A.

Resident use was measured in separate untraced processes. No increase exceeded
380 KiB in either VmHWM or ru_maxrss. These counters can differ when ru_maxrss
includes the generator's resident footprint at fork. The claim concerns Python
allocations. No physical RAM saving, fixed overall ceiling or performance near
256 MiB was established.

## Time without tracing

Benchmark engineers can compare full previews on the 8 MiB ASCII case below.
Each link contains all four sizes, all worker timings and all veto decisions.
Each cell lists **A / C / E in milliseconds**. The interval is a 95% bootstrap
over 48 whole triplets. Each run measured 144 calls per arm at 8 MiB and 576 per
arm at each smaller size, for 28,080 timed previews overall.

| Run | Median of block medians | p95 | p99 | E p95 saving vs C [95% interval] |
| --- | --- | --- | --- | --- |
| [dev-4](dev-4/time.json) | 34.02 / 34.89 / 26.10 | 39.10 / 41.20 / 32.30 | 41.44 / 45.45 / 37.33 | 21.59% [10.34%, 27.67%] |
| [dev-9](dev-9/time.json) | 33.29 / 33.58 / 24.95 | 39.63 / 42.13 / 29.87 | 44.64 / 48.78 / 32.31 | 29.09% [19.01%, 33.75%] |
| [confirm-4](confirm-4/time.json) | 35.49 / 36.24 / 27.29 | 40.26 / 40.09 / 32.79 | 43.43 / 44.55 / 35.45 | 18.22% [13.70%, 27.97%] |
| [confirm-9](confirm-9/time.json) | 35.50 / 35.97 / 27.00 | 41.64 / 43.68 / 34.32 | 44.65 / 47.02 / 38.74 | 21.43% [11.60%, 26.67%] |
| [replay-4](replay-4/time.json) | 33.54 / 35.16 / 26.76 | 42.00 / 41.42 / 30.91 | 45.70 / 43.37 / 33.99 | 25.37% [19.41%, 27.85%] |

All five runs passed. E sometimes took longer on small files. For example, p95
on the first development run rose from 0.0507 to 0.0627 ms relative to C, a
23.6% increase below the 0.25 ms absolute veto. Do not infer a general speedup.

## Integrity and independent checks

Reviewers can verify the failure and storage boundaries separately from the timings.
The [Linux](parity-linux.json) and [Windows](parity-windows.json) checks used the
same [additional fixture](parity.py.txt). A harness that also blocked the Windows
event loop's own socket setup was corrected to restrict the check to previews.

| Invariant | Check and result |
| --- | --- |
| Hard byte limit and delivery order | Eight stream and 11 CLI cases passed for [C](confirm-9/guard-C.json) and [E](confirm-9/guard-E.json) on each run. Overflow takes precedence over invalid UTF-8. |
| No additional authority | The preview opened no database or model connection, read no Morgan settings and never printed partial reports or source content. |
| Eligibility and routing | A UTF-8 symbol crossed byte 65,535. The same preview predicted one archive chunk and two holdout chunks before and after import. |
| No change to memory | Database file hashes were equal across preview. A separate synthetic import wrote three records on first use and zero on replay. |
| Unchanged interfaces | The CLI, report schema, screening, splitter and mutating import path are unchanged. No model or service is required for preview. |

The comparison ran on an AMD Ryzen AI MAX+ 395 host under Ubuntu 24.04 WSL2,
CPython 3.12.3 and SQLite 3.45.1. An independent engineer started with clean
checkouts on CPU 9 and recomputed the decisions from raw rows. The first
engineer used CPU 4, including a final confirmation replay. There was no
concurrent timing. An additional 119 Linux tests and five Windows preview
tests passed. Ruff, formatting, mypy and Bandit passed on E.

See the [replay guide](replay.md), [checksums](files.sha256), [decision log](wave.md),
[development manifest](inputs-44221.json) and [frozen driver commit][driver].
This result says nothing about answer quality, retrieval accuracy or external providers.

[pr]: https://github.com/lazarevtill/Morgan/pull/218
[original]: ../2027-01-01-import-preview/README.md
[a]: https://github.com/lazarevtill/Morgan/blob/9226100f5596468749b3f58f12690eca59c704ae/morgan_brain/app/chatgpt_import.py
[c]: https://github.com/lazarevtill/Morgan/blob/ae2b3fa9d2edbae854d1ae24daf8b770140cb227/morgan_brain/app/chatgpt_import.py
[e]: https://github.com/lazarevtill/Morgan/blob/420b4a805f8485beebf4e449b648b223a0f9b56f/morgan_brain/app/chatgpt_import.py
[driver]: https://github.com/lazarevtill/Morgan/commit/b1d6041ef680b1ee651b1f463ec7b3c3fa32d16b
