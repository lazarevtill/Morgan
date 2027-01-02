# Do two keyword scans justify a turn-write change?

Storage maintainers can use this study to decide whether to combine the two
empty keyword replacements made by an atomic chat turn. **Stop before
implementation.** At 4,096 existing events the projected saving after the
extra probe was 18.56–20.08% of write time. [The screen](protocol.md)
required 25%. No runtime code changed.

| HYPOTHESIS | OWNER | BASELINE | CANDIDATE | DATASET | QUALITY DELTA | COST DELTA | SECURITY | INDEPENDENT REPRODUCTION | DECISION | EVIDENCE | NEXT STEP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Two absent IDs justify a shared check | Persistence | Ordinary atomic writes | Isolated two-ID SQL probe | 32, 512 and 4,096 synthetic events | Rank effects untested | Estimated opportunity below 25% | No deletion skipped | Same decision and state digests on two CPUs | REJECT | [First](turn4.json), [second](turn9.json) | Retain ordered replacement |

## What was timed

Benchmark authors can compare end-to-end writes with isolated SQL.
Each cell has eight blocks of 16 measured turns per arm, plus two warmups
per block. Each arm committed both events and their history through the
gate. The probe ran on a third clone before each corresponding write in
a separate write transaction. Cloning, generation capture and the initial
evidence read were outside all timers. The write included evidence
revalidation on eight turns per block.

Each row gives the median of eight block medians in milliseconds. S is stock,
I is instrumented, D sums its two empty deletes per turn and P is the proposed
probe. The ratios are medians of block ratios. Net means (D − P) / I,
an estimate excluding integration overhead. Validity requires I/S ≤ 1.10.
The primary cases also require D/I ≥ 50% and Net ≥ 25%.

| CPU | Mode / events | S | I | D | P | D/I | Net | I/S |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | none / 32 | 2.499 | 2.522 | 0.066 | 0.034 | 2.63% | 1.23% | 1.003 |
| 4 | none / 512 | 2.736 | 2.723 | 0.221 | 0.117 | 8.12% | 3.90% | 0.998 |
| 4 | none / 4096 | 5.639 | 5.662 | 2.221 | 1.164 | 39.47% | 19.44% | 1.000 |
| 4 | fake16 / 32 | 2.998 | 3.222 | 0.066 | 0.036 | 2.13% | 0.90% | 1.033 |
| 4 | fake16 / 512 | 3.514 | 3.477 | 0.220 | 0.119 | 6.32% | 2.95% | 0.989 |
| 4 | fake16 / 4096 | 6.111 | 5.551 | 2.201 | 1.157 | 39.65% | 18.56% | 0.946 |
| 9 | none / 32 | 2.496 | 2.474 | 0.066 | 0.034 | 2.67% | 1.27% | 0.988 |
| 9 | none / 512 | 2.808 | 2.759 | 0.235 | 0.117 | 8.43% | 4.14% | 0.984 |
| 9 | none / 4096 | 5.121 | 5.348 | 2.208 | 1.171 | 41.72% | 20.08% | 1.045 |
| 9 | fake16 / 32 | 2.540 | 2.667 | 0.071 | 0.035 | 2.62% | 1.30% | 1.056 |
| 9 | fake16 / 512 | 3.211 | 3.251 | 0.253 | 0.133 | 7.57% | 3.47% | 1.004 |
| 9 | fake16 / 4096 | 5.771 | 5.762 | 2.343 | 1.220 | 41.31% | 20.01% | 0.994 |

Each mode used WAL, synchronous level 2, 4,096-byte pages and a 1,000-page
checkpoint threshold. At 4,096 events the keyword-only seed occupied
9,420,800 bytes. The 16-dimensional test embedder increased this to 12,554,240.
The two deletes took 122,940 SQLite virtual machine steps versus 65,579 for
one probe. The SQL plans and step counts agreed across modes and CPUs.

## What this rules out

Reviewers should retain ordered replacement. On the smaller controls the
estimated opportunity stayed below 4.15%. No evidence here justifies changing
the identity, schema, rollback or erasure contract.

Each block produced matching digests for the last 36 keyword, episodic and
history rows. Only synthetic writes without stale keyword rows were timed.
This cannot establish safety with orphan entries, equivalence for failures,
throughput under contention or savings on a live model's response time.
There was no candidate to evaluate on confirmation.

## Reproduce the screen

Engineers can follow the [replay guide](replay.md) or inspect the
[driver](../../../tests/benchmarks/turn_write.py) at
`461898f96f3cbd4df2a47679452cf068335a94b4`, on Morgan
`9226100f5596468749b3f58f12690eca59c704ae`.
The first execution took 22.97 s and peaked at 55,176 KiB. The independent
one took 25.64 s at 55,160 KiB. Both used the same Ryzen AI Max+ 395 under WSL2.
The archived JSON includes all timings, SQL plans, fixture hashes and versions.
See the [research ledger](wave.md) for related work and the next priorities.
