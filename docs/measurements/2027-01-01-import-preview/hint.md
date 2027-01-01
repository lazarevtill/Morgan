# Can a bounded first-read hint avoid the tail cost?

Import maintainers should use this preregistration for a single alternative D.
The additional [replay of C](README.md#additional-replay-changed-the-decision)
crossed the p95 limit at 8 MiB. This decision stands. The extra time may reflect
copying or host noise. A larger sample can separate them more clearly than the
previous second slowest observation of 24. D is worth extra code only if it also
offers an advantage over C on that workload.

## Scope and controls

Reviewers can check that D changes only how the count-only preview reads bytes.
Use the original [protocol](protocol.md) for all unchanged rules.

- A is main at `9226100f5596468749b3f58f12690eca59c704ae`. For capacity alone
  include B, the known-size diagnostic on A. C at `ae2b3fa9d2edbae854d1ae24daf8b770140cb227`
  provides the simpler bounded alternative.
- D may ask the open descriptor for a regular file's size to choose the first
  read. Keep the hint between 64 KiB and 8 MiB and within the actual cap.
  Use 64 KiB blocks if unavailable, ineligible or outside that range. Avoid
  copying the first block when it is the whole input.
- Never trust a size as proof that a file fits, has ended or is too large.
  Keep reading after short reads and guard against overflow before decoding.
  Read at most the limit plus one byte. Retain all 19 checks and add descriptor
  tests for a smaller or larger file, growth, truncation, EOF after short reads,
  unavailable information, huge sizes, a nonregular stream and overflow before
  malformed text. Block on any lifecycle or output change.

Generate fresh inputs of the same sizes with seeds 27931 (development) and
68447 (confirmation), new wording and layouts, both projects and a UTF-8 boundary.
Commit both manifests and the drivers before scoring. Reuse the capacity driver
with the new generator on each named checkout. Require the original capacity,
allocation and RSS gates against A in each panel and run. Keep C descriptive.

## Timing and decision

Benchmark engineers should keep every call and record schedule noise without
using it to remove any observation. Run the complete development panel first on
CPU 4 then independently on CPU 9. Stop before confirmation on any veto. After
both pass, run confirmation on each CPU, then the identical confirmation recipe
once more on CPU 4. Stop on failure. No re-selection of C or replacement seeds.

Use 48 triplets per CPU and panel. Repeat this sequence eight times, with a fresh
worker per arm and one warmup per input. The order balances all six permutations.

```text
ACD  DCA  ADC  CDA  DAC  CAD
```

Measure 12 ordinary and three reduced-cap calls per case per worker. This gives
576 observations per ordinary case and 144 at 8 MiB per arm. Report pooled
nearest-rank p95 (548th and 137th), p99 and median of block medians. Apply the
original median and p95 vetoes against A to the **entire** fixed run per CPU,
panel and workload. Compare D to C under the same limits. Report the paired
change and its 10,000-draw bootstrap (seed 301). Record UTC boundaries, elapsed
monotonic time, process CPU time and context switches for diagnostics.

To justify the extra code, require D to reduce 8 MiB p95 versus C by at least
3% with a positive 95% lower bound in every confirmation run. At a typical
35 ms this is about 1 ms. Resample whole triplets with replacement, recomputing
the pooled p95 saving in each draw, 10,000 draws with seed 301, percentile
endpoints 250 and 9,750 (one-based). A clear loss or hard veto rejects D.
An inconclusive advantage defers D. Keep one host, no network, one timing
worker at a time, under 512 MiB per worker and 10 minutes per panel per run.
