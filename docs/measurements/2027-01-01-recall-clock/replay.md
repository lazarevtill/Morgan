# Reproduce the revision clock screen

Use the pinned inputs below to verify the development decision and audit the timing outlier.

## Investigate the first cell after scoring

Benchmark reviewers can inspect one recurring outlier separately. In all 64 measured
workers, call 18 of the first 32 timed requests took more than 10 ms. No other call
in that cell did. The registered gate includes every call.

Check whether the slowest timed call in each fresh worker contains an automatic
generation-2 garbage collection occupying at least half the call. Use all four arms
once on CPU 4 and once on CPU 9, one at a time. Keep collection enabled with default
thresholds. Record every duration and overlap, even if instrumentation changes the
position. This post-hoc probe cannot identify a cause in an earlier uninstrumented
process or alter the adoption decision.
