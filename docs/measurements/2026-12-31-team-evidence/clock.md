# Controlled UTC for the team evidence comparison

Reviewers should exclude the first instrumentation attempt from timing claims. Runner
`464e3f6296314f78e06bbe3c7b4451270b712de7` stopped inside a worker warmup on
`start <= observed_at <= end`. There was no completed score, no development receipt
and no confirmation run. An independent [clock sample](clock.json) saw 14 backwards
wall-clock steps over 75 monotonic seconds on this host. Steps exceeded five seconds.
The failure alone cannot identify which clock step affected a particular request.

## Replacement measurement

Benchmark engineers should repeat the [frozen workload](protocol.md) with this single
change before accepting any timing. In both reader subprocesses, anchor UTC at startup
and advance it by the elapsed monotonic nanoseconds. Use that clock for the route's
portable observation and for both request bounds. Require the same inclusive time
window with a zero UTC offset. Do not drop a call, widen the window or change the service
on disk. Keep real past event dates, unchanged writer behavior, UTC parsing, all response
checks and the original `perf_counter_ns` timer. All acceptance thresholds stay fixed.

This measures a local ASGI route with a controlled observation clock. Check unmodified
clock behavior separately with the independent functional fixtures. Make no claim about
absolute clock accuracy, networks or deployments. Keep the first failure in the decision
record. Do not repeat a completed run to change a decision.

## Reproduce the host check

Operators diagnosing similar hardware can run [this sampler](clock.py) with Python 3.12
on one processor. Each jump entry gives the sample number, preceding and current Unix
time in nanoseconds and monotonic elapsed nanoseconds. The sampler records backward steps
and differences over 100 ms. It changes no clock settings.

```bash
taskset -c 4 python -B docs/measurements/2026-12-31-team-evidence/clock.py
```
