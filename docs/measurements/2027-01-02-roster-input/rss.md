# Where the development RSS peaks occur

Maintainers can use this diagnostic to distinguish fixture generation from actual
reload costs. This is an exploratory follow-up to the [frozen study](protocol.md).
It does not rescore the experiment or access confirmation. No model runs.

## Observations

Operators should compare the frozen runs with the separate observations. The original
median process high-water mark rose from 94,096 to 126,660 KiB on CPU 11. In reverse
arm order it fell from 126,584 to 95,120 KiB on the independent operator's CPU.
These high-water marks include synthetic input generation and verification.

On CPU 5 the [instrumented runs](observations.jsonl) repeated the full development
sequence. Each arm reached the higher band once with local writes and tracing. In
both cases the peak rose during fixture creation for the oversized input, before
the service read it. The writer pads and normalizes two roughly 16 MiB buffers
while this process still has a large resident footprint after the preceding exact
cap operation. The underlying reason for variable retention remains unresolved.

With a separate process generating each input and tracing off, A reached 91,312
to 91,444 KiB and B reached 91,816 to 91,884 KiB. The medians were 91,436 and
91,832 KiB, an increase of 396 KiB. With child writes and tracing enabled,
the medians were 93,520 and 93,356 KiB. All behavior digests match. These results
cannot establish reduced RSS or exclude effects on longer-running workers.

## Replay

Independent reviewers need the same versions and environment as the frozen study,
with [rss.py.txt](rss.py.txt) beside its unchanged driver. Set `checkout_a` and
`checkout_b` to the two clean trees and `observer` to the script's absolute path.
Use the frozen A and B commit IDs and a fresh `out` directory for these Bash commands.

```bash
set -eu
for mode in local-trace local-plain child-plain child-trace; do
  for arm in A B B A A B; do
    if [ "$arm" = A ]; then cd "$checkout_a"; else cd "$checkout_b"; fi
    export PYTHONPATH="$PWD"
    taskset -c 5 timeout 60 python -B -P "$observer" "$mode" "${!arm}" >> "$out/observations.jsonl"
  done
done
```

Each stage records current Linux `VmRSS` and process `ru_maxrss` in KiB in that order.
They use different counters and can differ slightly. Child mode creates each fixture
in a separate process, excluded from both counters. Plain mode omits tracing. An
initial [instrumentation check](smoke.json) used local tracing on A only and is
excluded from the paired observations.
