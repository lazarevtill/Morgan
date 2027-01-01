# Can a preview release the binary input before parsing?

Import maintainers can use this independent allocation experiment to evaluate a revision to
[draft #218][draft]. The bounded reader fixed allocation failures but failed a later latency
check. Its [15.09% p95 regression][prior] and the [inconclusive first-read hint][hint] stand.
The question here is whether shortening the raw buffer's lifetime improves peak memory at
a fixed, reduced size while preserving every original behavior, capacity and latency gate.

## Immutable comparison

Benchmark engineers should use clean Linux checkouts with identical dependencies. The
current base `d046439ec52519357627ae08ec51989b933b0056` has the same memory package
as the original base. Use the earlier [capacity and timing drivers][drivers] unchanged
where possible, with one process pinned to the chosen logical CPU at a time.

- A is `9226100f5596468749b3f58f12690eca59c704ae`, the single capped read.
- B sets A's byte cap to the known size as a capacity diagnostic only.
- C is `ae2b3fa9d2edbae854d1ae24daf8b770140cb227`, the existing draft. It extends
  one bytearray in 64 KiB blocks, checks overflow, then calls the JSON reader while the
  raw input is still in scope.
- E keeps C's reads and returns decoded UTF-8 from a private helper. The helper ends before
  JSON parsing starts. No size hint, new argument, filename rule or mutating import change.
- Isolate early release on the one-read path as a separate diagnostic. On a tiny export
  at the default cap, verify whether it can correct A's pre-decode allocation failure.

Use fresh synthetic inputs. Freeze the generator and input hashes for seed 44221
(development) and 73513 (confirmation) before any candidate run. Use different prose,
routing parity, role order and layouts. Preserve the matched sizes, both destinations,
and a Unicode character straddling the 64 KiB read boundary. Generate no private data.
Commit the product and all scoring scripts before measuring. Do not inspect confirmation
outcomes unless both development runs pass.


## Capacity and allocation

Reviewers should separate reserved address space, peak Python allocations and resident
pages. Each worker must produce the exact expected counts and routing, with no other
file, model or settings access from the preview. Run both C and E against all 19
[stream and CLI controls][guard], including short reads, growth, truncation, cap plus
one before malformed UTF-8, sanitized failures and absent partial reports.

Use a fresh process for each row. Run the CLI twice per headroom (64, 128, 384 MiB
above the warmed process size) on 1 KiB, 512 KiB and 96 KiB exports. A must repeat a
memory failure in at least one constrained cell per file and succeed at 384 MiB.
B, C and E must pass all 18 trials each. Require E to save at least 128 MiB and 80%
of A's traced peak on the smallest file. Record the default 256 MiB limit separately
from B's known length and the following reduced-cap tests.

Use exactly 8 MiB at an 8 MiB limit for the main allocation comparison, distributing
ASCII prose across 16 conversations of 127 short turns each. Trace the full preview
in six fresh matched trios in the order below. Require at least 20% lower peak traced
bytes for E than **each** of A and C in every trio. Avoiding one full copy among
roughly three live representations should recover a material fraction even with
JSON objects in memory. Report the range. No claim about physical memory follows.

Repeat traced and untraced checks once per arm at the same size for three controls.
Use many short escaped Unicode fragments, literal non-BMP text and a single large
escaped metadata field. The JSON parser or UTF-8 decoder may now dominate. Report
separate savings, never extrapolate to shapes below 20%. Compare untraced peak RSS
on every shape, including the four primary sizes. Reject any increase above both
10% and 4 MiB on either Linux VmHWM or ru_maxrss compared to A or C. Apply the same
regression limit to traced allocation on the extra shapes. Record the one-read
early-release diagnostic on the 1 KiB file at 64 MiB headroom twice and on the
8 MiB ASCII file with tracing once. This control cannot establish safe short reads.

## Latency and decision

Reviewers can use the [previous timing procedure][hintdesign] to check for new delays.
Time full previews without tracing. Keep every observation in order. Use a fresh
worker per arm and block. Each run uses these six orders eight times.

```text
ACE  ECA  AEC  CEA  EAC  CAE
```

Use a warmup per size followed by 12 calls each on the three ordinary sizes and
three on the 8 MiB ASCII case. Record the median of the block medians, pooled
nearest-rank p95 and p99 and the paired median relative change. For E against A
and C reject any median or p95 increase above **both** 10% and the existing floor
of 0.25, 1, 1 or 5 ms in the order listed above. Reject a clearly worse 8 MiB p95
against C if the upper bound on the saving is negative. Compute 95% percentile
intervals by resampling 48 whole triplets 10,000 times, seed 301. Recompute pooled
p95 for each draw. The 3% speed requirement tested D's additional descriptor logic.
E must instead earn its place by reducing peak allocation under all the latency gates.

Run development on CPU 4, then independently on CPU 9. Follow with confirmation on
4, independently on 9, then repeat the identical confirmation on 4. Stop at the
first failed run. No discarded trials or substitute seeds. A failed safety or
correctness check rejects the change. Keep the earlier negative findings even if
this new revision passes. Require a clean product test suite and independent review.

## Limits

Reproducers should allow one Linux CPython 3.12 worker at a time, 512 MiB per worker,
100 MiB of scratch, 600 seconds per panel and about 35 minutes for the full sequence.
Use no model, network, private archive or purchased inference. These tests cover a
count-only preview and establish no general result about retrieval or ingestion.

[draft]: https://github.com/lazarevtill/Morgan/pull/218
[prior]: https://github.com/lazarevtill/Morgan/blob/88eebec03da7ec0521482fa1aad0cc52d46105e6/docs/measurements/2027-01-01-import-preview/README.md#additional-replay-changed-the-decision
[hint]: https://github.com/lazarevtill/Morgan/blob/88eebec03da7ec0521482fa1aad0cc52d46105e6/docs/measurements/2027-01-01-import-preview/hint-result.md
[hintdesign]: https://github.com/lazarevtill/Morgan/blob/88eebec03da7ec0521482fa1aad0cc52d46105e6/docs/measurements/2027-01-01-import-preview/hint.md
[drivers]: https://github.com/lazarevtill/Morgan/tree/88eebec03da7ec0521482fa1aad0cc52d46105e6/docs/measurements/2027-01-01-import-preview
[guard]: https://github.com/lazarevtill/Morgan/blob/88eebec03da7ec0521482fa1aad0cc52d46105e6/docs/measurements/2027-01-01-import-preview/guard.py.txt
