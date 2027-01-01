# Should a small preview reserve the entire input allowance?

Import maintainers can use this study to check the [count-only preview][adr].
It evaluates two costs separately at Morgan
`9226100f5596468749b3f58f12690eca59c704ae`. Use only generated files.
Commit the decision rules and fixture generators before primary execution.
No new import format or runtime option is under consideration.

## File read and capacity

Engineers should check whether CPython's [buffered read][io] reserves the
requested 256 MiB plus one byte even for a small file. On a constrained
process that allocation might fail before decoding a valid export.

Run real preview CLI dispatch in fresh CPython processes. After identical
imports set [address space][as] headroom to 64, 128 or 384 MiB above
current process size. Use `/proc/self/statm` and the system page size.
Do not change a host setting. Run each case twice with each headroom.

- A uses the normal preview at the default limit.
- B, a diagnostic lower-cost control, gives A the known fixture size
  as its byte cap in that process. No size hint is safe as proof of EOF.
- C, only if A fails a parseable case, uses bounded 64 KiB binary reads
  into one buffer. Keep the same hard byte cap, observe at most one
  excess byte and decode once. Avoid relying on a separate file stat.
  Compare with a size-hinted read only if C fails a latency or RSS gate.

Each panel covers three valid JSON exports. Use a small single conversation,
a multi-turn export around 512 KiB and a multibyte case crossing a 64 KiB
read boundary. Vary conversation IDs, authors, layouts and text between
panels. Include both destinations. Development seed 16711 and held seed
57203. Freeze bytes, counts and hashes before scoring. Reserve confirmation
until C passes development. Compare status and exact reports. Count a
`MemoryError` separately. Any other unexpected error stops the comparison.

Require B and C to succeed in every trial. Require at least one
repeated A failure at 64 or 128 MiB and success at 384 MiB for every
input. Use separate runs of the entire preview function at default limits
to measure traced peak allocation, observed process peak RSS and latency.
Report virtual address reservations separately from resident use. Require
at least 128 MiB and 80% lower peak traced allocation on the small
file. No claim about saving that much physical memory follows.

Time the small, medium and multibyte controls plus an 8 MiB valid JSON
export at an exactly matching **reduced** 8 MiB cap to exercise the limit.
Use warm filesystem caches, eight alternating A/C blocks with one warmup
and 12 measured calls per arm for the three ordinary cases, three for
the reduced cap. Compare paired block medians and p95. Reject a median
or p95 increase over 10% and 0.25 ms on small, 1 ms on medium and
multibyte, or 5 ms on the near-limit control. Reject a peak RSS increase
above 10% and 4 MiB. Report p99 descriptively. No saving in time is required.

For latency, alternate AC and CA blocks. Use a fresh worker per arm
and block. Check output outside each timed call. Compare the median of
the eight block medians and the nearest-rank p95 of all samples per arm.
Report the median paired relative change with a percentile interval
over 10,000 resamples of whole paired blocks (seed 301). With 24 or 96
calls per arm, nearest-rank p99 is the maximum. Compare total process
peak RSS on like-for-like single-preview workers, separate from timing.
Check both Linux VmHWM for the worker image and ru_maxrss for the whole
process, since a fork may start with the generator's resident footprint.
Apply the gates per case, panel and CPU. One failure blocks acceptance.

Use exact-cap and cap-plus-one controls with multibyte input, truncated
UTF-8, malformed JSON, short reads and length changes. Require identical
project and role counts, refusal before decoding oversized input, the
same sanitized errors and no database, model or settings access. Retain
the existing credential screening and lifecycle tests. The explicit
mutating import is outside this file-read proposal.

## Splitter attribution

Benchmark authors should separately check whether changing the splitter
could save at least a fifth of total preview time. Repeated suffix
[slicing][slice] may copy more than the original input many times.
Compare A with O, a count-only oracle returning a range sized from each
precomputed split count, in call order. Check all inputs and outputs
outside timing, require count exhaustion, and retain every other operation
including screening. I wraps A's splitter in a monotonic timer. Report
I/A instrumentation overhead and the split fraction. The oracle is a
diagnostic estimate of available time, never an import algorithm.

Use development seed 31051 and independent seed 60337. Keep the latter
unmeasured unless the screen supports a candidate. Generate compact UTF-8
JSON (non-ASCII kept) with a single 87,000-character turn in each of four
forms. Use an unbroken ASCII run, English paragraphs, Cyrillic lines and
mixed Unicode whitespace with emoji. Repeat seeded blocks of 200 to 800
characters. Also test 1M and 3M characters per form for scaling and a
128-turn control cycling 80, 512, 2,048 and 5,999 characters per turn.

Use eight order-balanced blocks with one warmup and 16 measured calls
per arm per block on ordinary and 87k workloads, two per stress case.
Compare medians per arm within each paired block. Report 1 − O/A for
each form and weight the four forms equally for the 87k primary result.
Use a paired 10,000-draw bootstrap across blocks, seed 301. Require
I/A at most 1.10 on the primary workload to rely on the timed breakdown.

Reject both moving-window slices and bounded start/end searches if the
primary upper 95% endpoint is below 20%. Defer if the point estimate is
under 30% or the lower endpoint is below 20%. Stress wins cannot rescue
a failed gate. Demand this margin because a real splitter still has to
materialize the pieces. Any later change must save at least 20% on 87k
with seven of eight wins on both panels and CPUs, with no regression
above 10% in p95, ordinary input, peak usage, fresh or resumed imports.
Require identical ordered pieces, IDs, screening, project routing,
immutable replay, conflicts and persisted state.

## Execution budget

Reproducers can run one timing process at a time on Linux CPython 3.12.
Pin the first run to CPU 4 and independent reproduction to CPU 9 on the
same machine. Allow 10 minutes per panel per driver and 512 MiB per
worker within a 2 GiB total RAM budget. Limit fixture scratch to 40 MiB,
generating large cases in sequence. Use private temporary directories
and no live accounts, credentials, models, network or provider spend.
The trials measure generated local imports, without retrieval or answer
quality claims.

[adr]: ../../decisions/import-preview.md
[io]: https://github.com/python/cpython/blob/v3.12.3/Modules/_io/bufferedio.c#L1636-L1649
[as]: https://docs.python.org/3.12/library/resource.html#resource.RLIMIT_AS
[slice]: https://github.com/python/cpython/blob/v3.12.3/Objects/unicodeobject.c#L11112-L11140
