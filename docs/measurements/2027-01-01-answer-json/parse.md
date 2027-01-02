# Additional CPU check for unique JSON names

Maintainers can use this post-implementation diagnostic to estimate the local cost of
`validate_answer`. It is separate from the [correctness decision](protocol.md).
Retrieval, model generation, chat budgets and persistence are outside the timed region.
The correctness panel covers audit precedence. No end-to-end latency follows from this test.

## Matched calls

Reviewers can inspect the [frozen generator](parse.py.txt) for the exact strings. Use compact
ASCII-escaped JSON with unique member names. Test valid 80-character and 512-character answers
citing one and four records respectively, escaped multilingual text citing two, an abstention
and 8,192 characters citing 32. Require `citation_invalid` for 8,193 characters, 33 supplied
citations and a missing ID. Compare every model field or exact exception type and reason before
warming up. Check every timed outcome after each block. Abort on any mismatch.

## Procedure and review flags

Reproducers need clean baseline A and candidate B checkouts at the hashes pinned in the
script, one shared Linux Python 3.12 environment and a single pinned CPU. Run from a
disposable home with no model or external service.

```sh
export PYTHONHASHSEED=0 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
taskset -c 4 python -B -P "$SCRIPT" "$BASE" "$CANDIDATE" > parse-4.json
```

Run eight sequential process pairs alternating AB and BA. Each fresh worker warms every
case 100 times, then shuffles 1,000 copies of each by seed 3022 plus zero-based pair number.
Keep normal garbage collection. Retain all calls. Measure individual calls including exception
handling with `perf_counter_ns` and each complete loop with `process_time_ns`, including
bookkeeping. The equal-weight mixture is synthetic. Report the median of eight block p50,
p95 and p99 nearest ranks for each arm and case, with medians of paired absolute and
relative increases. Block summaries store nanoseconds in that percentile order. CPU time
is divided by 8,000 calls.

For each ordinary length independently, resample eight whole paired median differences
10,000 times with seed 301, using the nearest-rank central 95% interval. Request review
if either median increase exceeds 10 microseconds with positive lower endpoint, or if
the maximum valid p95 increases by over 100 microseconds. These absolute flags avoid
treating a large percentage of a small parse time as an automatic rejection. They are
engineering checks on one host, with eight blocks and correlated calls.
