# Can the idle case use exactly the old path?

Storage reviewers should keep [the first cursor][b] rejected. It asked SQLite for a change
counter and a read transaction even when the index was complete. The [first study][study]
found a control slowdown on CPU 9. The extra 13 SQLite instructions cannot establish its
cause. Before another implementation, test whether the idle control itself is reproducible.

## Identical-code screen

Benchmark operators should run the [previous driver][driver] unchanged with the two
previously prepared development databases, retaining their [CPU 4][cpu4] and [CPU 9][cpu9]
hashes. Keep [the previous environment][prior] and use only [A][base]. Each CPU
runs 24 pairs of identical fresh processes, `run dev DIR noop`, in isolation from other
timings. Save every sample. Within each six-pair block assign nominal first and second
arms in balanced random order. Use Python 3.12 `random.Random(37091)` and shuffle
`[0, 0, 0, 1, 1, 1]` anew four times without resetting the generator. A zero places
the nominal control first on CPU 4. Reverse every pair on CPU 9. Require matching
outputs and database hashes throughout.

Stop if either clock on either CPU sees an absolute median relative difference above
10% together with an absolute median paired difference above 5 ms. Also require the
95% paired interval for each clock to overlap the ±10% region. Use the original
percentile procedure with 24 pairs and 10,000 draws. Allow up to 180 seconds per CPU.
One run per CPU. No retry for a more favorable outcome.

## Conditional follow-up

Engineers should proceed only if this screen passes. Keep A's exact first statement.
Pay for a reusable cursor only once the first batch has returned work. The next
unrestricted query can capture a seek position and the change counters. This costs one
extra short prefix on long runs. Keep staged-ID exclusion, the full check at exhaustion,
the final locked query and the retry policy. A cached list of future texts risks sending
obsolete evidence. A new index, a new schema and changes to batch size are excluded.

Use fresh development (seed 39173, 8,224 rows) and confirmation (seed 18913, 8,225 rows).
The former confirmation remains closed. Do not change [thresholds][prior]. Require
21 wins out of 24, 24-pair intervals using 10,000 draws, the same balanced ordering
as the screen and 24 rotations of the six cells by block index. Run at most once per
panel per CPU. A control regression on either operator ends the experiment. Require
identical no-work SQL sequences and VM counts on both operators, plus explicit
second-batch erasure with both kinds of writer. Keep the existing lifecycle gates.

[b]: https://github.com/lazarevtill/Morgan/tree/6488b863c40ed1a881beae32a1a03f72cfbbd076
[base]: https://github.com/lazarevtill/Morgan/tree/83579f02bea8a92e231df99f4bde61dfb7363764
[study]: ../2027-01-01-stage-cost/dev-9-score.json
[prior]: ../2027-01-01-stage-cost/protocol.md
[driver]: ../2027-01-01-stage-cost/bench.py.txt
[cpu4]: ../2027-01-01-stage-cost/dev-manifest-4.json
[cpu9]: ../2027-01-01-stage-cost/dev-manifest-9.json
