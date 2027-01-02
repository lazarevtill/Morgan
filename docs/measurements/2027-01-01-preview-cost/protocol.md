# Should a fresh preview verify its observation twice?

Team client maintainers can use this screen to decide whether a projection change
could save enough time to justify changing an integrity boundary. On
`9226100f5596468749b3f58f12690eca59c704ae`, the export verifies its complete
observation. The public projector verifies it again. A retained observation needs its
own independently anchored verification in every case. No product change is authorized
by this cost measurement.

## Attribution

Benchmark engineers should measure the synchronous SDK's complete fresh preview through
the authenticated service in process, without sockets. Preserve SDK serialization,
authorization, space selection, all discovery reads and the final portable read. Use
temporary stores, random temporary grants and the existing [team fixture][fixture].
A test transport stands in for HTTP transmission. Keep logging, models, audit writes
and external services out of the experiment. No text, grant or origin identifier belongs
in a receipt.

Generate two independent spaces and four source graphs of each size per space (1, 5,
17 and 32 records). Use captures, one-level summaries, and a 32-record graph with two
intermediate summaries and 29 captures. Use one root-only selection per graph, plus one
explicit non-root selection per non-singleton graph, for 56 cases. Seed 4783 determines
the development bodies (128 to 512 ASCII characters) and request order. Reserve seed
13729 for new deployments with multilingual bodies (256 to 1,024 characters). Leave
that confirmation set unopened if the development screen fails.

Time the full public call in two modes. In instrumented mode wrap the second verifier
to measure its elapsed nanoseconds while always calling the original. Also count the
export check. Compare to an uninstrumented pass. Four warmups per size, then eight
paired blocks per CPU, alternating instrumented and ordinary first. Shuffle all cases
identically within a pair with seed plus pair number starting at zero. Include every
successful call. A missing check, unexpected error, changed observation content or
selection, changed request count or altered ledger invalidates the measurement.
Use an untimed exact response replay to separate local processing from service work.

## Stop rule

Reviewers should compute the second check's fraction of elapsed time from sums within
each instrumented block, then the median over eight blocks. This gives an optimistic
ceiling for removing that call. Require at least 25% independently on CPUs 4 and 9.
The 95% interval from 10,000 whole-block resamples (seed 301, sorted medians at ranks
250 and 9,750) must start above 20%. Require the median ratio of instrumented to ordinary
block totals within 0.90 to 1.10. Report overall and per-size results, p50, p95 and p99.
A client-only result cannot override a failure on full previews.

Even a positive result needs a separate implementation and integrity protocol. It would
have to retain independent verification on public projection and achieve at least 20%
paired savings on full previews in both splits. This margin leaves five percentage points
for unavoidable projection and measurement overhead. No cached authorization, relaxed
verification or new trusted caller input is under consideration.

Run one measurement at a time under Linux with Python 3.12.3 and SQLite 3.45.1.
Limit each run to 600 seconds, 512 MiB RAM and 100 MiB scratch. Use only synthetic
fixtures. Network time, real deployments and recipient disclosure remain unmeasured.

[fixture]: ../../../tests/benchmarks/team_evidence.py
