# Why the second cursor experiment stopped

Storage maintainers should **defer** the [proposed follow-up](readiness.md).
The baseline failed an integrity assertion after a second connection appended notes.
Two runs on [main][main] and two on [the re-embedding revision][base] gave the
[same diagnostic](late-diagnostic.json). A smaller example without Morgan reproduced
the pattern on three SQLite versions. Keep the error visible. Neither a successful
later read nor a comparison against another revision clears a failed integrity check.

## What ran

Engineers interpreting the [first rejection][first] can separate timing from correctness.
The original cursor exceeded the no-work threshold on CPU 9. The follow-up would have
paid for a cursor only on a busy pass. It passed the first prerequisite only.

1. The same [unmodified baseline][base] ran twice per pair, 24 pairs per CPU. The nominal
   second arm's median paired wall savings were 1.56% and 0.11%. CPU time savings were
   1.83% and −0.39%. All four paired 95% intervals included zero. The screen passed on
   [CPU 4](repeat-4.json) and [CPU 9](repeat-9.json). Recompute each receipt with
   `python -I -B readiness.py.txt 4 repeat-4.jsonl`, substituting 9 for both 4s.
2. The [late writer schedule](late.md) reached the third-batch append on the baseline.
   The no-work and two reset cases had passed. The staging connection then reported
   `malformed inverted index for FTS5 table main.fts_memories`. Subsequent schedules
   in this run were never reached.
3. The [conditional timing driver](study.py.txt) stayed unused. No second cursor was
   implemented. No development or confirmation sample for that cursor was scored.

## What the readers observed

Reviewers can use [the diagnostic replay](late.md#baseline-integrity-stop) to compare
both product revisions. In clean Linux checkouts with the same environment, run
[the diagnostic driver][diagnostic] with `--diagnose` twice per revision. Require
exit status 1 and compare stdout byte for byte with `late-diagnostic.json`.
This is a deliberate failure record. Exit status alone does not identify its cause.

A separate operator on CPU 8 reproduced the exact diagnostic and the Linux standalone
receipt. That operator also ran the complete unmodified schedule on both revisions.
The re-embedding revision stopped at the append. Main stopped earlier at second-batch
reset because it lacks the expected second pass over the replacements. Only the
isolated append comparison was identical.

The staging connection had already verified the initial index. It repeated the error
before and after reading exact evidence and opening the gate. The other writer, a new
reader and a reader reopened after closing all three connections reported `ok`.
The staging connection's check reported `ok` after a keyword read, too. Performing the
initial verification on its own connection instead yielded no errors in this schedule.

On all four readers the expected 65 original IDs and 17 additions were searchable
in their own projects. The unrelated owner received none. The last addition appeared
only in its project. State digests agreed, including the 82 vectors. No persistent
loss was observed for these IDs. These reads do not establish that the database is
intact for other data, or explain the first error.

## A control with SQLite alone

Database maintainers can exclude a dependency on Morgan's storage or vector code with
[Python](standalone.py.txt) or [Node](standalone.cjs.txt). Both scripts create and
discard temporary FTS5 databases using built-in libraries. Neither loads an extension.
Run from this directory with assertions enabled and a private temporary directory.

```sh
python -I -B standalone.py.txt
node - < standalone.cjs.txt
```

In PowerShell use `Get-Content -Raw standalone.cjs.txt | node -` for Node.
Each receipt is an array with runtime version, SQLite version and 24 rows.
Each row contains the final writer relative to A, the initial operation on A, journal
mode, check name, three results before the keyword read and three after it.
Connection order is A, B and a fresh reader.

| Runtime | SQLite | Initial errors on A | Errors on B or fresh reader | Errors after read |
| --- | --- | ---: | ---: | ---: |
| [Python 3.12.3, Linux](standalone-linux.json) | 3.45.1 | 8/24 | 0/48 | 0/72 |
| [Python 3.12.10, Windows](standalone-win.json) | 3.49.1 | 8/24 | 0/48 | 0/72 |
| [Node 26.12.1, Windows](standalone-node.json) | 3.54.0 | 8/24 | 0/48 | 0/72 |

B commits 65 rows. A runs no query, a check, or a keyword read. B or A then commits 17
more rows. Only A after a prior check or read and a write by B reported an error.
Both DELETE and WAL journaling and both [SQLite checks][pragmas] showed the pattern.
Python reported a malformed inverted index. Node reported an FTS5 error reading a blob.
Every read of the final keyword returned exactly IDs 1 through 82 in order.

These cases enumerate a fixed matrix on one host. They give no failure-rate estimate.
They do show that Morgan's change is unnecessary to reproduce the warning. They do
not identify an SQLite defect or establish that two diagnostics have the same cause.
Morgan's [snapshot verification][snapshot] opens a separate connection on the copy.
The control does not show that a snapshot or restore failed. No check was removed,
weakened or replaced by a second attempt.

[main]: https://github.com/lazarevtill/Morgan/tree/d046439ec52519357627ae08ec51989b933b0056
[base]: https://github.com/lazarevtill/Morgan/tree/83579f02bea8a92e231df99f4bde61dfb7363764
[first]: ../2027-01-01-stage-cost/README.md
[diagnostic]: https://github.com/lazarevtill/Morgan/blob/0dcba8f5d93afbf87c93b5bb08bca00b6ce63b1d/docs/measurements/2027-01-01-stage-restart/late.py.txt
[pragmas]: https://www.sqlite.org/pragma.html#pragma_integrity_check
[snapshot]: https://github.com/lazarevtill/Morgan/blob/d046439ec52519357627ae08ec51989b933b0056/morgan_brain/memory/snapshot.py#L142-L148
