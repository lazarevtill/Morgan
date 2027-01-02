# What differed in the local import checks?

Reviewers of [the import result](README.md) can separate failures in the broader
WSL test selection from reproducible changes in replay behavior. The Ubuntu
[full suite][ci] on the proposed revision passed. The broader WSL selection
did not finish cleanly. Keep both results in view.

## Test selection

Maintainers can reproduce the local selection in an isolated Linux checkout
with development dependencies, a private home and a temporary data directory.
Use the same Python for pytest and its subprocesses. Run from the project root.

```bash
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -P -m pytest -q --tb=short -p no:cacheprovider \
  -o tmp_path_retention_policy=none tests/unit/memory tests/integration \
  -k 'memory or chatgpt or resum or import or erasure or atomic or turn or generation or revision or fact or index or forget'
```

- On [the timed revision][timed], CPython 3.12.3 had 858 passes, 738 deselections,
  two failures and one setup error. A guided renewal test could not parse JSON.
  A colleague handoff test did not find the expected result. The pinned runtime
  test required a stable pip from 26.3 to below 27, absent from this environment.
- On [the proposed revision][final], CPython 3.12.16 with pip 26.3.1 passed those
  three tests. There were 861 passes, 738 deselections and one other failure.
  The English owner-input renewal scenario reported a future-dated selection.

## Observations during repeats

Engineers investigating time-sensitive tests can use [the observer](steps.py.txt).
It reads wall time at roughly two-millisecond intervals, logging a backward step
against the active test. It cannot observe every clock change or establish a
cause. Run `python -B -P /path/to/steps.py.txt NEW_FILE.json` once per fresh
process. Alternate the order of [main][main] and the proposed revision in pairs.

The [two original failures](steps.json) passed in all 16 processes, eight per
revision, on 3.12.3. No backward steps were detected. A session interruption
left only five readable process receipts. The remaining slots were run again.
The archive contains all 32 available outcomes. Results that were lost in the
interruption are unknown.

For the [owner repeat](owner.json), set `TESTS` in a separate copy of the observer
to the single node ID in that file. Use 3.12.16 and four pairs. Main passed four
times and the proposed revision passed three. The failing process saw the
previous due date after STOP. The observer measured a 2,469,572,847 ns backward
step during that test alone. This assertion differs from the earlier failure.
Neither the machine clock nor the product was changed for this check.

## Fixed-cutoff control

Planner maintainers can run `python -B -P /path/to/cutoff.py.txt` on both
revisions. The [control](cutoff.py.txt) uses a synthetic source and renewal
four seconds apart. It passes explicit cutoffs to the planner after both writes.
The values below matched on both revisions and both Python versions. None of
the five reads changed the database's total change count.

| Offset from source, µs | Outcome |
| ---: | --- |
| −1 | Refuse future source |
| 0 | Original |
| 4,000,000 | Renewal |
| 1,530,427 | Original |
| 4,000,001 | Renewal |

A cutoff earlier than the renewal can show the preceding revision on either
build. This provides a possible explanation for the STOP observation. It does
not establish why either broader run failed. The read path uses the requested
time. No task, clock, scheduling or retry behavior changed in the import PR.

[main]: https://github.com/lazarevtill/Morgan/tree/d046439ec52519357627ae08ec51989b933b0056
[timed]: https://github.com/lazarevtill/Morgan/tree/7797aefda194597c3ef98eed2254b09bf5c622c8
[final]: https://github.com/lazarevtill/Morgan/tree/3a0f4ef324036df982932e6f09dcfd7628476e02
[ci]: https://github.com/lazarevtill/Morgan/actions/runs/53189461488/job/164711215175
