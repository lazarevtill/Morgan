# Supplemental checks for a repeated pass

Storage reviewers should use these six [controls](repeat.py.txt) to challenge the proposed
one-retry rule. They were designed after the initial [study](protocol.md). They add no
observations to either panel. They reuse [its fixtures](stage.py.txt) on three fresh
synthetic records in separate projects, all indexed by the same fake model.

## Acceptance

Reviewers can compare exact document batches below. Each case requests a full rebuild.
A second connection intervenes after the listed request receives its input. A verified
snapshot precedes each destructive operation. All later submissions must match the live
records exactly, with no repeated work for an ordinary append. An already submitted
batch can still contain the record being erased.

| Case | Intervention | Document counts | Required outcome | Generation increase |
| --- | --- | --- | --- | ---: |
| Empty | Erase a nonexistent project during batch one | 3, 3 | Complete | 2 |
| Twice | Erase p0 during batch one and p1 during batch two | 3, 2 | Refuse | 2 |
| Cancel | Erase p0, then cancel the second batch | 3, 2 | Propagate cancellation | 1 |
| Drift | Erase p0, then reverse the fingerprint after batch two | 3, 2 | Report model drift | 1 |
| Switch | Replace all vectors while retaining the space ID, model name and width | 3 | Refuse | 1 |
| Append | Add a new record during each of the first two batches | 3, 1, 1 | Complete | 1 |

A refusal requires a nonempty diagnostic. Inspect it to verify an explicit interruption.
The switch negates every vector including the fingerprint. That space must survive the
refusal. Each committed erasure or rebuild advances the generation once. A failed
operation contributes zero. Reopen and compare content, projects, IDs, packed vectors,
active fingerprint and generation. After a planned interruption, an explicit fresh
rebuild must also work and survive reopening. Its work is outside the table.

Count one to four fingerprint requests including the opening call. Append requires
exactly two, opening and closing. The receipt records each as `F` and hashes ordered
document batches. Any issue, assertion or unexpected exception fails the control.
These are deterministic callbacks on SQLite connections, with no wall-clock guarantees.

## Replay

Reproducers can follow the [original environment](protocol.md#reproduce) using
the report path `d` and a clean checkout on `PYTHONPATH`. Use CPU 12 or another
available CPU. Preserve stdout even on a nonzero exit to inspect every recorded issue.

```bash
taskset -c 12 python -B -P "$d/repeat.py.txt"
```
