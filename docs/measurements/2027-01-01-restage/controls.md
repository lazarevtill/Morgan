# Two model requests on one database

Maintenance reviewers should run the [frozen controls](controls.py.txt) before accepting
a change to re-embedding. An operation can preserve all durable data and still report
the wrong model. Check both the active index and the return values used by the
[CLI](../../../morgan_brain/surfaces/cli/maintenance.py).

## Twelve schedules

Reproducers can follow these orders to identify whose transaction should survive.
Each case starts in a fresh temporary database at a fixed time. Alpha embeds four
records, including a correction and its predecessor. One additional keyword-only
record awaits backfill. Bravo negates Alpha's eight-dimensional vectors, including all
five fingerprint strings. Both use the same width. There is no model server.

The first operation pauses at its first document request, outside a transaction.
Another SQLite connection takes a verified snapshot, finishes its own operation and
checks its results. The first operation then continues. Bravo takes each of four
paths per order. It either completes, raises an embedding error, reverses its final
fingerprint, or raises `CancelledError` during embedding.

| Order | First connection | Second connection | After Bravo succeeds | If Bravo stops |
| --- | --- | --- | --- | --- |
| Partial | Alpha backfill | Bravo replacement | All Alpha after a complete rebuild, or an explicit refusal preserving Bravo | Alpha completes |
| Replacement | Bravo replacement | Alpha backfill | All Bravo | Completed Alpha backfill survives |
| Erase | Bravo replacement | Forget u in p | Two Bravo survivors | Two Alpha survivors |

Only the first row with successful Bravo permits an explicit refusal. Inspect any
recorded exception to verify that it explains the interruption. A generic failure
cannot qualify. A fresh retry must work. Other cases require ordinary success or
the injected exception. No clock changes, sleeps or implementation hooks are used.

## Hard gates

Reviewers should reject any inconsistent receipt, changed surviving evidence or
unexplained exception. Same-model backfill may keep four and embed one. A rebuild
must embed every surviving record. Successful model and width must match the
request and durable state. Each surviving vector must equal the expected bytes for
its own content and the active model. A failed operation must preserve the state
committed before it stopped. Only the original pending record may lack a vector
before a successful operation.

The fixture requests all IDs as u in p, v in p and u in q. It checks missing IDs,
provenance, revision state, scope columns, row counts, fingerprint and SQLite
integrity. It hashes ordered evidence, IDs, vectors, model, fingerprint and erasure
generation. Reopening must reproduce the final digest. Explicitly restoring the
original snapshot intentionally returns its five rows, including previously erased
ones. Restoring the safety copy must reproduce the final digest again.

These checks cover selected interleavings of two real connections. Keep the separate
[re-embedding tests](../../../tests/integration/test_reembed.py) for width, writers
and in-flight searches and [snapshot tests](../../../tests/unit/memory/test_snapshot.py)
for interrupted recovery. These controls do not measure timing or team grants.

## Replay

Engineers can compare the complete JSON on main
`d046439ec52519357627ae08ec51989b933b0056` and the exact candidate checkouts.
Use Ubuntu, Python 3.12 and the [test dependencies](../../../CONTRIBUTING.md).
Set `SCRIPT` to the absolute path of `controls.py.txt` and run from each clean
checkout on one available CPU. The reference run uses CPU 9.

```bash
work=$(mktemp -d)
env -i PATH="$PATH" PYTHONPATH="$PWD" HOME="$work" TMPDIR="$work" \
  XDG_CONFIG_HOME="$work/config" MORGAN_DATA_DIR="$work/data" PYTHONHASHSEED=0 \
  PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 9 python -B -P "$SCRIPT"
```

A complete JSON report with nonzero exit records failed return-value checks.
An unexpected exception or failed assertion stops the run. Neither result passes.
