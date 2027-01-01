# Can a later writer change re-embedding order?

Storage reviewers should use these [supplementary controls](late.py.txt) before comparing
the [delayed cursor](readiness.md) with [A][base]. A change after batch one might precede
any cached position. These schedules interrupt the second or third batch so that a stale
position could skip lower rowids even if a final full scan repairs the index.

## Frozen schedules

Maintainers can check the expected call lists and progress in `expected`. Begin each
schedule with 65 gate writes a00 through a64 and a forced rebuild with fixed hash vectors.
Use a fresh database, two SQLite connections and a verified snapshot before every rebuild,
backfill and erasure. Run each writer schedule twice, once with the staging connection as
writer and once with the other connection. Require identical results between writers.

| Schedule | Batch in flight | Expected result |
| --- | ---: | --- |
| Reset | 2 or 3 | All 49 replacement vectors after one restart |
| Append | 3 | All 82 vectors including the final addition |
| Error | 2 | Diagnostic naming b00 through b15, 49 records pending |
| Cancel | 3 | Cancellation propagates, 49 records pending |

Reset erases the original project through the gate during a forced rebuild and adds b00
through b48 to a second project without vectors. Require exact reuse of rowids 1 through 49.
Seeking past 32 or 48 would still return a row. The very next batch must start at b00.
Require batch sizes 16, 16, 16 and 1 before the end fingerprint and again on restart.
Error and cancel interrupt the first replacement batch. Append keeps all originals, adds
16 records during the third batch and one during the closing fingerprint. The locked
check must catch that last record.

Reject a transaction during an embedding call, blocked checkpoint, unexpected progress,
wrong error range or changed state on reopening. The pinned [prior helper][helper]
checks generation, active space, scoped source records, metadata, packed vectors and
integrity. These are controlled interleavings with no continuous background writer.

## Complete-index control

Engineers can detect extra SQLite work even when no documents are sent. Run one further
backfill with the complete index and no writer. Require only the two fingerprint calls,
zero documents embedded and 65 kept. On the staging connection, capture every SQL trace
callback during this backfill and count progress callbacks at interval one. Require the
original two selection statements, one before the write transaction and one under it.
Compare the statement count, SHA-256 of the ordered compact JSON array of verbatim
trace strings and total callback count. This diagnostic excludes snapshot setup and
does not measure elapsed time or work inside native extensions.

## Replay

Independent validators should run the same [environment][protocol] in clean detached
product checkouts with assertions enabled. Point `DRIVER` to this study's absolute
`late.py.txt` path and `PY` to the virtual environment's Python. Keep the LF checkout
of the helper in its original relative location. Use distinct output paths outside Git.

```bash
set -euo pipefail
umask 077
scratch=$(mktemp -d)
env -i PATH=/usr/bin:/bin HOME="$scratch" TMPDIR="$scratch" PYTHONPATH="$PWD" \
  MORGAN_DATA_DIR="$scratch/data" XDG_CONFIG_HOME="$scratch/config" \
  PYTHONNOUSERSITE=1 PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  MKL_NUM_THREADS=1 timeout 120 taskset -c "${CPU:-12}" "$PY" -B -P "$DRIVER" > "$OUT"
sha256sum "$OUT"
```

Require successful exits and byte-identical receipts with `cmp "$A_OUT" "$C_OUT"`.
Keep the original lifecycle controls as separate gates.

## Baseline integrity stop

Storage reviewers should retain the initial rejection on A. The original driver
`ea0feaa9` stopped at the post-run integrity assertion. Diagnostic revision `eed9f009`
repeated the failure twice on third-batch append from a second connection. The staging
connection reported `malformed inverted index for FTS5 table main.fts_memories`. The
writer and a fresh reader returned `ok`. These observations do not identify a cause.

To isolate this failure on A only, append `--diagnose` to the Python command. This
separate diagnostic always exits unsuccessfully. It uses the same third-batch append
schedule, collects the first integrity result, repeats it, then checks scoped source
evidence, gate initialization and keyword-only recall. Inspect the staging connection,
writer, fresh reader and a connection reopened after all three close. Compare a second
setup where only the initial source and index verification moves to its own reader.
No later result or different connection can replace the original integrity gate.

With diagnostic `0dcba8f5`, A's staging connection reported the same FTS5 error
twice before reads, after scoped evidence reads and after opening the gate. The first
keyword-only recall returned all 65 original IDs. The integrity check then reported
`ok`, as did every check on the other connections and in the separate setup. On each
reader, the connection's total change count was unchanged during observation.

Both setups yielded 82 vectors, 65 old and 17 new source records, and identical final
state digests on all four readers. Evidence and the keyword `rain` returned the expected
65 and 17 IDs in their respective projects and none for the unrelated owner. Only the
new project returned `b16`. Agreement after a read does not explain the earlier error.
The compact diagnostic JSON, including its final newline, has SHA-256
`ae16af1ded36a1d3887a173d0996005752a3892fc99eebf672e01861085a4fa6`.

[base]: https://github.com/lazarevtill/Morgan/tree/83579f02bea8a92e231df99f4bde61dfb7363764
[helper]: ../2027-01-01-stage-cost/sequence.py.txt
[protocol]: ../2027-01-01-stage-cost/protocol.md
