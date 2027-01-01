# Do rowid changes alter embedding requests?

Storage reviewers can use these five [supplemental controls](sequence.py.txt) to
detect a reordered request even if a later rebuild repairs the final index. Compare
each candidate to [the previous repair][base]. These checks use no providers or
private records. They do not measure speed.

## Required sequences

Reproducers should check each batch's ordered IDs and progress against `layout`
in the driver. F means the five fingerprint strings. Numbers count documents.
A verified snapshot precedes each rebuild, backfill and forget. A second SQLite
connection changes the live records through the gate during a model callback.

| Case | Requests | Progress | Final indexed rows |
| --- | --- | --- | ---: |
| Reset | F 16 16 1 F 16 1 F | 16 32 33 16 17 | 17 |
| Sparse | F 16 16 12 F 16 16 8 F | 16 32 44 16 32 40 | 51 |
| Append | F 16 1 F 1 F | 16 17 1 | 18 |
| Error | F 16 16 | 16 | 0 |
| Cancel | F 16 16 1 F 16 | 16 32 33 | 0 |

Reset erases all 16 originals during the first batch and inserts 17 new keyword-only
records at rowids 1 through 17. The next batch must start with b00 and end with b15.
The error case requires that exact range in the diagnostic. Cancellation occurs in
the first batch of the repeated pass. Both interruptions leave 17 live records pending.

Sparse starts with a00 through a66 and vectors at multiples of five. During the first
batch, forget removes indices congruent to three modulo four. Check for gaps after
vacuum and keep eleven surviving vectors. Append adds one record during the first batch
and another during the first closing fingerprint.

Reject a changed trace, open transaction during embedding, blocked checkpoint,
wrong generation, wrong packed vector or metadata, or any change on reopening.
Require identical receipts across revisions. The state digest covers source records,
vector rows, active space and generation. Passing these schedules gives no guarantee
under continuous writes.

## Replay

Independent engineers can run the same command in each clean checkout. Set `DRIVER`
to the absolute path of this study's Python file. Use Ubuntu WSL2, Python 3.12.3,
SQLite 3.45.1, sqlite-vec 0.1.9 and the development environment on one available CPU.
Keep the receipt outside the checkout. Assertions must be enabled.

```bash
set -euo pipefail
umask 077
work=$(mktemp -d)
env -i PATH="$PATH" PYTHONPATH="$PWD" HOME="$work" TMPDIR="$work" \
  MORGAN_DATA_DIR="$work/data" XDG_CONFIG_HOME="$work/config" \
  PYTHONNOUSERSITE=1 PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  MKL_NUM_THREADS=1 timeout 120 taskset -c "${CPU:-12}" python -B -P "$DRIVER" \
  > "$work/sequence.json"
sha256sum "$work/sequence.json"
```

[base]: https://github.com/lazarevtill/Morgan/tree/83579f02bea8a92e231df99f4bde61dfb7363764
