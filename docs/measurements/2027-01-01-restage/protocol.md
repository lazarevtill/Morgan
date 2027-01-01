# Does every live event have its own vector after re-embedding?

Storage reviewers can use this frozen experiment to check whether a committed
[re-embedding run][reembed] is equivalent to indexing the current source records
from scratch. A project owner may forget an import and capture it again with a
stable ID while maintenance is waiting for vectors. The new text and its vector
must agree. This test concerns data integrity, with no ranking quality claim.

## Workload

Reproducers can recreate both panels from the [driver](stage.py.txt). It uses no
randomness, network, credentials, user files or model downloads. [Main][base] is
arm A. Freeze this design and measure A before implementing B. Reserve confirmation
until both operators pass development on B.

| Panel | Starting records | Target index, zero-based | Text prefix |
| --- | ---: | ---: | --- |
| Development | 17 | 2 | depot |
| Confirmation | 33 | 11 | библиотека |

Each panel has disjoint IDs and text. Both use one synthetic owner, one record in
the source project and the rest in the archive. The logical input order places
the target in the first embedding batch unless its vector already exists.
An injected 16-dimensional hash embedder gives deterministic float32 vectors.
The seed and read controls use the same algorithm. Provenance marks every record
as an import. The test uses gate writes directly and skips export parsing.

Each panel exercises 52 schedules. Cross four initial states with one uninterrupted
run and six actions at two boundaries. Start a new database for each schedule.

| State | Initial vectors | Maintenance |
| --- | --- | --- |
| all | Every record | Force a full rebuild with the same model |
| backfill | None | First embedding space |
| keep-target | Source only | Fill missing archive vectors |
| keep-other | First archive record only | Fill missing vectors including the source |

In each interrupted run a second SQLite connection acts once. Run the action
after computing the first batch or the first closing fingerprint, before returning
the answer to Morgan. No store lock or transaction may span that operation.

- Delete the source project alone, or append a new record without erasure.
- Alternatively, forget the source project and reimport one record. Cross same
  or new ID with unchanged or changed content. Each reimport has a new session.

Every intervening write uses the keyword-only gate. Every re-embedding run,
including setup, and every erasure takes a verified [snapshot][snapshot] first.
Forget also uses the writer's pre-snapshot data version. These single-interruption
schedules do not estimate interruption rates or bound continuous writer churn.

## Acceptance

Reviewers should examine all mismatch categories. A candidate must finish every
schedule correctly in both panels. Each operator runs three fresh processes per arm
and panel. Require identical receipts within each arm, including across operators.
Do not treat process repeats as additional schedules.

1. Build a separate in-memory reference with fresh gate writes from only the
   expected surviving events. Check every reference vector against direct packing.
   Compare all event fields, owner and project identity, decoded metadata, vector
   metadata and packed bytes after the tested swap and again after reopening.
   Missing, extra or wrong vectors, stale text or failed integrity checks veto B.
2. Query with the current replacement or append, the last survivor after deletion
   or the unmodified target in stable runs. Compare all vector IDs and scores and
   the gate's ordered top eight, including attribution and reason. Use the
   explicit all-projects scope for this one owner. Require the expected active
   space and fingerprint. A single changed answer or score vetoes B.
3. Count installed vectors and retained vectors against the final records.
   A retained vector must belong to a surviving pre-existing row. Generation must
   advance once for the swap and once per erasure. Keep the checks for late adds
   and deletions in the [integration suite][tests].
4. Stable runs must use exactly one opening and one closing fingerprint with
   batches of 16 missing texts and one partial batch when needed. Interrupted runs
   allow at most two full passes plus an append, or `2n + 1` texts and
   `2 ceil(n / 16) + 1` batches for starting size `n`. Allow two to four
   fingerprint calls. This permits one complete retry for one interruption.
   Submitting already erased text absent from current records fails the run.
   An in-flight request sent before erasure cannot be recalled.

The receipt stores `F` for each five-string fingerprint and batch sizes for the
other maintenance requests. The request digest includes their ordered inputs.
Counts are embedded then kept. State digests include the ordered scores and full
records. `old` identifies edited replacements still carrying the previous vector.
The driver records known differences in `issues` and continues through the panel.
An unexpected error aborts the run. Exit zero alone does not pass the experiment.
Failure on any lifecycle or isolation control outside this driver also vetoes B.

## Reproduce

Independent operators can compare complete JSON bytes on Ubuntu WSL2 x86-64.
Use Python 3.12.3, SQLite 3.45.1, sqlite-vec 0.1.9, Pydantic 2.14.4 and the
[development dependencies][deps]. Use LF checkouts with assertions enabled, one
CPU per operator, 512 MiB RAM and 60 MiB temporary space. Allow two minutes per
process on the measured AMD Ryzen AI Max+ 395. Set `A` to a clean checkout of
`d046439ec52519357627ae08ec51989b933b0056`. Start Bash at the report root.

```bash
set -euo pipefail
umask 077
d=$PWD/docs/measurements/2027-01-01-restage
out=$(mktemp -d)
export HOME=$out TMPDIR=$out MORGAN_DATA_DIR=$out/data XDG_CONFIG_HOME=$out/config
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
cd "$A"
export PYTHONPATH=$PWD
study() {
  timeout 120 taskset -c "${CPU:-4}" python -B -P "$d/stage.py.txt" "$1"
}
study --manifest > "$out/inputs.json"
sha256sum "$out/inputs.json"
for n in 1 2 3; do study dev > "$out/dev-$n.json"; done
cmp "$out/dev-1.json" "$out/dev-2.json"
cmp "$out/dev-1.json" "$out/dev-3.json"
```

The manifest includes both panels without running either. Its SHA-256 must be
`d5590f00e9b49bc494861a36a3f9d39586c0d018b7901b98425454ca035e7a44`.
Use CPU 9 for the second operator. For B repeat with its pinned checkout and a
fresh output directory. Change `dev` to `confirmation` only after development
passes. Keep all receipts in the comparison, including unfavorable outcomes.

[base]: https://github.com/lazarevtill/Morgan/tree/d046439ec52519357627ae08ec51989b933b0056
[reembed]: ../../../morgan_brain/memory/reembed.py
[snapshot]: ../../../morgan_brain/memory/snapshot.py
[tests]: ../../../tests/integration/test_reembed.py
[deps]: ../../../CONTRIBUTING.md
