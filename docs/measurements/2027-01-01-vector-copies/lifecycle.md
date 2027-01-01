# Vector metadata compatibility checks

Reviewers can use this [fixture](lifecycle.py.txt) to reject storage savings that change
the evidence a caller receives. Compare A (main), B (empty metadata on new gate writes
and first backfill) and C (compact UTF-8). **Reject any changed assertion or receipt**.
B also loses fields for direct index readers of new gate rows. Treat B as a storage
bound wherever those fields must survive. C must preserve the decoded payload.

## Acceptance matrix

Maintainers can check each invariant before considering speed or bytes. Each arm creates
a fresh database and another whose first two records were written by a separate process
on main. Every database is temporary. A fixed UTC clock and deterministic eight-dimensional
fake embeddings keep observations repeatable.

| Boundary | Required observation |
| --- | --- |
| Scope | Two owners share project p. One also owns q. All five IDs are requested in each scope. Other IDs remain unavailable. Keyword, fused and raw vector reads stay in scope. |
| Provenance | Exact content, author, client, session, scope, origin, source and both timestamps survive. The predecessor remains inspectable and only its correction is current. |
| Replay | Exact retry and refused conflicting retry leave serialized bytes unchanged. |
| Backfill | First registration embeds four records. A fifth keyword-only write has no vector. A failed embedding preserves the database. A successful retry embeds one and keeps four. |
| Replacement | Full re-embedding replaces all five vectors. Their bytes match their own sources. Existing metadata remains byte-identical. |
| Direct callers | Explicit nested payloads round-trip after insert and update across reopen, including emoji, quotes, backslashes, control characters and lone surrogates. Gate-created hits match stored JSON. |
| Recovery | Reopen preserves all observations. Forget removes three rows for u in p. Two survive another reopen. Explicit snapshot restore returns all five. Main reads the restored data in a separate process. |

The receipt hashes ordered records, recall outcomes and vector hit IDs and scores.
Assertions separately check payloads, vector bytes, counts and lineage. This measures
one database and caller-supplied scopes. It cannot establish identity, team grants,
package revocation or deletion of previously delivered copies. Snapshots retain records.

## Reproduce

Engineers can run each arm from its own clean LF checkout on Ubuntu with Python 3.12
and the [test dependencies](../../../CONTRIBUTING.md). Set `A` to the absolute path
of main, `SCRIPT` to the absolute path of this report's `lifecycle.py.txt` and `ARM`
to the current letter. Use one available CPU (9 here) and compare stdout exactly.

```bash
set -euo pipefail
test "$(git -C "$A" rev-parse HEAD)" = d046439ec52519357627ae08ec51989b933b0056
work=$(mktemp -d)
env -i PATH="$PATH" PYTHONPATH="$PWD" HOME="$work" TMPDIR="$work" \
  XDG_CONFIG_HOME="$work/config" MORGAN_DATA_DIR="$work/data" PYTHONHASHSEED=0 \
  PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 9 python -B -P "$SCRIPT" "$ARM" "$A"
```

On main both stores returned the same two SHA-256 values.

| State | Digest |
| --- | --- |
| Full | `5dcc6b1a44975d02ff511e196c7ed0dc97a8cbdddb87c2e70b5db5ecc09e37c7` |
| Erased | `fe06f5d4a663d34e68086539594adad318ed3761d93d35dc5c90bce5b5b85cc5` |

Keep the [concurrent upsert](../../../tests/integration/test_vector_upsert_concurrency.py),
[replacement](../../../tests/integration/test_reembed.py) and
[scope](../../../tests/integration/test_vector_access_boundaries.py) tests as separate
gates. The fixture does not schedule concurrent writers or switch model widths.
