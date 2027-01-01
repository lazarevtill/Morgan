# Can an early history drop alter a strict turn?

Maintainers should reject a faster packer if any caller sees a different request,
decision or stored turn. These deterministic controls compare the complete strict path
with a synthetic backend. They make no timing, provider or real token claims.

## Frozen checks

Reviewers can inspect [the driver](controls.py.txt) for the exact 28 turns. Every turn uses a
fresh SQLite file, a fixed UTC clock, a fake embedder and the repository's strict test backend.
Reopen after setup and after the turn. Use the same project and a legacy session key collision
for a different owner, another project and a separate session. Append ten unrelated rows per
scope after the target history to test filtering before the ten-message limit.

For short, escaped, multibyte, ten-message and single long histories, set the limit to the
complete serialized request size minus one, exactly that size and plus one. At equality
require the full history, including the original roles inside the untrusted JSON. One byte
below requires dropping all history before counting. Also test empty history, the raw UTF-8
content sum plus or minus one and at equality, exact evidence fit, evidence and base byte
refusals, token exhaustion, recount limits, an inexact counter and a foreign citation.
The driver sizes reference frames before asking. The fake token unit is the test template's
character count plus its fixed overhead.

Require identical serialized request hashes, ordered counter and generation traces, budget
and citation outcomes. Check stored session rows and event scope, source, author, origin,
client and session after reopening. Verify the local working directory for new events and
omit it and generated event IDs from comparison. No rejected turn may add either row type.
Recheck the three seed evidence IDs through the gate.

Two additional in-memory checks isolate the packer. Halving four overlapping groups leaves
the same two records before reaching a smaller request. Expect four counts including the
base on main, or three when both builds include [PR 192][reuse]. A trailing unpaired
surrogate after already oversized history must still raise before another count. SQLite
never receives that malformed string.

## Replay

Operators should use trusted clean product checkouts, starting at
`d046439ec52519357627ae08ec51989b933b0056`, with the same Python 3.12 environment including
test dependencies. Set `DRIVER` to the absolute driver path and `PY` to the interpreter.
Run this in Bash once per arm with distinct absolute output paths outside Git. Add
`--reuse` to both invocations only for a separate comparison atop PR 192.

```bash
set -eu
umask 077
scratch=$(mktemp -d)
env -i HOME="$scratch" TMPDIR="$scratch" PYTHONPATH="$PWD" PYTHONHASHSEED=0 \
  PATH=/usr/bin:/bin OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  taskset -c 12 "$PY" -B "$DRIVER" > "$OUT"
rmdir "$scratch"
sha256sum "$OUT"
```

Require successful exits and byte equality with `cmp "$A" "$B"` inside each comparison.
A changed dependency, schema, fixture or checkout invalidates a matched run.

[reuse]: https://github.com/lazarevtill/Morgan/pull/192
