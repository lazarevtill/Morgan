# Combining both fact changes

Integrators can check [the spelling change][b] together with [#204][pr].
Both patches add an import after `import re`. Git reports a conflict there.
The [combined check][combined] retains `import unicodedata` followed by
`from collections.abc import Callable`. It keeps the normalizer and grouped scorer.
The two PRs remain separate.

## Checking rankings

Reviewers can compare the scorers on the [label panels](protocol.md).
The combined checkout uses [main][a] plus [the grouping patch][group] and [B][b].
Development and confirmation matched B after excluding only the revision and the
digest of the changed source file. These are SHA-256 hashes of the LF outputs.

| Panel | Receipt SHA-256 |
| --- | --- |
| Development | `af9cb2fd48b92f6c109a23ae25b3ad4883e235e771e8069e792d7c1020dbc28a` |
| Confirmation | `31c44a4fef6b0f7676bffe6773c6e339b5983839c2d4dabf12c255c9e55572e7` |

Use the [same environment](README.md#replay) in a clean combined checkout. Set
`src` to the absolute directory of this report and use private scratch paths.

```bash
set -eu
export PYTHONPATH="$PWD"
rev=$(git rev-parse HEAD)
test "$rev" = 32256d49f6b963855ec4e85cecaa5253f41b94df
for panel in dev confirm; do
    out=$(mktemp)
    taskset -c 4 python -B -P "$src/bench.py.txt" "$panel" "$CLDR" "$rev" > "$out"
    sha256sum "$out"
    python -I -B - "$src/$panel-b.json" "$out" <<'PY'
import json, pathlib, sys
a, b = [json.loads(pathlib.Path(p).read_bytes()) for p in sys.argv[1:]]
assert a.pop("revision") != b.pop("revision")
assert a.pop("extract") != b.pop("extract")
assert a == b
PY
done
```

## Two intermittent assertions

Test maintainers should retain the first failures. In the combined checkout a fact
budget test expected a semantic harbor record and got none. In twelve separate
reruns that case passed every time, but on one run a different case did not receive
its expected episodic match. A further combined run passed all eleven tests.
The cause remains unresolved. Run the original selection with the repository's
development dependencies.

```bash
PYTHONPATH="$PWD" python -B -P -m pytest -q -p no:cacheprovider \
    -o tmp_path_retention_policy=none tests/unit/memory/knowledge/test_shared_words.py \
    tests/unit/memory/test_fact_budget.py
```

In a separate experiment, making the recall clock one microsecond earlier than
the effective time reproduced the missing fact in four of four cases. That is
consistent with time filtering. It does not show that this happened during either
failure. One exploratory on-disk stress run timed out at 40 seconds.

The [recorded clock probe][original] then ran each affected test 48 times with a
fixed clock and 48 with a sampled UTC clock on each of [A](clock-a.json),
[B](clock-b.json) and the [combined revision](clock-grouped.json). All 576 cases
passed. No sampled clock reversal occurred. Case 0 checks the semantic match and
case 1 the episodic match. The values under `minimum` are minimum seconds between
the relevant effective time and the read. Live values vary by run.

In each checkout run `taskset -c 4 python -B -P "$src/clock.py.txt" 48 "$(git rev-parse HEAD)"`
with the same environment. The [local copy](clock.py.txt) formats imports, uses
`pairwise` for adjacent readings and a literal dictionary for the summary. The
linked original is retained for exact replay. These diagnostics do not establish
a general absence of intermittent failures.

[a]: https://github.com/lazarevtill/Morgan/commit/d046439ec52519357627ae08ec51989b933b0056
[b]: https://github.com/lazarevtill/Morgan/commit/5f1f352823e1b81bf7d3fb23eb26381207d2346e
[pr]: https://github.com/lazarevtill/Morgan/pull/204
[group]: https://github.com/lazarevtill/Morgan/commit/c5cdd3850df3f4162fde5ee8e72e8f918b9aaed5
[combined]: https://github.com/lazarevtill/Morgan/commit/32256d49f6b963855ec4e85cecaa5253f41b94df
[original]: https://github.com/lazarevtill/Morgan/blob/5a20019c60baa9cedca09755c84e0e1bd4c1ce25/docs/measurements/2027-01-01-fact-forms/clock.py.txt
