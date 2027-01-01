# Can access changes avoid rebuilding unchanged handbooks?

This preregistration tells maintainers how to decide whether avoiding duplicate lexical work
materially reduces temporary Python allocations during an entire team reload. The baseline
is `d046439ec52519357627ae08ec51989b933b0056`. It builds both indexes before restoring
identical objects. B may reuse a validated index on exact ordered chunk and model equality
after reading every source again. Record B's full commit before running confirmation.

## Workload

Reviewers can use these synthetic controls to separate redundant builds from required
refreshes. The frozen generator in [bench.py.txt](bench.py.txt) uses fixed Git metadata and
repeated operational language with one ticket per procedure. Its LF SHA-256 is
`7f2053fac640fbc649bdd5805b1900b49e28a7b0aa217e53d3d97ab278cc0606`.
The receipts include all three Git pins and snapshots of the resulting chunks and responses.

| Panel | Seed | Files in alpha + beta | Sections/file | Total |
| --- | ---: | ---: | ---: | ---: |
| dev | 29471 | 8 + 8 | 128 | 2,048 |
| confirm | 84239 | 8 + 16 | 96 | 2,304 |

Every fresh process builds a temporary Git repository and exercises this sequence once.
Only a synthetic reader credential and isolated stores are used. The configured local
model adapter is constructed, with socket connections blocked. No model or service runs.

| Operation | Reader access | Git and model changes | B must build |
| --- | --- | --- | --- |
| startup | alpha | Initial pins, local model | Both |
| access | both | None | Neither |
| mixed | alpha | Alpha changes one word | Alpha |
| repin | both | Both move to a later empty commit, text unchanged per space | Both |
| model | both | Embedding model name changes | Both |

## Decision rule

Operators use these gates to require a material saving without trading away a required
check. Start one-frame tracemalloc after collection immediately before
`build_team_app(TeamMemory.from_file(...))` or the entire awaited `app.state.reload(...)`.
Include worker dispatch, Git calls, model setup and service replacement. Stop before
verification. Previously live objects, child processes and native allocations lie outside
this incremental Python peak. Process peak RSS is a separate budget check.

On **each** panel and operator, pair three fresh runs per revision by ordinal. Require
access peak savings of at least 20% and at least 2 MiB in **every** pair. The absolute floor rules
out small savings on a noisy operation, the relative floor requires a meaningful fraction
of the whole reload. Reject any other operation whose median grows by both >10% and
>1 MiB. Report all raw pairs, spread and medians. These repeated controls do not estimate
population variance, end-to-end latency, quality gains or savings on real repositories.

Require the declared lexical build count and one tokenization per rebuilt section only.
Check all Git calls, file admission and metadata reads, space identities, exact grants,
index identity, complete chunk payloads, lexical rankings and top-five responses for six
probes per space. Changed inputs must still pass full validation. Review malformed
decisions, invalid reloads and revocation independently before acceptance. Any integrity,
authorization or compatibility regression rejects B. Retain failures and stop on a failed
gate. Never tune on confirmation.

## Reproduction

Independent engineers use these commands to match the driver to each clean Linux checkout.
Use CPython 3.12.3, Git 2.43.0 and the dependency versions asserted by the driver.
Reference hardware is an AMD Ryzen AI Max+ 395 under WSL. Use one CPU per operator,
450 MiB RSS, 45 MiB scratch and 90 seconds per three runs. Set `driver` to the absolute
LF file, `A` and `B` to full revisions, `cpu` to the chosen CPU, and `out` to a fresh
private directory outside the checkout. Use the same environment for both arms.
The primary operator runs AAA then BBB per panel, the second BBB then AAA.
Keep confirmation sealed until development passes and B is frozen.

```bash
set -eu
export HOME="$out" TMPDIR="$out/tmp" XDG_CONFIG_HOME="$out/conf" MORGAN_DATA_DIR="$out/data"
mkdir -p "$TMPDIR" "$XDG_CONFIG_HOME" "$MORGAN_DATA_DIR"
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
# In the corresponding checkout, select panel=dev or confirm and rev=$A or $B.
export PYTHONPATH="$PWD"
for trial in 1 2 3
do
  taskset -c "$cpu" timeout 30 python -B -P "$driver" "$panel" "$rev" >> "$out/$panel-$rev.jsonl"
done
# Once both arms have completed, compare their receipts.
python -B -P "$driver" score "$panel" "$out/$panel-$A.jsonl" "$out/$panel-$B.jsonl" "$B"
```

Both operators must report the same per-panel behavior digest and driver hash.
This is an in-process resource comparison against current Morgan. Competing systems,
semantic search, requests in flight and invalid inputs are outside this measurement.
