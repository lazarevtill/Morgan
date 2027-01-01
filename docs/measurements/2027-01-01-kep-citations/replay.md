# Replay the two KEP citation studies

Reviewers can run the [ranking screen](protocol.md) and [client comparison](client.md)
against the same 52 labelled proposals. Both use development data. The 87 reserved paths
contribute names and object IDs only. The code checks the downloaded blobs against the
[manifest](manifest.json) and disconnects the corpus repository before any scoring.

## Prepare the public snapshot and compare results

Reproducers need a Linux clone containing the report and pinned Morgan commit, an activated
[development environment](../../../CONTRIBUTING.md) with CPython 3.12 and SQLite 3.45.1
with FTS5, and Git with partial fetch and `--refetch` support. Run this Bash block at the
clean repository root. Set `CPU` to an available logical CPU. Only the two explicit fetches
need network access. The printed private directory retains the snapshot and fresh receipts.

```bash
env -i PATH="$PATH" CPU="${CPU:-4}" bash --noprofile --norc <<'REPLAY'
set -euo pipefail
umask 077
work=$(mktemp -d)
echo "$work"
study=$PWD/docs/measurements/2027-01-01-kep-citations
export HOME="$work/home" XDG_CONFIG_HOME="$work/config" TMPDIR="$work/tmp"
export MORGAN_DATA_DIR="$work/data" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null
export GIT_TERMINAL_PROMPT=0 GIT_NO_LAZY_FETCH=1
mkdir "$HOME" "$XDG_CONFIG_HOME" "$TMPDIR" "$MORGAN_DATA_DIR"
(cd "$study" && sha256sum -c files.sha256 client.sha256)
test -z "$(git status --porcelain)"
base=d046439ec52519357627ae08ec51989b933b0056
pin=fd4dc6c74202fecb24a11a4121566b2b0e2123f9
tree=555a7633692be9e68c03fa39eab28771e18f9626
git worktree add --detach "$work/src" "$base"
(
  cd "$work/src"
  test "$(git rev-parse HEAD)" = "$base"
  export PYTHONPATH="$PWD"
  run_kep() {
    timeout 600 taskset -c "$CPU" python -B -P "$@"
  }
  run_kep "$study/label.py.txt"
  run_kep "$study/score.py.txt" --check
  run_kep "$study/selector.py.txt"
  run_kep "$study/sql.py.txt"
  run_kep - "$study/manifest.json" "$pin" "$tree" > "$work/dev-oids" <<'PY'
import json, re, sys
from pathlib import Path
m = json.loads(Path(sys.argv[1]).read_bytes())
assert [m["commit"], m["tree"]] == sys.argv[2:]
def blobs(rows):
    return {r[k] for r in rows for k in ("readme", "yaml")}
dev = blobs(r for r in m["files"] if r["id"] != 3022)
assert len(dev) == 108 and all(re.fullmatch("[0-9a-f]{40}", oid) for oid in dev)
assert len(m["reserved"]) == 87 and dev.isdisjoint(blobs(m["reserved"]))
print(*sorted(dev), sep="\n")
PY
  git init --bare -q "$work/public.git"
  (
    cd "$work/public.git"
    git remote add origin https://github.com/kubernetes/enhancements.git
    git -c credential.helper= fetch --no-tags --filter=blob:none --depth=1 \
      --no-recurse-submodules origin "$pin"
    test "$(git rev-parse FETCH_HEAD)" = "$pin"
    test "$(git rev-parse 'FETCH_HEAD^{tree}')" = "$tree"
    git update-ref refs/heads/pin FETCH_HEAD
    git -c credential.helper= fetch --refetch --no-filter --no-tags --no-recurse-submodules \
      --no-write-fetch-head --stdin origin < "$work/dev-oids"
    git remote remove origin
    git cat-file --batch-all-objects --batch-check='%(objecttype) %(objectname)' |
      awk '$1 == "blob" {print $2}' | LC_ALL=C sort > "$work/blobs"
    cmp "$work/dev-oids" "$work/blobs"
    git worktree add --detach --no-checkout "$work/book" refs/heads/pin
  )
  run_kep "$study/prepare.py.txt" "$work/book" > "$work/manifest.json"
  cmp "$study/manifest.json" "$work/manifest.json"
  run_kep "$study/score.py.txt" "$work/book" > "$work/results.json"
  cmp "$study/results.json" "$work/results.json"
  run_kep "$study/clients.py.txt" "$work/book" > "$work/client.json"
  run_kep - "$work/client.json" "$study/client-4.json" "$study/client-9.json" <<'PY'
import json, sys
from pathlib import Path
def stable(path):
    data = json.loads(Path(path).read_bytes())
    for key in ("metadata_ns", "fts_ns"):
        del data["sqlite_metrics"][key]
    return json.dumps(data, sort_keys=True, allow_nan=False)
observed, cpu4, cpu9 = map(stable, sys.argv[1:])
assert observed == cpu4 == cpu9
PY
)
git worktree remove "$work/src"
echo "Both development comparisons matched"
REPLAY
```

The first comparison requires byte equality for the manifest and [ranking results](results.json).
The second checks every JSON field against [CPU 4](client-4.json) and [CPU 9](client-9.json)
except the two SQLite build durations. This retains index sizes, rankings and citation hashes.
