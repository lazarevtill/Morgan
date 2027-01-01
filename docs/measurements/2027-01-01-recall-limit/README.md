# Refuse negative recall limits before reading memory

CLI and SDK maintainers should **accept the correction for review**.
On a five-item keyword fixture, asking for −1 returned four items. A
negative SQLite limit places no upper bound on the query and Python's
negative slice drops items from the end. See the [registered
comparison](protocol.md). This is a result-count bug within an authorized
scope. We observed no cross-owner disclosure.

| HYPOTHESIS | OWNER | BASELINE | CANDIDATE | DATASET | QUALITY DELTA | COST DELTA | SECURITY | INDEPENDENT REPRODUCTION | DECISION | EVIDENCE | NEXT STEP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Reject negative limits before recall | Core and CLI | Integer width | Nonnegative validation | 216 synthetic cases | 180/216 to 216/216, ties caller validation | 18 negative CLI database opens to zero | Existing scope and MCP results preserved | Six files identical on a fresh checkout | ACCEPT for review | [Both panels](#results-by-panel) | Keep zero and positive counts |

## Results by panel

Reviewers can compare the same [frozen requests](inputs.json) at each
revision. Each panel covered 12 count choices, three scopes and three
interfaces. The CLI and SDK each accepted nine negative requests per
panel on the baseline. The candidate refused them all. The unchanged
outcomes included 132 successful calls and 48 MCP errors overall.
A caller already refusing negative integers gets the same rejection
decisions. This correction provides that behavior for callers that do
not precheck.

| Panel | Baseline returns at −1 for project / plus personal / all | Corrected | Unchanged |
| --- | --- | ---: | ---: |
| ASCII, 40 events per owner and project | [39 / 79 / 119](base-14011.json) | [18](fix-14011.json) | 90 |
| Unicode at a historical cutoff | [47 / 95 / 143](base-27397.json) | [18](fix-27397.json) | 90 |

The second fixture stored 48 original events plus two corrections per
owner and project. One correction was in effect, the other still in
the future. One current fact cited a live source. At width 100 the
named project returned all 49 eligible records including that fact.
The CLI and SDK returned zero rows at zero and eight when omitted.
MCP continued to accept 1–20. No universal upper bound was added.

The separate [guard](guard.py.txt) intercepted construction in eight
negative text and JSON invocations. Attempts fell from [eight](base-guard.json)
to [zero](fix-guard.json). All eight malformed counts still failed in
argument parsing. A modified SDK query no longer reached the store.
The query field validates normal construction, the gate checks a query
that changed later and the CLI refuses before opening the database.

## Repeat the comparison

Benchmark engineers should use Bash on Linux with the full Git history
and an activated development environment. We ran Python 3.12.3, Pydantic
2.14.4, MCP 1.30.0, SQLite 3.45.1 and sqlite-vec 0.1.9 under WSL2 on a
Ryzen AI MAX+ 395. Run from the root of this report. Use a CPU available
on your host. The runs used logical CPUs 4 and 9 with separate checkouts
and no live model or external provider.

```bash
set -euo pipefail
umask 077
study=$PWD/docs/measurements/2027-01-01-recall-limit
work=$(mktemp -d)
base=9226100f5596468749b3f58f12690eca59c704ae
fix=49cbf3471990c64d569b1ddc9c79dbcf134f82a4
git worktree add --detach "$work/base" "$base"
git worktree add --detach "$work/fix" "$fix"
export HOME=$work/home XDG_CONFIG_HOME=$work/config MORGAN_DATA_DIR=$work/data
export TMPDIR=$work/tmp PYTHONHASHSEED=0 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$HOME" "$XDG_CONFIG_HOME" "$TMPDIR"
for arm in base fix
do
  (
    cd "$work/$arm"
    export PYTHONPATH=$PWD
    mode=--baseline
    if [[ "$arm" == fix ]]; then mode=--candidate; fi
    python -B "$study/limit.py.txt" --manifest | cmp "$study/inputs.json" -
    python -B "$study/guard.py.txt" "$mode" | cmp "$study/$arm-guard.json" -
  )
done
for seed in 14011 27397
do
  for arm in base fix
  do
    (
      cd "$work/$arm"
      export PYTHONPATH=$PWD
      python -B "$study/limit.py.txt" --panel "$seed" > "$work/$arm-$seed.json"
      cmp "$study/$arm-$seed.json" "$work/$arm-$seed.json"
    )
  done
  (
    cd "$work/fix"
    PYTHONPATH=$PWD python -B "$study/limit.py.txt" \
      --compare "$work/base-$seed.json" "$work/fix-$seed.json"
  )
done
git worktree remove "$work/base"
git worktree remove "$work/fix"
```

## Audit limits

Auditors should compare the response hashes and [driver](limit.py.txt)
along with the counts. Each receipt retains the status, open count, hit
count and a digest of the response. The two replicas produced identical
file bytes. We checked ordered SDK payloads, CLI JSON, compact MCP content,
abstention, project membership, provenance and current support. Test
counts describe finite controls. No confidence interval or retrieval
quality estimate follows.

The first baseline invocation emitted one SDK diagnostic before its
JSON. We configured the harness logger before running any queries,
checked both input hashes were unchanged and repeated it. All 108 parsed
rows matched. The [measured runner][runner] identifies the updated
script. The two implementation commits above precede integration. No
product code changed in the instrumentation repair.

[runner]: https://github.com/lazarevtill/Morgan/commit/139cdbbcb6e39e2ab82c72700fe91b22b1f2a18e
