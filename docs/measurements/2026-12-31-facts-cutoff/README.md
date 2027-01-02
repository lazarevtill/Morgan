# Historical and scheduled fact listings

CLI and MCP users can now ask which facts apply at an explicit instant without knowing
their source IDs. Both interfaces use the [existing gate](../../../morgan_brain/memory/gate.py).
The [revision guide](../../REVISION_CLIENT.md) explains how later corrections can change a
past result and how to recognize an older server that silently ignores the argument.

| Hypothesis | Owner | Baseline | Candidate | Dataset | Quality delta | Cost delta | Security | Independent reproduction | Decision | Evidence | Next step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Y, forward effective time to the gate | CLI and MCP | `cc91292` | `8a20a28` | Two synthetic insertion orders | 0 → 32 explicit requests with correct IDs and echoed time | One open and gate call per success, none on invalid input | Scope and source labels matched | Logs matched on replay | Accept for review | [Protocol](protocol.md), [receipt](results.json) | Check client support before relying on a cutoff |

## Outcomes

Reviewers can use the [independent fixture](../../../tests/benchmarks/facts_cutoff.py)
to test replacement and support changes one microsecond apart. A source forks and then
merges. The verifier reverses the order of subject groups, keeps the order within each
timeline and compares unordered IDs against both hand labels and the gate. It checks
subject filters, explicit cross-project reads, a second owner and equivalent offsets.

| Requests per interface | CLI before | MCP before | CLI and MCP after, each |
| --- | --- | --- | --- |
| 16 valid explicit | 16 parser refusals | 12 wrong sets, 4 coincidental matches, 0 echoes | 16 correct sets and echoes |
| 6 invalid explicit | 6 parser refusals | 6 accepted | 6 time validation errors before opening |
| 2 implicit | Current facts | Current facts | Same payloads with no new field |

The two orders repeat the same cases. These are deterministic checks on synthetic
histories with in-memory MCP, independent of answer generation or retrieval speed.
A separate review of `78e2a3b` covered 70 scenarios across text, JSON and MCP.
A broader test caught a missing usage cue in the MCP tool description. We restored
the cue at `8a20a28` and repeated the independent fixture with identical logs.
A supplemental 202-row check at that revision found 201 eligible facts. The MCP
limits of 1, 50 and 200 left 200, 151 and one respectively.

## Replay the independent cases

Use Linux with the [development environment](../../../CONTRIBUTING.md), Python 3.12.3,
MCP 1.30.0 and SQLite 3.45.1. The published replay formats the original frozen fixture,
separates calls from checks and asserts the echoes directly. The original and published
versions produced byte-identical observation logs. The verifier hash in the receipt
identifies the original. The extra review scenarios and limit check are supplemental.
Run from the checkout that contains this report.

```bash
set -eu
record=$PWD/docs/measurements/2026-12-31-facts-cutoff
work=$(mktemp -d)
export TMPDIR=$work
check() {
  git worktree add --detach "$work/$1" "$2"
  (
    cd "$work/$1"
    env -i PATH="$PATH" HOME="$work" XDG_CONFIG_HOME="$work/config" \
      PYTHONPATH="$PWD" PYTHONNOUSERSITE=1 PYTHONHASHSEED=0 TMPDIR="$work" \
      MORGAN_EMBEDDING_BACKEND=none MORGAN_DATA_DIR="$work/data" \
      python -B "$record/../../../tests/benchmarks/facts_cutoff.py" > "$work/$1.log"
  )
  python -B - "$record/results.json" "$work/$1.log" "$1" <<'PY'
import hashlib, json, pathlib, sys
receipt, log, arm = sys.argv[1:]
expected = json.loads(pathlib.Path(receipt).read_bytes())["results"][arm]["log_sha256"]
if hashlib.sha256(pathlib.Path(log).read_bytes()).hexdigest() != expected:
    raise SystemExit("Observation log differs from the receipt")
PY
  git worktree remove "$work/$1"
}
check baseline cc91292269b1dabc168dab2a748d94d210746565
check candidate 8a20a28ea191e878a44f88b2a17374a562896d1a
echo "$work"
```
