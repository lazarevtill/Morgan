# Two correctness checks and the combined tree

Maintainers can review [strict answer validation][answer] and [model cleanup][guard] separately.
The first decides whether a generated turn can be saved. The second decides when a caller can
release a workspace. Both improved the specified outcomes on a second checkout. This ledger
continues the [handbook wave][prior]. No changes to the two runtime paths are included here.

## Decisions

Reviewers can reproduce each comparison with the linked checks. These are two finite sets of
synthetic controls. There is no common quality score.

| Hypothesis | Owner | Baseline | Candidate | Dataset | Quality delta | Cost delta | Security | Independent reproduction | Decision | Evidence | Next step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Reject ambiguous answers before storage | Strict chat | 44/72 | 72/72 | Each of two panels | 28 more exact outcomes per panel | +2.17 and +2.25 µs CPU per validation on a separate mix | Byte-identical database on refusal, provenance and audit reasons checked | Six matching receipts across checkouts | ACCEPT for review | [Report][answer] | Review [#226][p226] |
| Check fields early in a backend | Adapter | 44/72 | 66/72 | Same cases | Six audit errors masked | Same count and generation calls | No ambiguous writes | Same six receipts | REJECT | [Faults][faults] | Preserve audit order |
| Wait for the existing guardian on cancellation | Local session | 9/18 | 18/18 | Event-controlled lifecycle | Nine premature exits corrected | Waits for actual cleanup, timeouts unchanged | Locks retained through reap, STOP unchanged, failures visible | Matching traces, five extra STOP passes | ACCEPT for review | [Report][guard] | Review [#227][p227] |

One additional run of the published guides reproduced all deterministic receipts. The extra
[CPU 7 run][extra] measured +2.20 µs (+70.6%) per validation on the same mix. On the
subprocess replay, main failed the immediate STOP lock check in attempts 2 through 5.
The candidate passed all 15 comparisons, 68 suite tests and five extra STOP runs.
This variation is why the cleanup decision requires the event-controlled checks.

## Boundaries and acceptance checks

Integrators can use this map to locate the new checks. The [scope matrix][matrix] still
applies to the surrounding memory and team services. Validation of generated fields and
completion of local cleanup confer no authority to act.

```mermaid
flowchart LR
    R[Scoped evidence] --> A[Strict generation]
    A --> B[Completion and usage audit]
    B --> U[Unique fields and eligible citations]
    U --> T[Atomic turn guard]
    B --> X[Refuse before writes]
    U --> X
    M[Explicit local session] --> C[One pending launch]
    C --> G[Guardian shutdown]
    G --> J[Observe cleanup result]
    J --> L[Release supervisor lock]
```

| Capability | Status for these revisions | Evidence and limits |
| --- | --- | --- |
| Unique fields and citation IDs | Verified on controlled fixtures in [#226][p226] | Escaped and equivalent duplicates refused. No check of semantic entailment. |
| Strict answers | Experimental, opt-in | Successful controls preserved current evidence and attribution. Provider behavior unmeasured. |
| Cancellation while launching or reaping | Verified on controlled fixtures in [#227][p227] | Immediate lock checks. Synthetic process and POSIX locks only. |
| Live provider quality, external clients and production recovery | Unverified here | No model endpoint, private evidence, deployment or service changes. |
| Identity administration, task scheduling and downstream recall of exported copies | Outside this wave | No new capability or disclosure decision. |

## Compatibility of the submissions

Reviewers can use the [manifest](combined.json) to reproduce the temporary test tree. It
includes 36 non-draft PRs from [#188][p188] through [#227][p227] on main
`d046439ec52519357627ae08ec51989b933b0056`. It excludes [draft #218][draft] and this
later report. Both ascending and descending PR order gave tree
`3e96e33f24c527334d30f3c6167cead841606ef0`. The new answer tests coexist with the
[separate strict token-count change][p192].

The [Ubuntu suite][run] passed 3,188 tests and ten subtests with seven skips and two
warnings in 524.40 seconds. The local selection passed 798 tests in 76.66 seconds.
Ruff, formatting, mypy and Bandit passed. The individual Linux runs for [#226][run226]
and [#227][run227] passed 2,932 and 2,930 tests respectively, with seven skips each.
The test snapshot changes no branch protection and confers no merge approval.

From the root of a full clone containing the pinned commits and this report, run the block
below with Git 2.43 or newer. Fetch missing commits first. It creates only Git objects.
The temporary commits vary by time. Either printed commit can be used in a detached
checkout for the [standard checks](../../../CONTRIBUTING.md).

```bash
python -B - <<'PY'
import json, subprocess
from pathlib import Path
m = json.loads(Path("docs/measurements/2027-01-01-validation/combined.json").read_bytes())
def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()

assert len(m["refs"]) == len({r["pr"] for r in m["refs"]}) == 36
for order in (m["refs"], reversed(m["refs"])):
    current = m["base"]
    for row in order:
        head = row["head"]
        assert git("rev-parse", "--verify", head + "^{commit}") == head
        tree = git("merge-tree", "--write-tree", current, head)
        current = git("-c", "user.name=Check", "-c", "user.email=review@example.test",
                      "commit-tree", tree, "-p", current, "-p", head, "-m", "Local check")
    assert tree == m["tree"]
    for folder, key in [("morgan_brain", "package"), ("tests", "tests")]:
        assert git("rev-parse", current + ":" + folder) == m["local"][key]
    print(tree, current)
PY
```

## Ranked next questions

Researchers should prioritize these independent checks by observable failure and cost.

1. Test whether whole-response abstention can distinguish missing answers on the existing
   public conversation development split. Reject a high refusal rate that discards useful
   evidence. Leave confirmation sealed on failure.
2. Check whether dropping the import buffer before JSON parsing lowers peak allocation.
   Retain the existing capacity, byte limit, error ordering and latency vetoes. Do not
   promote the current draft on an allocation estimate.
3. Defer semantic claims about generated answers until a reader and a licensed dataset
   support direct scoring. A successful structural check cannot settle this question.

[prior]: https://github.com/lazarevtill/Morgan/blob/a7fabe84c55a051620fff0b9a66cc4385bb12f39/docs/measurements/2027-01-01-kep-citations/wave.md
[answer]: ../2027-01-01-answer-json/README.md
[guard]: ../2027-01-01-guardian-release/README.md
[extra]: ../2027-01-01-answer-json/parse-7.json
[faults]: ../2027-01-01-answer-json/adapter-held.json
[matrix]: ../2026-12-31-recall-cost/boundaries.md
[p188]: https://github.com/lazarevtill/Morgan/pull/188
[p192]: https://github.com/lazarevtill/Morgan/pull/192
[p226]: https://github.com/lazarevtill/Morgan/pull/226
[p227]: https://github.com/lazarevtill/Morgan/pull/227
[draft]: https://github.com/lazarevtill/Morgan/pull/218
[run226]: https://github.com/lazarevtill/Morgan/actions/runs/53116156028/job/164480789319
[run227]: https://github.com/lazarevtill/Morgan/actions/runs/53116177058/job/164480858030
[run]: https://github.com/lazarevtill/Morgan/actions/runs/53116240877
