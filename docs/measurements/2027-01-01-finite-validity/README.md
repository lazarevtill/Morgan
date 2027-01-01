# A future end must outlast the effective start

SDK maintainers can reproduce how an invalid new assertion used to close a real fact
and leave no value at the transition. Validate the proposed end **after** resolving
the actual start inside the transaction. The [contract][contract] still permits empty
intervals caused by explicitly cancelling a future fact.

| Hypothesis | Owner | Baseline | Candidate | Dataset | Quality delta | Cost delta | Security | Independent reproduction | Decision | Evidence | Next step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Reject bad dates before calling the gate | SDK | Main | Check explicit start or caller clock | 36 confirmation cases | 0 → 12 of 24 invalid refused | One comparison | Missed 12 clamped starts | Same state digests | Reject | [Baseline](base-confirm.json) | Check the resolved start |
| Check the final start under the lock | Fact store | Main | `c6804a5e` | Same cases | 0 → 24 invalid refused, all 12 valid retained | No extra query | 12 priority checks preserved | Matching Linux reports, Windows confirmation | Accept for review | [Candidate](candidate-confirm.json) | Keep cancellation separate |

## Failure and controls

Reviewers can inspect the [frozen histories](protocol.md) before comparing results.
A writer may capture its clock just before a predecessor commits. An omitted start
then advances to the predecessor's start. Both an explicit and a clamped start can
be at or beyond the proposed end. A caller cannot reliably know that final start.

Each [development](base-dev.json) and [confirmation](base-confirm.json) panel had
24 invalid cases. The old gate created six otherwise absent projects and assigned
18 false successor links. The caller check on main prevented the six registrations
but left 12 false links. [Development](candidate-dev.json) and
[confirmation](candidate-confirm.json) with the store check left the serialized database
and scoped evidence unchanged on every refusal. The caller arm on the candidate combines
the precheck with the fixed store. The standalone caller comparison uses main.

The twelve positive windows in each panel lasted one microsecond. Each was visible at
its start and absent at the end. Caller objects, unrelated scopes, support and reopen
checks passed. The [priority cases](priority.py.txt) reproduced the [same outcomes](priority.json)
on both versions, including read-only refusal, identity and support errors, source
protection, prior schedules, historical overlap and adjacent intervals. No earlier data
is repaired. The panels cover controlled cases and give no estimate of incident rates.

## Replay

Engineers can run these Bash commands at the submitted revision with project dependencies
installed in an isolated Python environment. The [driver](check.py.txt) runs each arm on
a new temporary database per case. It reports the final evidence digest and counts per
history. The replay needs both measured commits in local Git history and LF checkouts.
It checks both package trees and both archived scripts before creating either worktree.

```bash
set -euo pipefail
umask 077
repo=$PWD
record=$repo/docs/measurements/2027-01-01-finite-validity
base=9226100f5596468749b3f58f12690eca59c704ae
candidate=c6804a5e860c7ce6744b9f01a91a6981755ad0a4
test "$(git rev-parse "$base:morgan_brain")" = 5748509d27dc91e2bedda633afb2a0568148e0f2
test "$(git rev-parse "$candidate:morgan_brain")" = a85edd632f0748b83f8c9691e27df1cab688d022
(cd "$record" && sha256sum --check - <<'PINS'
369de781b3625f4921c2d83b056baec3811c1bfb0f7bff33277157996f3fdce7  check.py.txt
c23c2f974241376811667287d55105d0d297e3ed4ecf72b61195feddc4efb752  priority.py.txt
PINS
)
work=$(mktemp -d)
git worktree add --detach -q "$work/base" "$base"
git worktree add --detach -q "$work/candidate" "$candidate"
mkdir "$work"/{home,config,tmp,data}
export HOME="$work/home" XDG_CONFIG_HOME="$work/config" PYTHONHASHSEED=0
export MORGAN_DATA_DIR="$work/data" TMPDIR="$work/tmp"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for arm in base candidate; do
  (
    cd "$work/$arm"
    export PYTHONPATH=$PWD
    for split in dev confirm; do
      out="$work/$arm-$split.json"
      timeout 120 python -B "$record/check.py.txt" --"$split" > "$out"
      cmp "$record/$arm-$split.json" "$out"
    done
    python -B "$record/priority.py.txt" > "$work/$arm-priority.json"
    cmp "$record/priority.json" "$work/$arm-priority.json"
  )
  git worktree remove "$work/$arm"
done
echo "$work"
```

The [published selection][selection] preceded confirmation. Two independent runs used
CPython 3.12.3, SQLite 3.45.1 and sqlite-vec 0.1.9 on the same Ryzen AI Max+ 395 under
WSL2. Both produced identical JSON on every comparison. Runs took 3.79–4.99 seconds
each with at most 52,436 KiB peak RSS. Windows CPython 3.12.10 and SQLite 3.49.1
matched the candidate confirmation after normalizing line endings. These are execution
costs for the fixture. No latency improvement was tested.

[selection]: https://github.com/lazarevtill/Morgan/commit/e68a7a34aeb0f9d591debe60765c666dbcc3c8a0
[contract]: ../../MEMORY_GUARANTEES.md#future-ended-fact-assertions
