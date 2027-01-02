# Overlapping evidence can exhaust the strict request counter

Strict chat maintainers can keep the four-call limit and still try a smaller request.
If four facts cite the next four sources, halving eight groups to four can render the
same records in the same order. The [packer][packer] now skips a consecutive repeat
of a verified oversized request within that turn. It still counts every different
request and generates only against a fresh, validated count.

[packer]: ../../../morgan_brain/app/strict_context.py

| Hypothesis | Owner | Baseline | Candidate | Dataset | Quality delta | Cost delta | Security | Independent reproduction | Decision | Evidence | Next step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B2, skip an unchanged failed count | Strict chat | `cc91292` | `3cac60b` | 960 synthetic confirmation cases | 432 → 574 exact reference requests, +14.79 points | 3,419 → 3,347 counter calls | No infeasible admissions or changed successes | CPU 9 reproduced every trace | Accept for review | [Protocol](protocol.md), [results](b2-held4-score.json) | Measure overlap frequency before estimating impact on deployments |

## What each policy retained

Reviewers can compare the first fitting request in the normal sequence with any
complete request that fits. The reference tries every scheduled prefix without a call
cap. All other policies get four calls including the base. Each split contains 96
projects, each tried with and without history at five budgets. Infeasible cases count
as zero reference matches in all arms. The fallback is simulated from measured counts.

| Split | Policy | Reference matches / 960 | Any fit returned | Calls | Prior successes changed |
| --- | --- | ---: | ---: | ---: | ---: |
| Development | Main | 432 | 432 | 3,418 | 0 |
| Development | Last call tries first group | 426 | 762 | 3,418 | 192 |
| Development | Skip identical failure | 573 | 573 | 3,346 | 0 |
| Confirmation | Main | 432 | 432 | 3,419 | 0 |
| Confirmation | Last call tries first group | 428 | 764 | 3,419 | 192 |
| Confirmation | Skip identical failure | 574 | 574 | 3,347 | 0 |

The 95% paired project bootstrap intervals for the gain were 138 to 144 cases in
[development](b2-dev4-score.json) and 139 to 144 in [confirmation](b2-held4-score.json).
These intervals describe variation within the four constructed families. Changing the
share of repeated groups could materially change the result.

On confirmation, 72 gains came from facts with one source and 70 from facts with two
overlapping sources. The two families without repeated requests had zero gains.
Every prior successful request, including history, survived. All 196 infeasible cases
were refused, as were **190 feasible cases**. The fallback admitted all 764 feasible
cases but shortened 192 previous successes, failing the preservation requirement.

## Safety and cost

Reviewers can check that a skipped count carries no authority to generate. Comparison
uses the full request fingerprint, including history, provenance and generation options.
A byte refusal clears the previous fingerprint. The provider must count identical
requests deterministically. Skipping a call cannot detect a transient change at that
instant. Every actual call retains model, template and fingerprint checks.

The counter uses an invented template. One additional local fingerprint may be needed
after a failed count. A recovered request may now reach generation, so fewer counter
calls do not establish lower total cost, latency or token use. We measured no answers.

The [regression test](../../../tests/unit/app/test_strict_context.py) checks the
exact sequence through history removal. Supplemental [before](b2-guard-base.json)
and [after](b2-guard-candidate.json) controls covered 31 synthetic chat cases and one
same-ID change of author. Two refusals became answers. The remaining statuses matched.
Mocked provider checks verified the final receipt at 300 seconds, refusal at 300.001
seconds and rejection of inconsistent usage. The separate guard script is identified
by hash only. Its observations are outside the primary score.

## Repeat both comparisons

Engineers can use this Bash replay with the [development dependencies][dev] and
the [versions in the protocol](protocol.md). The [runner][runner] checks Git
revisions, imported paths, counter source and input and request digests.
Each raw row gives the scheduled request ordinals, their template counts, actual
call ordinals and the selected ordinal, with zero for refusal. Matching ordinals
within a case are identical requests. Both CPUs produced the same rows and scores.
[Hashes](sha256.json) cover both sets of files. We include CPU 4's copies here.
The second process used another CPU on the same host.

[dev]: ../../../CONTRIBUTING.md
[runner]: ../../../tests/benchmarks/strict_counts.py

```bash
set -eu
record=$PWD/docs/measurements/2026-12-31-strict-counts
work=$(mktemp -d)
git worktree add --detach "$work/main" cc91292269b1dabc168dab2a748d94d210746565
git worktree add --detach "$work/candidate" 3cac60bbf000cd4837df48618e8d8e1474f8147a
git worktree add --detach "$work/runner" b4bc6453f389528e97694f67ae8654ee0e5b1bfc
runner=$work/runner/tests/benchmarks/strict_counts.py
export HOME=$work XDG_CONFIG_HOME=$work/config MORGAN_DATA_DIR=$work/data TMPDIR=$work
export PYTHONHASHSEED=0 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for split in dev held; do
  for cpu in 4 9; do
    base=$work/b2-dev$cpu
    out=$work/b2-$split$cpu
    set -- --dev
    if [ "$split" = held ]; then
      set -- --holdout "$base-main.json" "$base-candidate.json"
    fi
    for arm in main candidate; do
      (cd "$work/$arm"
       PYTHONPATH=$PWD taskset -c "$cpu" python -B "$runner" \
         --revision "$(git rev-parse HEAD)" "$@" > "$out-$arm.json")
    done
    (cd "$work/main"
     PYTHONPATH=$PWD taskset -c "$cpu" python -B "$runner" \
       --compare "$out-main.json" "$out-candidate.json" > "$out-score.json")
    python -B - "$out-score.json" <<'PY'
import json, sys
if not json.load(open(sys.argv[1]))["passed"]:
    raise SystemExit("Gate failed")
PY
  done
done
python -B - "$record" "$work" <<'PY'
import hashlib, json, sys
from pathlib import Path
record, work = map(Path, sys.argv[1:])
checks = json.loads((record / "sha256.json").read_bytes())
for name, expected in checks.items():
    if name.startswith(("b2-dev", "b2-held")):
        if hashlib.sha256((work / name).read_bytes()).hexdigest() != expected:
            raise SystemExit(f"Changed receipt {name}")
PY
for tree in main candidate runner; do git worktree remove "$work/$tree"; done
echo "$work"
```
