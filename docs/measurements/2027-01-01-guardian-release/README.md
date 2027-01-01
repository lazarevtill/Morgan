# Cancellation during guardian cleanup

Maintainers can use these checks to review who holds the workspace while a local model
session shuts down. **Accept the cleanup fix for review.** The original caller could exit
while shutdown was still running. The fix waits for launch and shutdown to finish before
releasing the supervisor lock and socket directory. It preserves launch and cleanup errors
and propagates cancellation after successful cleanup.

## What reproduced

Reviewers can compare the [protocol](protocol.md) with the [controlled cases](cleanup.py.txt)
and [process runs](process.json). The controlled cases delayed launch, readiness or shutdown
using events and real local locks. Eight baseline failures left shutdown running and one
interrupted launch on repeated cancellation. The fix passed all 18 checks.

| Fixture | [Main](main.json) | [Candidate](candidate.json) |
| --- | ---: | ---: |
| Controlled cancellation and error schedules | 9/18 | 18/18 |
| STOP with a synthetic subprocess | 2/5 | 5/5 |
| Shutdown with a synthetic subprocess | 5/5 | 5/5 |
| Expiry with a synthetic subprocess | 5/5 | 5/5 |
| Subprocess total on CPU 6 | 12/15 | 15/15 |

On main, STOP attempts 2, 3 and 4 raised `BlockingIOError` on the [immediate lock check][lock].
The test retains its eight-second deadline, attempt marker and no-proposal check. The candidate
also passed 68 related tests and five additional independent STOP attempts on CPU 9.
The [CI failure][ci] showed the same symptom. Its precise cause and the frequency of this
interleaving in production remain unknown. The fixtures used no real model or external service.

## Replay

Reproducers can check the [receipt hashes](cleanup.sha256) and both deterministic outputs
from a clean Linux clone of the report with both measured commits available. Use an
activated [development environment](../../../CONTRIBUTING.md) with CPython 3.12.3, SQLite
3.45.1 and Pydantic 2.14.4. The original and independent runs on CPUs 4 and 9 of one WSL2
Ryzen AI MAX+ 395 produced identical receipts. The [submitted revision][guide] changed only
the guide after the measured candidate. Its runtime and tests are identical.

From the repository root, run the block below on a host with the listed logical CPUs.
Use `export REAL=1` first to include the Unix-socket fixtures. Each private environment lets
isolated child processes import the correct checkout. The script reports every known baseline
STOP failure at line 87. Its frequency may vary. Any other failure stops the replay.
The printed directory retains the outputs and any failed checkout.

```bash
env -i PATH="$PATH" REAL="${REAL:-0}" bash --noprofile --norc <<'REPLAY'
set -euo pipefail
umask 077
study=$PWD/docs/measurements/2027-01-01-guardian-release
(cd "$study" && sha256sum -c cleanup.sha256)
work=$(mktemp -d /tmp/mg.XXXXXX)
echo "$work"
export HOME="$work" GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
deps=$(python -c 'import sysconfig;print(sysconfig.get_path("purelib"))')
for arm in main candidate; do
  sha=d046439ec52519357627ae08ec51989b933b0056
  if [[ $arm == candidate ]]; then sha=092ef34cdf938562733c96fdc4c4d5cb58ae1762; fi
  run=$work/$arm
  mkdir -p "$run"/{h,c,t,d}
  git worktree add --detach "$run/src" "$sha"
  (
    cd "$run/src"
    test "$(git rev-parse HEAD)" = "$sha"
    export HOME="$run/h" XDG_CONFIG_HOME="$run/c" TMPDIR="$run/t" MORGAN_DATA_DIR="$run/d"
    python -m venv --without-pip "$run/v"
    py=$run/v/bin/python
    site=$("$py" -c 'import sysconfig;print(sysconfig.get_path("purelib"))')
    printf '%s\n' "$PWD" "$deps" > "$site/pin.pth"
    "$py" -IB - <<'PY'
from pathlib import Path
from morgan_brain import model_guardian, model_cycle
for module in (model_guardian, model_cycle):
    assert Path(module.__file__).resolve().parent == Path.cwd() / "morgan_brain"
PY
    for cpu in 4 9; do
      taskset -c "$cpu" "$py" -B "$study/cleanup.py.txt" > "$run/$cpu.json"
      cmp "$run/$cpu.json" "$study/$arm.json"
    done
    if [[ $REAL == 1 ]]; then
      "$py" -B - "$study/process.json" "$run" "$arm" <<'PY'
import json, subprocess, sys
from pathlib import Path
from xml.etree import ElementTree
spec = json.loads(Path(sys.argv[1]).read_bytes())
out, arm = Path(sys.argv[2]), sys.argv[3]
node = spec["fixture"]
def check(cpu, label, tests, count):
    xml = out / (label + ".xml")
    cmd = ["taskset", "-c", str(cpu), sys.executable, "-B", "-m", "pytest", "-q",
           "-p", "no:cacheprovider", "--tb=short", f"--junitxml={xml}", *tests]
    result = subprocess.run(cmd, timeout=600)
    report = ElementTree.parse(xml)
    cases = report.findall(".//testcase")
    assert len(cases) == count
    assert not report.findall(".//skipped") and not report.findall(".//error")
    failures = report.findall(".//failure")
    if result.returncode == 0:
        assert not failures
        return
    assert arm == "main" and result.returncode == 1 and len(failures) == 1
    case = next(c for c in cases if c.find("failure") is not None)
    assert case.get("name") == node.split("::")[-1] + "[stop]"
    text = failures[0].text or ""
    assert "test_owner_loop.py:87:" in text and "BlockingIOError" in text
    print(label, "known main STOP failure at line 87", flush=True)
for i in range(1, 6):
    check(6, f"attempt-{i}", [node], 3)
if arm == "candidate":
    check(6, "suite", spec["candidate_suite"]["files"], 68)
    for i in range(1, 6):
        check(9, f"extra-{i}", [node + "[stop]"], 1)
PY
    fi
    test -z "$(git status --porcelain)"
  )
  git worktree remove "$run/src"
done
REPLAY
```

[lock]: https://github.com/lazarevtill/Morgan/blob/d046439ec52519357627ae08ec51989b933b0056/tests/integration/test_owner_loop.py#L82-L90
[ci]: https://github.com/lazarevtill/Morgan/actions/runs/53113311305/job/164471875850
[guide]: https://github.com/lazarevtill/Morgan/commit/fe11fb02616dfce003a8adf641d57d92a0eba540
