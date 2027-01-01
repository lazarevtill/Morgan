# Verify the recorded decisions

Reviewers can check the recorded timings without creating a handbook or running
a timer. From a clean report checkout in the [replay environment](replay.md),
the following command verifies the receipts and recomputes all nine cells
and both memory limits. It also compares the observed checks and corpus on the
two CPUs. A valid digest checks file consistency. Review the scripts and Git
history to assess what was measured.

```bash
python -B - <<'PY'
from hashlib import sha256
from pathlib import Path
import json

from tests.benchmarks.handbook_load import digest, score

root = Path("docs/measurements/2027-01-01-handbook-load")
base = "9226100f5596468749b3f58f12690eca59c704ae"
first = "813d3fdecda735d7b221d1baf117015a09863c0e"
revised = "2241f01704cf9f04e4c357c4d459ed3e0ee1ee23"
checks = json.loads((root / "guards.json").read_bytes())
errors = json.loads((root / "rejected-guards.json").read_bytes())
for guard, sha in checks["guards"].items():
    assert sha256((root / (guard + ".txt")).read_bytes()).hexdigest() == sha
    assert checks[base][guard] == checks[revised][guard]
assert checks[base]["verify.py"] == errors[base] != errors[first]

panels = {}
for name in ("rejected4", "dev4", "dev9", "held4", "held9"):
    old = name == "rejected4"
    data = json.loads((root / (name + ".json")).read_bytes())
    assert data.pop("receipt_sha256") == digest(data)
    for script, sha in data["scripts"].items():
        assert sha256((Path("tests/benchmarks") / script).read_bytes()).hexdigest() == sha
    assert data["heads"] == {"A": base, "B": first if old else revised}
    assert data["cpu"] == int(name[-1])
    stage = "held" if name.startswith("held") else "dev"
    assert data["stage"] == stage
    fixed = [data[k] for k in ("fixture", "parity", "calls", "dependencies", "scripts")]
    assert panels.setdefault(stage, fixed) == fixed
    result = score(data["rounds"])
    assert data["score"] == result
    print(name, "timing gates", result["passed"], "peak KiB", result["peak_kib"])
    for cell, v in result["cells"].items():
        if "saving" in v:
            print(cell, v["wins"], v["saving"], v["ci95"])
        if not v["passed"]:
            print(cell, v["median"], v["p95"])
PY
```

The timing checks alone pass even for the [first attempt](rejected4.json).
Its [refusal order](rejected-guards.json) changed. Only the revision with the
[matching responses](guards.json) qualified for confirmation.
