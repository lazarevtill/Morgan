# Replay the Russian ranking study

Benchmark engineers can reproduce [the results](README.md) from a full Git clone.
Use Windows with the [frozen versions](protocol.md), Morgan's development
dependencies, PyArrow 24.0.0 and psutil 7.2.2 for CPU assignment. The
benchmarks add no runtime dependencies. Run from the repository root.

## Retrieve public data

Use these PowerShell commands to put the two releases in a fresh temporary
directory. No dataset loader executes. [The driver][run] verifies SHA-256
before reading the Parquet and TSV files. The original MIRACL topics are
Apache-2.0. MTEB distributes the [reranking release][pool] under CC BY-SA 4.0.
Credit Zhang et al. and the MTEB contributors. This repository includes
aggregate results, hashes and opaque query IDs only.

```powershell
$ErrorActionPreference = 'Stop'
$work = Join-Path ([IO.Path]::GetTempPath()) ([guid]::NewGuid().ToString())
New-Item -ItemType Directory -Path $work | Out-Null
$source = 'https://huggingface.co/datasets/mteb/MIRACLReranking/resolve/ab6f54eff185a84bc1f6ab96b56bc7df87433228'
foreach ($name in 'corpus','qrels','queries','top_ranked') {
  curl.exe -fsSL --proto '=https' --max-filesize 53000000 --max-time 180 `
    "$source/ru-$name/dev-00000-of-00001.parquet" -o "$work/ru-$name.parquet"
  if ($LASTEXITCODE) { throw "Cannot retrieve $name" }
}
$original = 'https://huggingface.co/datasets/miracl/miracl/resolve/5be20db9509754dadad47689368639fcec739c00/miracl-v1.0-ru'
curl.exe -fsSL --proto '=https' --max-filesize 120000 --max-time 60 `
  "$original/topics/topics.miracl-v1.0-ru-dev.tsv" -o "$work/ru.tsv"
if ($LASTEXITCODE) { throw 'Cannot retrieve topics' }
```

## Verify the decision

Reviewers can keep the same PowerShell session. The code below verifies both
development runs before either confirmation run. It checks the digests in
[replay.json](replay.json) and the full score objects. Use the [reviewed
scorer][score]. The original [frozen scorer][first] and the reviewed one
gave identical scores. An admission failure for the original study is expected.
A valid score can still be a negative decision. Inspect the JSON flag.

```powershell
@'
import hashlib, json, os, subprocess, sys
from pathlib import Path
import psutil

root = Path.cwd()
data = Path(sys.argv[1])
record = root / "docs/measurements/2026-12-31-russian-queries"
driver = root / "tests/benchmarks/miracl_russian.py"
scorer = root / "tests/benchmarks/miracl_score.py"
manifest = json.loads((record / "replay.json").read_bytes())
old = "98c49391e0e689aca86d11352760b2f4be01a54f"
new = "66de321c323dd30af51729913d34ce789207af34"
plan = record / "screen.json"

def digest(obj):
    b = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(b).hexdigest()

def check(ok):
    if not ok:
        raise SystemExit("Replay differs")

def run(cwd, script, *args, expected=0):
    env = dict(os.environ, PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1",
               MORGAN_DATA_DIR=str(data / "empty"), XDG_CONFIG_HOME=str(data / "config"))
    env["PYTHONPATH"] = os.pathsep.join([str(cwd), env.get("PYTHONPATH", "")])
    p = subprocess.run([sys.executable, "-B", script, *args], cwd=cwd, env=env,
                       stdout=subprocess.PIPE, timeout=1800)
    check(p.returncode == expected)
    return json.loads(p.stdout)

def verify(split, arm, result):
    key = split + "-" + arm
    check(digest(result) == manifest["files"][key]["canonical_sha256"])

for script, key in [(driver, "driver"), (scorer, "reviewed_scorer")]:
    check(hashlib.sha256(script.read_bytes()).hexdigest() == manifest[key])
check(run(root, driver, "--plan", data, expected=1) == json.loads(plan.read_bytes()))
trees = []
try:
    for arm, revision in [("old", old), ("new", new)]:
        cwd = data / arm
        check(not cwd.exists())
        subprocess.run(["git", "worktree", "add", "--detach", cwd, revision], check=True)
        trees.append(cwd)
    for split in ("dev", "holdout"):
        for cpu in (4, 9):
            psutil.Process().cpu_affinity([cpu])
            files = []
            for cwd in trees:
                result = run(cwd, driver, "--" + split, data)
                verify(split, cwd.name, result)
                path = data / f"{split}-{cwd.name}-{cpu}.json"
                with path.open("x", encoding="utf-8") as out:
                    json.dump(result, out)
                files.append(path)
            score = run(root, scorer, "--" + split, *files, "--plan", plan)
            verify(split, "score", score)
            check(score == json.loads((record / (split + ".json")).read_bytes()))
            check(score["passed"] and not score["failed"])
            print(cpu, split, score["decision"])
finally:
    for cwd in trees:
        subprocess.run(["git", "worktree", "remove", cwd], check=True)
'@ | python -B - "$work"
if ($LASTEXITCODE) { throw 'Ranking replay failed' }
```

The replay uses the same code twice on separate CPUs and compares every
ranked list against the two original processes. It gives a reproducibility
check on this stack. It adds no new data. The [recorded costs](replay.json)
are whole process wall times and sampled peak working set. The original
arm also computes both controls. Avoid interpreting wall time as a paired
latency comparison.

## Check the published lists

For the [separate coverage test](coverage.md), fetch the three archived
rankings and original judgments into the same folder. Run this step only
after completing the ranking study. The checks compare JSON objects so
terminal line endings are irrelevant.

```powershell
$archive = 'https://huggingface.co/datasets/miracl/mmteb-miracl-reranking/resolve/6d1962c527217f8927fca80f890f14f36b2802af/data'
curl.exe -fsSL --proto '=https' --max-filesize 300000 --max-time 60 `
  "$original/qrels/qrels.miracl-v1.0-ru-dev.tsv" -o "$work/official.tsv"
if ($LASTEXITCODE) { throw 'Cannot retrieve judgments' }
foreach ($run in 'bm25','mdpr','hybrid') {
  curl.exe -fsSL --proto '=https' --max-filesize 16000000 --max-time 180 `
    "$archive/$run/ru.gz" -o "$work/$run.gz"
  if ($LASTEXITCODE) { throw "Cannot retrieve $run" }
}
@'
import json, os, subprocess, sys
from pathlib import Path
import psutil
target = Path("docs/measurements/2026-12-31-russian-queries/coverage.json")
env = os.environ.copy()
env["PYTHONHASHSEED"] = "0"
env["PYTHONPATH"] = os.pathsep.join([str(Path.cwd()), env.get("PYTHONPATH", "")])
for cpu in (4, 9):
    psutil.Process().cpu_affinity([cpu])
    command = [sys.executable, "-B", "tests/benchmarks/miracl_coverage.py", sys.argv[1]]
    result = json.loads(subprocess.check_output(command, env=env, timeout=300))
    if result != json.loads(target.read_bytes()):
        raise SystemExit("Coverage differs")
    print(cpu, "coverage matched")
'@ | python -B - "$work"
if ($LASTEXITCODE) { throw 'Coverage failed' }
Write-Output $work
```

[run]: ../../../tests/benchmarks/miracl_russian.py
[score]: ../../../tests/benchmarks/miracl_score.py
[first]: https://github.com/lazarevtill/Morgan/blob/e263a14f4fd1e45abfd863aaca7d6141c8d323bc/tests/benchmarks/miracl_score.py
[pool]: https://huggingface.co/datasets/mteb/MIRACLReranking/tree/ab6f54eff185a84bc1f6ab96b56bc7df87433228
