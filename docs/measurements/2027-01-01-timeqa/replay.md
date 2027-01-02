# Repeat the TimeQA development comparison

Retrieval engineers can replay the [registered experiment][registration]
from the [measured driver][driver] and check every score against the two
published runs. The driver uses the same Morgan code as `d046439e`. The
test split stays closed because the candidate failed on development.

## Prepare a detached copy

Operators can isolate the run in a new PowerShell session on Windows x64
with AVX2. Start at the root of a full checkout containing these receipts
and the driver commit. Use a clean Python 3.12.10 development environment
with SQLite 3.49.1, NumPy 1.26.4, ONNX Runtime 1.17.3, tokenizers 0.22.2,
psutil 7.2.2, Pydantic 2.14.4 and MCP 1.30.0.

Set three absolute paths using the [protocol](protocol.md) for sources,
licenses and SHA-256 values. Use `$train` for `human_annotated_train.json`,
`$dataset` for QuAC `val_v0.2.json` (title overlap only) and `$local` for
the existing MiniLM directory containing `tokenizer.json` and `model.onnx`.
Use CPU 4 for the first run. For independent replication repeat the whole
procedure with CPU 9 in a separate checkout. Each run has a 15-minute
limit and a 768 MiB memory limit. No network or memory database is needed.

```powershell
$ErrorActionPreference = 'Stop'
$cpu = 4
$relative = 'docs/measurements/2027-01-01-timeqa'
$study = Join-Path (Get-Location) $relative
$driver = '8aee84bd8f344012ff8a09bd09722261c4825aa2'
$work = Join-Path ([IO.Path]::GetTempPath()) ([guid]::NewGuid().ToString())
New-Item -ItemType Directory -Path $work | Out-Null
$src = Join-Path $work 'driver'
git worktree add --detach $src $driver
if ($LASTEXITCODE -ne 0) { throw 'Missing driver' }
$code = Join-Path $src $relative
$env:MORGAN_DATA_DIR = Join-Path $work 'unused'
$env:XDG_CONFIG_HOME = Join-Path $work 'config'
$env:PYTHONPATH = $src
$env:PYTHONHASHSEED = '0'
$env:PYTHONUTF8 = '1'
$env:PYTHONNOUSERSITE = '1'
$env:HF_HUB_OFFLINE = '1'
$env:TOKENIZERS_PARALLELISM = 'false'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:RAYON_NUM_THREADS = '1'
Push-Location $src
```

## Verify the receipts before running

Reviewers can check the [first](run-4.json) and [independent](run-9.json)
receipts offline. This verifies all four script names and hashes against the
detached files. The digest covers the entire canonical JSON object except
`resources`, including the assignment, evidence order hash and all 18 arms.

```powershell
function Test-TimeqaReceipt([string]$file, [int]$processor) {
    @"
import hashlib, json, sys
from pathlib import Path
if not __debug__:
    raise RuntimeError("Enable Python assertions")
code, file = map(Path, sys.argv[1:3])
scripts = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in code.glob("*.py.txt")}
assert set(scripts) == {"inputs.py.txt", "rank.py.txt", "run.py.txt", "score.py.txt"}
result = json.loads(file.read_bytes())
assert result["scripts"] == scripts
resources = result.pop("resources")
assert resources["cpu"] == int(sys.argv[3])
scores = result["scores"]
assert len(scores["arms"]) == 18 and scores["decision"] == "reject"
assert (scores["n"], scores["positives"], scores["pairs"], scores["components"]) == (
    1171, 982, 191, 37
)
raw = json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False)
assert hashlib.sha256(raw.encode()).hexdigest() == (
    "ad5e700d5d0f00d852569f058ac401ea022bc454fd89c8b5425a52df3a0a550e"
)
print(file.name, resources)
"@ | python -P -B - $code $file $processor
    if ($LASTEXITCODE -ne 0) { throw "Receipt mismatch in $file" }
}
Test-TimeqaReceipt "$study/run-4.json" 4
Test-TimeqaReceipt "$study/run-9.json" 9
```

## Run the checks and compare a fresh result

Reproducers should verify both input hashes and annotation offsets with
`inputs.py.txt`, then run the synthetic ranking and scoring checks. The
runner compares the derived panel with [manifest.json](manifest.json)
and verifies both model files and the loader by SHA-256 before inference.
Keep the new receipt in `$work` for comparison if any field differs.

```powershell
python -P -B "$code/inputs.py.txt" $train $dataset
if ($LASTEXITCODE -ne 0) { throw 'Input check failed' }
foreach ($part in 'rank','score') {
    python -P -B "$code/$part.py.txt"
    if ($LASTEXITCODE -ne 0) { throw $part }
}
$result = python -P -B "$code/run.py.txt" $train $dataset $local $cpu
if ($LASTEXITCODE -ne 0 -or @($result).Count -ne 1) { throw 'Experiment failed' }
$fresh = Join-Path $work "fresh-$cpu.json"
[IO.File]::WriteAllText($fresh, $result + [char]10, [Text.UTF8Encoding]::new($false))
Test-TimeqaReceipt $fresh $cpu
Pop-Location
git worktree remove $src
if ($LASTEXITCODE -ne 0) { throw 'Inspect the detached copy' }
```

[registration]: https://github.com/lazarevtill/Morgan/commit/cf899545ad799e2c705289227d0e4419574fa10f
[driver]: https://github.com/lazarevtill/Morgan/tree/8aee84bd8f344012ff8a09bd09722261c4825aa2
