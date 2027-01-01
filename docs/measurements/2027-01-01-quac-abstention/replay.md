# Replaying the whole-response screen

Benchmark engineers can use this check to match every score before comparing runtimes.
Use the pinned [ranking environment][env], Python 3.12.10 on Windows x64, SQLite 3.49.1,
Pydantic 2.14.4, NumPy 1.26.4, tokenizers 0.22.2, ONNX Runtime 1.17.3, psutil 7.2.2 and
MCP 1.30.0. Run from a full Git checkout of this report with both prior commits available.

## Data and invocation

Reproducers should set `$data` to the absolute path of the public [QuAC validation JSON][data]
and `$model` to a directory holding [the tokenizer][tok] as `tokenizer.json` and [the
AVX2 weights][onnx] as `model.onnx`. See the [protocol](protocol.md) for access, license
and scoring. The [previous loader][loader] checks the exact files and uses one CPU thread.
This replay requires no server or download. Select an available CPU in PowerShell.
The original checks used CPU 4 and an independent run on CPU 9.

```powershell
$ErrorActionPreference = 'Stop'
$study = Join-Path (Get-Location) 'docs/measurements/2027-01-01-quac-abstention'
$work = Join-Path ([IO.Path]::GetTempPath()) ([guid]::NewGuid().ToString())
New-Item -ItemType Directory -Path $work | Out-Null
$engine = Join-Path $work 'engine'
$rank = Join-Path $work 'ranking'
git worktree add --detach $engine 7bbd8baeba981bba29a6e83131974484177e0fb1
if ($LASTEXITCODE) { throw 'Missing input revision' }
git worktree add --detach $rank 09a12e72a20a19061796f3f58d7e002c9272d73b
if ($LASTEXITCODE) { throw 'Missing ranking revision' }
$env:PYTHONPATH = $engine
$env:PYTHONNOUSERSITE = '1'
$env:PYTHONHASHSEED = '0'
$env:PYTHONUTF8 = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:MORGAN_DATA_DIR = Join-Path $work 'empty'
$env:XDG_CONFIG_HOME = Join-Path $work 'config'
$env:HF_HUB_OFFLINE = '1'
$env:TOKENIZERS_PARALLELISM = 'false'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:RAYON_NUM_THREADS = '1'
$cpu = 4
Push-Location $engine
try {
    foreach ($line in Get-Content -LiteralPath "$study/files.sha256") {
        $digest, $name = $line -split '  ', 2
        if ((Get-FileHash -LiteralPath "$study/$name").Hash -ne $digest) { throw $name }
    }
    foreach ($part in 'frontier','signals') {
        python -P -B "$study/$part.py.txt"
        if ($LASTEXITCODE) { throw $part }
    }
    $result = python -P -B "$study/run.py.txt" $data $model $rank $cpu
    if ($LASTEXITCODE) { throw 'Ranking or scoring failed' }
    $fresh = Join-Path $work 'fresh.json'
    [IO.File]::WriteAllText($fresh, $result + [char]10, [Text.UTF8Encoding]::new($false))
@'
import json, sys, hashlib
from pathlib import Path
folder, fresh = map(Path, sys.argv[1:])
for path in (folder / "run-4.json", folder / "run-9.json", fresh):
    data = json.loads(path.read_bytes())
    print(data.pop("resources"))
    assert len(data["arms"]) == 22
    packed = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    assert hashlib.sha256(packed.encode()).hexdigest() == (
        "6809a2141d9e0efa0bb2b79ff0724276d5e40972655542aff1a3ba7ab70e6756"
    )
'@ | python -P -B - $study $fresh
    if ($LASTEXITCODE) { throw 'Receipts differ' }
} finally {
    Pop-Location
}
foreach ($checkout in $engine, $rank) {
    git worktree remove $checkout
    if ($LASTEXITCODE) { throw 'Checkout retained' }
}
Write-Output $fresh
```

## Result identity

Reviewers should use the digest above to compare the two operators and any new run.
It excludes only `resources`. It covers all 22 arms, scores, decisions, matched
ordering digest, encoder counts and a digest of the candidate signals. The [driver][driver]
was fixed before ranking. The [file hashes](files.sha256) cover the original receipts.

[env]: https://github.com/lazarevtill/Morgan/blob/09a12e72a20a19061796f3f58d7e002c9272d73b/docs/measurements/2027-01-01-quac-hybrid/replay.md
[loader]: https://github.com/lazarevtill/Morgan/blob/09a12e72a20a19061796f3f58d7e002c9272d73b/docs/measurements/2027-01-01-quac-hybrid/run.py.txt
[data]: https://s3.amazonaws.com/my89public/quac/val_v0.2.json
[tok]: https://huggingface.co/sentence-transformers/paraphrase-MiniLM-L3-v2/resolve/4ca70771034acceecb2e72475f72050fcdde4ddc/tokenizer.json
[onnx]: https://huggingface.co/sentence-transformers/paraphrase-MiniLM-L3-v2/resolve/4ca70771034acceecb2e72475f72050fcdde4ddc/onnx/model_quint8_avx2.onnx
[driver]: https://github.com/lazarevtill/Morgan/commit/0dda3a7c4c3af855aef9f1e4bd0bb5969be756d8
