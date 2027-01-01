# Repeat the QuAC hybrid screen

Benchmark engineers can reproduce the [two runs](README.md) using a clean
Windows x64 Python 3.12.10 development environment and this report. The
[registration][design] preceded the [measured driver][driver] at
`64e2338a381066cbe3ec9bcf93e310f739d2fd65`. Both runs used the existing
[input helpers][engine]. No HTTP service is needed.

## Prepare the inputs

Operators should check the [protocol](protocol.md) for versions, licenses,
lengths and hashes. Set `$data` to the [validation JSON][quac]. Set `$model`
to a directory with the pinned [tokenizer][tok] as `tokenizer.json` and the
[AVX2 model][onnx] as `model.onnx`. Use absolute paths. The harness verifies
both files before loading. Use no provider or existing Morgan workspace.
We used NumPy 1.26.4, tokenizers 0.22.2, ONNX Runtime 1.17.3, psutil 7.2.2,
Pydantic 2.14.4, MCP 1.30.0 and SQLite 3.49.1.

Use PowerShell from a full checkout of this report with the engine commit
available. Fetch that exact commit if needed. Choose an allowed logical CPU.
The script pins the process before loading the model. The validator used
another detached copy and CPU 9.

```powershell
$ErrorActionPreference = 'Stop'
$study = Join-Path (Get-Location) 'docs/measurements/2027-01-01-quac-hybrid'
$engine = '7bbd8baeba981bba29a6e83131974484177e0fb1'
$work = Join-Path ([IO.Path]::GetTempPath()) ([guid]::NewGuid().ToString())
New-Item -ItemType Directory -Path $work | Out-Null
$src = Join-Path $work 'engine'
git worktree add --detach $src $engine
if ($LASTEXITCODE -ne 0) { throw 'Missing engine' }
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
$cpu = 4
Push-Location $src
```

## Run and compare

Reviewers can run the three synthetic checks before ranking. The
[runner](run.py.txt) verifies lexical totals, source positions, top-one
retention and all denominators. Only the `resources` field may vary between
reproductions. Investigate ranking differences before interpreting results.

```powershell
foreach ($part in 'rank','policy','analysis') {
    python -P -B "$study/$part.py.txt"
    if ($LASTEXITCODE -ne 0) { throw $part }
}
$result = python -P -B "$study/run.py.txt" $data $model $cpu
if ($LASTEXITCODE -ne 0) { throw 'Experiment failed' }
$fresh = Join-Path $work 'fresh.json'
[IO.File]::WriteAllText($fresh, $result + [char]10, [Text.UTF8Encoding]::new($false))
@'
import hashlib, json, sys
from pathlib import Path
study, fresh = map(Path, sys.argv[1:])
for file in (study / "run-4.json", study / "run-9.json", fresh):
    value = json.loads(file.read_bytes())
    print(file.name, value.pop("resources"))
    canonical = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    assert hashlib.sha256(canonical.encode()).hexdigest() == (
        "dae67a71559ba53cf9d4425ca4f9d8bbb4e56677cd8f48260516f9e9564459f4"
    )
    assert len(value["arms"]) == 33
    assert not any(value["estimates"][key]["passed"] for key in ("A", "B"))
'@ | python -P -B - $study $fresh
if ($LASTEXITCODE -ne 0) { throw 'Mismatched scores' }
Pop-Location
git worktree remove $src
```

## Interpret differences

Researchers can inspect [ranking](rank.py.txt), [policy](policy.py.txt)
and [paired inference](analysis.py.txt) separately. Both receipts have the
same `orders` hash. The hybrid methods shared vectors and fused complete
rankings before selecting positions. We checked the adapter against handbook
search on first and last turns. A reviewer checked 246 synthetic position
and anchor combinations and 24 further cases including dialogue resets,
unavailable anchors, changed future turns and invalid positions. Two initial
expectations were corrected during fixture development. These additional
checks were local. The three self-checks above accompany the report.
The coordinator also ran the recipe with the same pinned dependencies
supplied through `PYTHONPATH`. That third run matched the digest. No
serving, permission or lifecycle behavior changed.

[design]: https://github.com/lazarevtill/Morgan/commit/4334975320023d4fc75c39d3195432a0e4417956
[driver]: https://github.com/lazarevtill/Morgan/commit/64e2338a381066cbe3ec9bcf93e310f739d2fd65
[engine]: https://github.com/lazarevtill/Morgan/tree/7bbd8baeba981bba29a6e83131974484177e0fb1
[quac]: https://s3.amazonaws.com/my89public/quac/val_v0.2.json
[tok]: https://huggingface.co/sentence-transformers/paraphrase-MiniLM-L3-v2/resolve/4ca70771034acceecb2e72475f72050fcdde4ddc/tokenizer.json
[onnx]: https://huggingface.co/sentence-transformers/paraphrase-MiniLM-L3-v2/resolve/4ca70771034acceecb2e72475f72050fcdde4ddc/onnx/model_quint8_avx2.onnx
