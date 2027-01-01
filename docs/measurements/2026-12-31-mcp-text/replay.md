# Reproduce personal MCP response sizes and costs

Benchmark engineers can verify the [selected adapter](README.md), the
[rejected second pass](second-pass.md) and the initial [size screen](screen.json)
on Windows. Each run captures structured and text responses from the same
synthetic histories in temporary databases.

## Audit the totals without running Morgan

Reviewers can run this PowerShell block from the repository root with Python alone.
It sums per-tool counts and checks the paired conversion ratios. The receipts
retain the timing pairs and the size summaries. They omit the individual SDK
responses and per-call size rows. Reconstructing those rows, checking input
hashes, verifying output parity and repeating the size bootstrap require the
full replay below.

```powershell
@'
import json, math, statistics
from pathlib import Path

folder = Path("docs/measurements/2026-12-31-mcp-text")
for panel in ("dev", "holdout"):
    data = json.loads((folder / f"one-pass-{panel}.json").read_bytes())
    size = data["size"]
    for metric in ("cl100k_base", "o200k_base", "text_bytes", "result_bytes"):
        totals = [sum(t[metric]["totals"][i] for t in size["tools"].values())
                  for i in range(2)]
        saving = 1 - totals[1] / totals[0]
        value = size["all"][metric]
        if totals != value["totals"] or not math.isclose(saving, value["saving"]):
            raise SystemExit(f"{panel} {metric} differs")
        print(panel, metric, totals, f"{saving:.2%}")
    for run in data["cost"]:
        pairs = run["pairs_ns"]
        ratio = statistics.median(p["candidate"]["all"] / p["baseline"]["all"] for p in pairs)
        if len(pairs) != 12 or not math.isclose(ratio, run["median_paired"]):
            raise SystemExit(f"{panel} timing differs")
        print(panel, run["cpu"], f"{1-ratio:.2%}")
'@ | python -B -
if ($LASTEXITCODE) { throw 'Totals differ' }
```

## Prepare the full replay

Use a full Git clone with the measurement commits, development dependencies,
the [pinned versions](protocol.md), tiktoken 0.12.0, psutil 7.2.2,
httpx 0.29.0 and Starlette 1.11.2. The measured PC had CPUs 4 and 9 available.
Use the same Python environment for both arms. The scripts verify Morgan imports
and clean revisions.

Run this PowerShell block from the repository root. The public vocabularies
are data files under 6 MiB combined. The offline scorer verifies the hashes
in [the protocol](protocol.md). No model or inference endpoint is required.
The rejected candidate is archived on `lab/mcp-validated-text`. The
[selected revision][pr] is `b5709419f027e7b9d1703b4859bd98c8b1a13af0`.
A shallow or single-branch clone may need the other commits fetched first.

```powershell
$ErrorActionPreference = 'Stop'
$vocab = Join-Path ([IO.Path]::GetTempPath()) ([guid]::NewGuid().ToString())
New-Item -Path $vocab -ItemType Directory | Out-Null
foreach ($key in 'cl100k_base','o200k_base') {
  curl.exe -fsSL --proto '=https' --max-time 120 --max-filesize 3800000 `
    "https://openaipublic.blob.core.windows.net/encodings/$key.tiktoken" `
    -o "$vocab/$key.tiktoken"
  if ($LASTEXITCODE) { throw 'Vocabulary download failed' }
}
```

## Compare the runs

Reviewers should continue in the same session. The block verifies exact sizes,
call and transport results. It recomputes the cost decisions on the replay
machine. Timing variations are expected. A changed decision stops the replay.
Only a passing development pair opens confirmation for the second adapter.
The first candidate has no confirmation run.

```powershell
@'
import hashlib, json, os, subprocess, sys, tempfile
from contextlib import contextmanager
from pathlib import Path
import psutil

record = Path("docs/measurements/2026-12-31-mcp-text")
vocab = Path(sys.argv[1])

def check(ok, what):
    if not ok:
        raise SystemExit("Mismatch in " + what)

def receipt(name):
    return json.loads((record / (name + ".json")).read_bytes())

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def driver(work, revision, suffixes):
    folder = work / revision
    folder.mkdir()
    for suffix in suffixes:
        name = f"mcp_text{suffix}.py"
        src = f"{revision}:tests/benchmarks/{name}"
        (folder / name).write_bytes(subprocess.check_output(["git", "show", src]))
    return folder

@contextmanager
def checkout(folder, revision):
    subprocess.run(["git", "worktree", "add", "--detach", folder, revision], check=True)
    try:
        yield folder
    finally:
        subprocess.run(["git", "worktree", "remove", folder], check=True)

def run(folder, scripts, suffix, *args):
    env = dict(os.environ, PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1")
    env["PYTHONPATH"] = os.pathsep.join([str(folder), env.get("PYTHONPATH", "")])
    argv = [sys.executable, "-B", scripts / f"mcp_text{suffix}.py", *args]
    return subprocess.check_output(argv, cwd=folder, env=env, timeout=300)

screen = receipt("screen")
with tempfile.TemporaryDirectory() as tmp:
    work = Path(tmp)
    scripts = driver(work, screen["revision"], ["", "_score"])
    with checkout(work / "original", screen["head"]) as base:
        for item in screen["runs"]:
            psutil.Process().cpu_affinity([item["cpu"]])
            source = work / "source.json"
            source.write_bytes(run(base, scripts, "", "--dev"))
            check(sha(source.read_bytes()) == item["raw_sha256"], "screen inputs")
            scores = run(base, scripts, "_score", "--dev", source, vocab)
            check(sha(scores) == item["score_sha256"], "screen scores")
            check(json.loads(scores)["passed"], "size screen")

for label in ("second-pass", "one-pass-dev", "one-pass-holdout"):
    archived = receipt(label)
    size = archived["size"]
    first = label == "second-pass"
    split = "--" + size["split"]
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        scripts = driver(work, archived["runner" if first else "driver"],
                         ["", "_score", "_cost", "_transport"])
        with (checkout(work / "base", size["head"]) as base,
              checkout(work / "new", size["candidate"]) as new):
            for cpu in (4, 9):
                psutil.Process().cpu_affinity([cpu])
                a, b = work / "base.json", work / "new.json"
                a.write_bytes(run(base, scripts, "", split))
                b.write_bytes(run(new, scripts, "", split, "--head", size["candidate"]))
                raw = run(base, scripts, "_score", split, a, vocab,
                          "--candidate", b, size["candidate"])
                scores = json.loads(raw)
                del scores["rows"]
                check(scores == size and scores["passed"], "paired size and content")
                cost = json.loads(run(new, scripts, "_cost", split, a, b, size["candidate"]))
                check(cost["inputs"] == [size["input_sha256"], size["candidate_sha256"]],
                      "timed inputs")
                out = vocab / f"{label}-{cpu}.json"
                out.write_text(json.dumps(cost), encoding="utf-8")
                print(label, cpu, cost["decision"], cost["median_paired"], cost["ci95"])
                check(cost["decision"] == ("stop" if first else "pass"), "cost decision")
                if split == "--dev":
                    expected = archived["transport"]
                    if first:
                        expected = expected["baseline"]["stdio"]
                    for tree, revision, args in [(base, size["head"], []),
                                                (new, size["candidate"], ["--compact"])]:
                        report = json.loads(run(tree, scripts, "_transport", revision, *args))
                        check(report["stdio"] == report["http"] == expected, "transport")
'@ | python -B - "$vocab"
if ($LASTEXITCODE) { throw 'See failed replay above' }
```

The replay saves aggregate timing receipts beside the vocabulary files.
It checks bytes separately from timing. A different PC can give a
different cost decision on the same evidence. Preserve both results and
report the machine, versions and raw timing pairs if that happens.

We checked both recipes after the decision on the same PC. All size and
transport checks matched. On CPUs 4 and 9 respectively, the second rendering
took 12.23% and 12.51% longer. One-pass conversion saved 11.21% and 13.35%
on development and 11.55% and 11.60% on confirmation. These are repeat
checks on already opened fixtures. The [results](README.md) use only the
original measurements.

[pr]: https://github.com/lazarevtill/Morgan/pull/198
