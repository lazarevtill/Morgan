# Keep the current reciprocal rank fusion constant

Retrieval maintainers should keep `k=60` for [episodic recall][main]. Transferring the handbook
constant of 10 improved development nDCG@8 by **0.00064** against the strongest matched
baseline. The [frozen protocol][plan] required at least 0.020 and a positive lower bound.
The paired 95% interval was **−0.00096 to +0.00174**. Both runs stopped at development.
A separate [Indonesian depth experiment](depth-results.md) found a larger gain against
shorter lists, but simple score addition still scored higher. Neither candidate
advanced to Finnish or Japanese confirmation. Morgan's runtime is unchanged.

| Hypothesis | Owner | Baseline | Candidate | Dataset | Quality delta | Cost delta | Security | Independent reproduction | Decision | Evidence | Next step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A smaller constant favors high single-list ranks | Retrieval | Morgan `ec464fea`, k=60 | Same fusion, k=10 | MIRACL Russian dev, 1,252 topics | +0.00064 nDCG@8 | Same 16 IDs per source and eight output slots | Public lists only, no access checks exercised | CPU 9 matched every byte | Reject | [Receipt](development.json) | Retain 60 |

## What changed in the top eight

Reviewers can compare the same archived BM25 and mDPR lists under each rule.
Fusion used 16 ranks per source, mDPR first, returning eight unique IDs. RRF sums
`1 / (k + rank)` across lists using one-based ranks. Score summation gives each
list equal weight after scaling its 16 scores to the unit interval.
All three archives supplied at least 64 entries per topic. We kept every topic and
3,560 positive judgments. Each returned position counts as positive, explicitly
irrelevant or unjudged. Unjudged results earned zero. Recall averages the fraction
of each topic's positives retrieved. All measures except Hit@1 use eight slots.
The `All` column reports the fraction of topics with every positive retrieved.

| Rule | nDCG | MRR | Hit@1 | Hit@8 | Recall | All | Positive | Zero | Unjudged |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Empty | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| BM25 | 0.32320 | 0.40561 | 0.31070 | 0.59425 | 0.37007 | 0.18690 | 1,286 | 1,873 | 6,857 |
| mDPR | 0.39348 | 0.47528 | 0.36342 | 0.70767 | 0.46886 | 0.27077 | 1,505 | 1,987 | 6,524 |
| Alternate | 0.42223 | 0.50587 | 0.36342 | 0.76518 | 0.51084 | 0.29313 | 1,652 | 2,228 | 6,136 |
| Min–max score sum | 0.45611 | 0.55840 | 0.44489 | 0.77875 | 0.52775 | 0.30431 | 1,729 | 2,339 | 5,948 |
| RRF 60 | 0.46128 | 0.56079 | 0.44649 | 0.77716 | 0.53386 | 0.31070 | 1,757 | 2,344 | 5,915 |
| RRF 10 | 0.46192 | 0.56090 | 0.44569 | 0.77796 | 0.53490 | 0.31150 | 1,758 | 2,345 | 5,913 |

RRF 10 changed 181 ordered lists and added two unjudged entries. It won 45 topics,
tied 1,174 and lost 33 on nDCG. We grouped questions sharing a positive ID or normalized
text into 1,184 connected components. Each of 10,000 paired bootstrap draws resampled
whole components and selected the strongest comparator again. The seed was 301.

## Sensitivity and limits

Search engineers can use these checks to see how ties, missing judgments and depth
affect the comparison. With BM25 first, the gain fell to 0.00049. Removing unjudged
results without refilling gave +0.00067. Only 12 topics had fully judged lists for
both constants. Their +0.00620 difference gives little information about the rest.

At 64 IDs per source the ordering reversed. RRF 60 scored 0.48502 and RRF 10 scored
0.48353. The larger union contained 3,200 positives against 2,648 at depth 16.
Even perfect selection from those unions could average at most 0.87390 and 0.73863
recall@8 respectively. Depth was an exploratory sensitivity check with four times
the input positions and no separate acceptance test. The archived hybrid scored
0.51705 at a different input depth and was excluded from the matched comparison.

This replay uses published retrieval results. It cannot estimate Morgan's retrieval
latency, token use, model cost, authorization behavior or generated answer quality.

## Reproduce the development receipts

Benchmark engineers can run the PowerShell block from this repository root on Windows
with Python 3.12.10, psutil 7.2.2, Git, curl.exe and CPUs 4 and 9 available.
Use a clone with both driver commits available. The example fetches 75,452,433 bytes
of public [MIRACL][paper] data from the Apache-2.0 archives in the [protocol](protocol.md).
The runners check the [Russian](inputs.json) and [Indonesian](depth.md) data against
pinned hashes before parsing. No dataset script or model runs. To reuse local data,
append the quoted path to a folder containing `ru/` and `id/` after `python -B -`.
Each subfolder needs the five original files with the names in the block.

On a Ryzen AI Max+ 395 the [Russian runner][script] took 15.547 s on CPU 4 and 14.937 s on CPU 9.
Observed memory peaks were 78,450,688 bytes sampled and 80,388,096 bytes respectively.
A supplemental heap-based calculation on CPU 9 matched all 14 ranking digests and
metrics. See the [depth report](depth-results.md) for Indonesian resources and the
independent reconstruction. The block replays both archived runners. For each,
the two Windows outputs were byte-identical. The committed receipts replace the
final CRLF with LF. Expect `two_points` and `lower_bound` on both CPUs, plus
`id_margin` for Indonesian. These are the failed criteria.

```powershell
@'
import hashlib, json, os, subprocess, sys, tempfile
from pathlib import Path
import psutil

record = Path("docs/measurements/2026-12-31-shallow-fusion")
panels = [
    ("ru", "shallow_fusion", "development",
     "b247fd705a324731992fee4b2bc022674b955442",
     "4970c071fa4d75d62731a9ff515fd4940a9aa3f8a957c42df1f3a8d0251086f0"),
    ("id", "fusion_depth", "depth-dev",
     "ffaa634b25d7fa9cf9374ce52f637d0b7aa28fd0",
     "14a1f23148c76aee7f0167440a0c10fa5c62a391fedd995638c62b7f7cc780a1"),
]
hf = "https://huggingface.co/datasets/miracl/"
labels = hf + "miracl/resolve/5be20db9509754dadad47689368639fcec739c00"
runs = hf + "mmteb-miracl-reranking/resolve/6d1962c527217f8927fca80f890f14f36b2802af/data"

def download(root, code):
    (root / code).mkdir()
    prefix = f"miracl-v1.0-{code}"
    urls = {"topics.tsv": f"{labels}/{prefix}/topics/topics.{prefix}-dev.tsv",
            "labels.tsv": f"{labels}/{prefix}/qrels/qrels.{prefix}-dev.tsv"}
    for name in ("bm25", "mdpr", "hybrid"):
        urls[name + ".gz"] = f"{runs}/{name}/{code}.gz"
    for name, url in urls.items():
        subprocess.run(["curl.exe", "-fsSL", "--proto", "=https", "--max-time", "180",
                        "--max-filesize", "16000000", url, "-o", root / code / name], check=True)

for code, runner, receipt, head, stdout_sha in panels:
    expected = (record / (receipt + ".json")).read_bytes()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(tmp)
        if len(sys.argv) == 1:
            download(root, code)
        tree = Path(tmp) / "source"
        subprocess.run(["git", "worktree", "add", "--detach", tree, head], check=True)
        try:
            env = dict(os.environ, PYTHONHASHSEED="0", PYTHONPATH=str(tree))
            cmd = [sys.executable, "-B", "-m", "tests.benchmarks." + runner, "--dev", root]
            for cpu in (4, 9):
                psutil.Process().cpu_affinity([cpu])
                raw = subprocess.check_output(cmd, cwd=tree, env=env, timeout=300)
                digest = hashlib.sha256(raw).hexdigest()
                if digest != stdout_sha or raw.replace(b"\r\n", b"\n") != expected:
                    raise SystemExit(f"{code} CPU {cpu} differs")
                print(code, cpu, json.loads(raw)["failed"])
        finally:
            subprocess.run(["git", "worktree", "remove", tree], check=True)
'@ | python -B -
if ($LASTEXITCODE) { throw 'Replay failed' }
```

[paper]: https://aclanthology.org/2023.tacl-1.63/
[main]: https://github.com/lazarevtill/Morgan/blob/ec464feac62fe2a5da4d44515b10fd3ec7a05a9e/morgan_brain/memory/recall/fusion.py
[plan]: https://github.com/lazarevtill/Morgan/blob/4ed75adade73535c9bcc3b2bb956fb91d9c47220/docs/measurements/2026-12-31-shallow-fusion/protocol.md
[script]: https://github.com/lazarevtill/Morgan/blob/b247fd705a324731992fee4b2bc022674b955442/tests/benchmarks/shallow_fusion.py
