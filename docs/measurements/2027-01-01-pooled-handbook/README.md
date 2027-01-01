# Should handbook search rerank passages by page?

Retrieval maintainers should **reject the extra page index** for this task. On 3,538
development replies, the proposed `page` method recovered 2,021 complete evidence sets.
Morgan hybrid with up to three user turns (`hybrid_h`) recovered 2,111. The candidate
gained 450 and lost 540 against that control. The confirmation panel stayed closed.
The comparison changes no runtime behavior and promotes no control.

## Decision under the frozen protocol

Reviewers can check each [pre-registered gate][frozen] against the [CPU 4](dev-4.json)
and [independent CPU 9](dev-9.json) receipts. The primary measure averages complete
coverage within each page group, then weights the 74 groups equally. Pooled counts
weight every reply equally and can give a different ordering.

- `page` scored 57.19% against 59.34% for `hybrid_h`, a **−2.15 percentage point**
  difference. Passing required +5 points. The paired 95% interval of −4.61 to +0.11
  points included zero. In 10,000 group resamples the strongest control was
  `hybrid_h` in 9,044, `page_h` in 897 and `sql_page` in 59.
- Removing repeated current questions left 3,223 replies across 74 groups. The
  candidate beat `sql_page` by 0.62 points. Removing repeated histories separately
  left 3,509 replies across 74 groups. It trailed `hybrid_h` by 2.15 points. Both
  comparisons required a positive difference.
- The token gate passed. The candidate used 648.1 mean tokens per package against
  658.4, below the allowed 10% increase. On the 51 replies requiring multiple
  chunks, `page` and `rrf_h` each recovered nine. The group means were 20.26% and
  30.26% across just 19 groups.

## Complete comparison

Engineers evaluating simpler alternatives can use this table to separate the benefit of
the second search from that of history. The [candidate](rank.py.txt) reorders only
the current query's first 20 lexical hits by adding reciprocal rank from a whole-page
SQLite search over recent user turns. Those 20 contained all required chunks for 2,436
replies. This 68.91% group-mean ceiling cleared the early stop rule. Reordering improved
on current-turn lexical search by 187 complete sets but could never supply a missing hit.

The [method definitions](protocol.md) use `_h` for the last three available user turns
including the current one. `page_c` uses the current utterance twice. The
[scorer](evaluate.py.txt) packs up to three whole chunks into 3,600 UTF-8 JSON bytes including citation fields.
**Complete** counts replies with all required evidence for every cited span. **Group**
is the primary rate. **Page** counts replies with any hit on the right page. Required
chunk recall, reciprocal rank of the first required chunk (MRR), binary nDCG and package
sizes are means over all replies.

| Method | Complete | Group | Page | Recall | MRR | nDCG@3 | Tokens | Bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hybrid_h` | 2,111 | 59.34% | 3,219 | 0.600 | 0.459 | 0.494 | 658.4 | 2286 |
| `page_h` | 2,066 | 58.15% | 3,078 | 0.588 | 0.459 | 0.490 | 690.9 | 2454 |
| `page` | 2,021 | 57.19% | 2,604 | 0.575 | 0.492 | 0.512 | 648.1 | 2247 |
| `rrf_h` | 2,033 | 57.13% | 3,188 | 0.578 | 0.438 | 0.473 | 635.4 | 2172 |
| `sql_page` | 2,001 | 56.61% | 2,585 | 0.569 | 0.482 | 0.503 | 632.3 | 2169 |
| `page_c` | 1,905 | 53.89% | 2,389 | 0.542 | 0.457 | 0.478 | 652.3 | 2263 |
| `hybrid` | 1,907 | 53.87% | 2,442 | 0.542 | 0.447 | 0.471 | 598.2 | 1996 |
| `lex_h` | 1,919 | 53.78% | 2,970 | 0.546 | 0.432 | 0.460 | 683.7 | 2412 |
| `chunk` | 1,901 | 53.65% | 2,476 | 0.541 | 0.452 | 0.473 | 657.8 | 2289 |
| `rrf` | 1,881 | 53.06% | 2,427 | 0.535 | 0.439 | 0.463 | 585.2 | 1931 |
| `lex` | 1,834 | 51.81% | 2,331 | 0.522 | 0.442 | 0.461 | 625.5 | 2132 |
| `sql_h` | 1,823 | 51.16% | 2,884 | 0.519 | 0.407 | 0.434 | 648.7 | 2243 |
| `sql` | 1,797 | 50.71% | 2,312 | 0.512 | 0.431 | 0.450 | 607.7 | 2047 |
| `dense_h` | 1,721 | 48.05% | 3,073 | 0.489 | 0.360 | 0.393 | 597.7 | 1988 |
| `dense` | 1,542 | 43.26% | 2,243 | 0.439 | 0.347 | 0.369 | 546.4 | 1742 |
| `source` | 6 | 0.16% | 50 | 0.002 | 0.001 | 0.001 | 650.0 | 2304 |
| `empty` | 0 | 0.00% | 0 | 0.000 | 0.000 | 0.000 | 2.0 | 2 |

## Costs and limits

Operators can estimate a replay from these measurements. Each run encoded 891 chunks in
56 batches and issued 7,076 single-query encodings. The 128-token encoder limit clipped
302 chunks and one query. Package token counts used the full JSON without special tokens.
The timings below give milliseconds at p50 / p95 / p99 for each separate component.

| Component | CPU 4 | CPU 9 |
| --- | ---: | ---: |
| Current lexical search | 2.950 / 5.554 / 7.478 | 2.734 / 6.058 / 8.072 |
| History page search | 1.041 / 3.135 / 4.584 | 1.019 / 3.214 / 4.923 |
| Candidate ordering only | 0.025 / 0.041 / 0.055 | 0.024 / 0.045 / 0.073 |
| Candidate packing | 0.007 / 0.022 / 0.033 | 0.006 / 0.026 / 0.058 |
| Query encoding, both inputs | 2.010 / 4.177 / 11.992 | 2.074 / 3.775 / 4.763 |
| Hybrid history search with vectors ready | 11.440 / 21.111 / 50.598 | 11.922 / 17.160 / 20.387 |

Building the additional page index took 6.07 and 6.49 ms. The complete runs took
408.75 s and 341.83 s, peaking at 274.8 and 274.5 MiB. Components share work in fixed
order. Their percentiles do not sum to request latency. Both runs used one host and
the same corpus. They establish no service speedup. The bootstrap conditions on this
document pool. Answer generation, authorization, multi-page reasoning and pretraining
overlap remain untested.

## Reproduce the decision

Reproducers can follow the [admission and licensing notes](admission.md) for Feng et al.'s
Doc2Dial v1.0.1 (CC BY 3.0). The experiment reformats public documents, assigns opaque
paths and excludes all page groups touching the validation split used in [#233][prior].
Only the new training-derived development group receives rankings in this replay.

From the clean [measured checkout][run] with LF line endings, use an isolated Windows
environment with Morgan's dependencies and the [pinned versions](protocol.md), including
psutil 7.2.2. Set `DOC2DIAL_ZIP` to the approved archive, `DOC2DIAL_PAGES` to the
[formatter][pages], `QASPER_RUN` to the [adapter][adapter] used in [#240][archive] and
`MINILM_MODEL` to a local copy of the [verified model][model] with `tokenizer.json`
and `onnx/model_quint8_avx2.onnx` placed beside it as `model.onnx`. Keep all text local.

Run [the driver](run.py.txt) in a fresh PowerShell session for each CPU. Use mask 16
for CPU 4 and 512 for CPU 9. The output directory must be outside the checkout.

```powershell
$ErrorActionPreference = 'Stop'
if ((git rev-parse HEAD) -ne '5df4272b599b0c3753cb94f238fcf5671ba64079') { throw 'Wrong revision' }
$work = Join-Path $env:TEMP ([guid]::NewGuid().ToString())
New-Item -ItemType Directory -Path $work | Out-Null
$env:PYTHONPATH = (Get-Location).Path
$env:XDG_CONFIG_HOME = Join-Path $work 'config'
$env:MORGAN_DATA_DIR = Join-Path $work 'data'
$env:PYTHONHASHSEED = '0'
$env:PYTHONUTF8 = '1'
$env:TOKENIZERS_PARALLELISM = 'false'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:OMP_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = '1'
$env:RAYON_NUM_THREADS = $env:NUMEXPR_NUM_THREADS = '1'
$proc = [System.Diagnostics.Process]::GetCurrentProcess()
$original = $proc.ProcessorAffinity
try {
    $proc.ProcessorAffinity = [IntPtr]16
    $driver = 'docs/measurements/2027-01-01-pooled-handbook/run.py.txt'
    $result = python -B -P $driver dev $env:DOC2DIAL_ZIP $env:DOC2DIAL_PAGES $env:QASPER_RUN $env:MINILM_MODEL
    if ($LASTEXITCODE) { throw 'Replay failed' }
    $file = Join-Path $work 'receipt.json'
    [IO.File]::WriteAllText($file, ($result + [char]10), [Text.UTF8Encoding]::new($false))
    $file
} finally {
    $proc.ProcessorAffinity = $original
}
```

Compare parsed objects after dropping only `cpu`, `peak_bytes`, `elapsed_ns` and
`timing_ns`. Every remaining field matched across operators, including input hashes,
ordered IDs and delivered payload digests. Expect `scores.passed` to be false.
An independent synthetic check on 55 replies in 19 groups matched all methods'
coverage and packing digests and the scorer's paired resampling.

[frozen]: https://github.com/lazarevtill/Morgan/blob/5c23079a985c5237817b3ae78f98af6b8aa87b53/docs/measurements/2027-01-01-pooled-handbook/protocol.md
[run]: https://github.com/lazarevtill/Morgan/tree/5df4272b599b0c3753cb94f238fcf5671ba64079
[pages]: https://github.com/lazarevtill/Morgan/blob/1f0ad614ad9d85967f1da1a2838e4be46debc92c/docs/measurements/2027-01-01-doc2dial/pages.py.txt
[adapter]: https://github.com/lazarevtill/Morgan/blob/913e22a81ed122ace52a4cd8c4dcb185942f2458/docs/measurements/2027-01-01-paper-evidence/run.py.txt
[model]: https://huggingface.co/sentence-transformers/paraphrase-MiniLM-L3-v2/tree/4ca70771034acceecb2e72475f72050fcdde4ddc
[prior]: https://github.com/lazarevtill/Morgan/pull/233
[archive]: https://github.com/lazarevtill/Morgan/pull/240
