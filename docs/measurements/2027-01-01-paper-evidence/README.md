# Repeating question terms absent from a paper's title and abstract

Retrieval maintainers should **reject the weighted keyword request** on QASPER validation.
The caller repeated each content word missing from both fields. This found a complete evidence
set for 241 of 517 questions. Plain content words found 256 and both hybrid controls found 260.
The [1 January 2027 protocol](protocol.md) allowed only the weighted request to advance.
The test split stayed closed. No control is promoted and Morgan's runtime is unchanged.

## Decision against matched controls

Reviewers can check the stopping rule against the strongest control and the simplest ablation.
Morgan hybrid and standalone reciprocal rank fusion tied on complete sets and mean tokens.
The name tie-break selected `hybrid`. The candidate gained 42 sets and lost 61 against it,
a difference of **−3.68 percentage points**. Passing required +5 points, or 26 extra sets.
The paired 95% interval was **−7.62 to −1.76 points**, missing the positive lower bound.
The [scorer](evaluate.py.txt) resampled 181 papers with replacement 10,000 times using PCG64
seed 91073, retaining their questions and reselecting the best control in each draw.

Mean recall fell 4.06 points. Complete coverage fell 4.82 points where at least one reference
cited a single paragraph and rose 0.98 points where every reference required several paragraphs.
The recall and first group losses both exceeded the two-point limit. Mean delivered tokens
fell 6.52%, within the 10% growth limit.

Against plain content words, the candidate gained three sets and lost 18. Across all 653
questions the weighting changed 586 requests, 269 ranked lists and 248 delivered lists.
It recovered eight more complete sets than raw keyword search. All six keyword requests
matched standalone SQLite FTS5 in the top 20 for every question. Hybrid and standalone fusion
differed on seven ranked lists and delivered identical paragraph IDs in order on every query.

## Ranked results

Benchmark readers can compare the one candidate and 13 controls under one delivery budget.
The [ranker](rank.py.txt) supplied up to 20 hits per arm. Packing skipped paragraphs that
would overflow 4,096 bytes of compact UTF-8 JSON and delivered up to five whole paragraphs
with their numbers. Complete counts require all evidence from any one reference.
Each other quality metric takes its own best intact reference per question. The table ranks
by complete sets, then mean tokens and name. Single and multi count complete sets in each
group. Recall, mean reciprocal rank (MRR), nDCG and paragraph F1 use delivered evidence.
Tokens and bytes are mean package sizes across all 653 requests, including empty arrays.

| Method | Complete / 517 | Single / 415 | Multi / 102 | Recall | MRR | nDCG@5 | F1 | Tokens | Bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Morgan hybrid (`hybrid`) | 260 (50.29%) | 245 | 15 | 0.565 | 0.409 | 0.420 | 0.224 | 663.1 | 2969 |
| Body BM25 + cosine RRF (`rrf`) | 260 (50.29%) | 245 | 15 | 0.565 | 0.409 | 0.420 | 0.224 | 663.1 | 2969 |
| Content words (`content`) | 256 (49.52%) | 240 | 16 | 0.553 | 0.367 | 0.389 | 0.229 | 621.6 | 2771 |
| Repeat rare words (`rare`) | 255 (49.32%) | 239 | 16 | 0.550 | 0.368 | 0.389 | 0.227 | 620.8 | 2766 |
| **Repeat absent words** (`novel`) | 241 (46.62%) | 225 | 16 | 0.524 | 0.352 | 0.371 | 0.217 | 619.8 | 2756 |
| Remove title terms (`no_title`) | 237 (45.84%) | 222 | 15 | 0.517 | 0.352 | 0.368 | 0.219 | 594.3 | 2644 |
| Heading + body (1, 1) (`heading1`) | 235 (45.45%) | 219 | 16 | 0.507 | 0.350 | 0.366 | 0.203 | 669.6 | 2987 |
| Morgan raw keyword (`morgan`) | 233 (45.07%) | 218 | 15 | 0.503 | 0.344 | 0.360 | 0.201 | 671.7 | 2999 |
| Body BM25 (`sqlite`) | 233 (45.07%) | 218 | 15 | 0.503 | 0.344 | 0.360 | 0.201 | 671.7 | 2999 |
| Heading + body (2, 1) (`heading2`) | 230 (44.49%) | 214 | 16 | 0.498 | 0.349 | 0.363 | 0.200 | 669.0 | 2981 |
| Cosine (`dense`) | 228 (44.10%) | 212 | 16 | 0.501 | 0.369 | 0.375 | 0.202 | 607.3 | 2717 |
| Remove title and abstract terms (`subtract`) | 144 (27.85%) | 135 | 9 | 0.313 | 0.226 | 0.231 | 0.147 | 429.4 | 1898 |
| Source order (`source`) | 87 (16.83%) | 80 | 7 | 0.189 | 0.074 | 0.099 | 0.074 | 676.6 | 3095 |
| Empty (`empty`) | 0 (0.00%) | 0 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 2.0 | 2 |

## Who entered the comparison

Dataset reviewers can reconcile the [reader](inputs.py.txt) and [admission receipt](admission.json)
with the [independent reading](independent.json). The two readers agreed on ordered document
and reference hashes. Among 281 validation papers and 1,005 questions, the admission filter
excluded 94 entire papers with 352 questions. Three individual question failures fell within
that exclusion. The remaining 187 papers supplied 8,598 paragraphs and 653 questions. The
full split had 31 groups of generic questions spanning 97 rows across papers. No duplicate
paper bodies or complete title, abstract and question inputs crossed papers.

Of 1,764 original annotations, 1,281 mapped fully, including 45 cited negative answers.
The remainder comprised 163 unanswerable, 49 uncited, 94 figure-only, 118 mixed-figure,
51 unmatched and eight ambiguous annotations. The admitted set retained 825 mapped references,
including 167 repeated references. Thirty-three questions had both a mapped reference and an
unanswerable annotation. Each question counted once.

All 653 questions were ranked before joining labels. Quality covers the 517 with references on
181 papers. Only 507 had any reference that could fit. All ten infeasible cases stayed in the
denominator. The other 136 admitted questions lacked a mapped reference and count toward cost
only. Missing or visual evidence prevents interpreting them as abstention labels. The task
assumes a known paper in an isolated in-memory project. Answer quality, cross-paper search,
pretraining overlap and generalization beyond these filtered papers remain unmeasured.

## Local costs and timing limits

Operators can budget a repeat using the [CPU 4](dev-4.json) and [CPU 9](dev-9.json) receipts.
The local MiniLM encoder processed 624 batches of up to 16 paragraphs and 653 individual
questions per run. Its 128-token cap including special tokens truncated 2,622 of 8,598
paragraphs and zero questions. Package token counts use the same tokenizer on the full JSON
without special tokens, padding or truncation. These are volume estimates. No generative
model or external inference service ran.

| Per run | CPU 4 | CPU 9 |
| --- | ---: | ---: |
| Elapsed including evaluation (s) | 83.46 | 90.94 |
| Peak process working set (MiB) | 275.5 | 269.0 |
| Paragraph / question encoding (s) | 50.67 / 1.10 | 54.83 / 1.11 |
| Gate ingestion / both standalone FTS indexes (s) | 7.08 / 0.34 | 8.09 / 0.38 |
| Candidate search p50 / p95 / p99 (ms) | 1.73 / 3.70 / 4.93 | 2.08 / 4.69 / 5.64 |

Ingestion used open connections and precomputed vectors. Search timers excluded encoding,
shared query rendering, SQL parity checks and packing. The standalone fusion timer measured
only the merge of two reusable top-40 lists. Sequential arms shared inputs and ran in fixed
order on one host. These observations cannot establish a speed advantage.

## Reproduce the development run

Reproducers can verify the decision against the two [archived receipts][receipts].
Review [data access and licensing](admission.md) and the [Windows environment](protocol.md)
first. Use locally approved copies of the validation Parquet and model files. Keep text
and inputs private. Set `QASPER_VALIDATION` to the file and `MINILM_MODEL` to the model
directory. Install the project dependencies, `psutil` and the pinned benchmark packages in
an isolated environment. The reader and [driver](run.py.txt) verify the files before use.

The [frozen protocol][frozen] linked to the wrong MiniLM repository. The [publisher's
metadata][metadata] for the recorded revision identifies [paraphrase-MiniLM-L3-v2][model].
The ONNX SHA-256 and the tokenizer Git blob ID matched the local files. Both file
hashes in the [driver](run.py.txt) agree with the [earlier configuration][identity].
Only the repository link has been corrected in this copy of the protocol.
Place `onnx/model_quint8_avx2.onnx` as `model.onnx` beside `tokenizer.json`.

Start a fresh PowerShell session at the root of the clean [measured checkout][revision] with
LF files. Set the affinity mask to 16 for CPU 4 or 512 for CPU 9. Use a private temporary
directory outside the checkout. The driver reads local files only.

```powershell
$ErrorActionPreference = 'Stop'
if ((git rev-parse HEAD) -ne '913e22a81ed122ace52a4cd8c4dcb185942f2458') { throw 'Wrong checkout' }
$work = Join-Path $env:TEMP ([guid]::NewGuid().ToString())
New-Item -ItemType Directory -Path $work | Out-Null
$env:MORGAN_DATA_DIR = Join-Path $work 'data'
$env:XDG_CONFIG_HOME = Join-Path $work 'config'
$env:PYTHONPATH = (Get-Location).Path
$env:PYTHONHASHSEED = '0'
$env:PYTHONUTF8 = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:RAYON_NUM_THREADS = '1'
$env:TOKENIZERS_PARALLELISM = 'false'
$driver = 'docs/measurements/2027-01-01-paper-evidence/run.py.txt'
$process = [System.Diagnostics.Process]::GetCurrentProcess()
$original = $process.ProcessorAffinity
try {
    $process.ProcessorAffinity = [IntPtr]16
    $receipt = python -B -P $driver $env:QASPER_VALIDATION $env:MINILM_MODEL
    if ($LASTEXITCODE -ne 0) { throw 'Measurement failed' }
    $receipt | Set-Content -Encoding ascii -LiteralPath (Join-Path $work 'receipt.json')
    $work
} finally {
    $process.ProcessorAffinity = $original
}
```

Both operators matched on `revision`, `hashes`, `environment`, `counts` and all of `scores`,
including the ordered and delivered ID digests. Compare these fields and expect
`scores.passed` to be false. Timing and peak memory vary. A separate SQLite implementation
also reproduced the core lexical comparisons. The independent reader receipt records input
verification only. The two development runs share one sample.

[revision]: https://github.com/lazarevtill/Morgan/tree/913e22a81ed122ace52a4cd8c4dcb185942f2458
[receipts]: https://github.com/lazarevtill/Morgan/tree/3cc9bca7e10c16da5fd94c8285ce4c2e0b5fde48/docs/measurements/2027-01-01-paper-evidence
[identity]: ../2026-12-22-handbook-retrieval-tuning.json
[model]: https://huggingface.co/sentence-transformers/paraphrase-MiniLM-L3-v2/tree/4ca70771034acceecb2e72475f72050fcdde4ddc
[frozen]: https://github.com/lazarevtill/Morgan/blob/913e22a81ed122ace52a4cd8c4dcb185942f2458/docs/measurements/2027-01-01-paper-evidence/protocol.md
[metadata]: https://huggingface.co/api/models/sentence-transformers/paraphrase-MiniLM-L3-v2/revision/4ca70771034acceecb2e72475f72050fcdde4ddc?blobs=true
