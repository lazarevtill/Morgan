# The 2Wiki sample fell 44 questions short

Retrieval maintainers should **defer the second keyword lookup experiment**. The
[frozen design](cohort.md) required 96 projects of 16 questions each. The screen filled
1,492 of 1,536 slots before exhausting the input. Neither panel was ranked. The
result leaves the effect of a second lookup on evidence recovery and cost unknown.

## Where the questions went

Reviewers can audit every row of the 2WikiMultihopQA development file in the
[screen receipt](screen.json). The exclusion column counts questions failing the
input checks. A conflict means a different project already held a matching source
key. The screen kept each question's ten passages together, including distractors.

| Type | Input | Excluded | Conflict | Development | Confirmation | Unused |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Inference | 1,549 | 15 | 1,389 | 49 | 96 | 0 |
| Bridge comparison | 2,751 | 112 | 2,414 | 74 | 151 | 0 |
| Comparison | 3,040 | 89 | 2,192 | 251 | 508 | 0 |
| Compositional | 5,236 | 133 | 4,740 | 127 | 236 | 0 |
| All | 12,576 | 349 | 10,735 | 501 | 991 | 0 |

All 349 exclusions had an inadmissible passage. Eight also failed the question screen.
No normalized question matched the protected lists from the five earlier workloads.
The check cannot rule out paraphrases, aliases, overlap with other studies or exposure
during model training. Of 12,227 eligible rows, 10,735 conflicted on a normalized title.
Of those, 10,734 also conflicted on a normalized body. These counts overlap.

## Why the comparison stopped

Benchmark designers can use the project counts to distinguish source diversity from
question capacity. All projects cleared the minimum of 80 distinct passages, and the
selected projects shared no normalized questions, titles or bodies. Only 52 projects
filled all 16 slots. Each of the other 44 had 15 questions.

| Panel | Questions | Full projects | Distinct passages | Repeat passages removed | Range per project |
| --- | ---: | ---: | ---: | ---: | ---: |
| Development | 501/512 | 21/32 | 4,879 | 131 | 127–160 |
| Confirmation | 991/1,024 | 31/64 | 9,730 | 180 | 134–160 |

The first unfilled slot was project 61 in zero-based round 15. This is a limit of the
registered selection order. It does not prove that every allocation would fail.
Changing the seed or dropping distractors would change the experiment.

## Independent check

Reproducers can compare the [CPU 9 reconstruction](independent.json) with the CPU 4
screen on the same host. Both reached the same stopping slot, type counts and decision.
The ordered membership digests matched in both panels. For each panel, hash the compact
UTF-8 JSON array of `[project_number, ordered_question_ids]` pairs in project number order.
The CPU 4 operator observed 12.47 seconds and a peak working set of 324,947,968 bytes.
The selection receipts do not record timing or memory.

| Panel | SHA-256 from both implementations |
| --- | --- |
| Development | `cfbd96218d1a070b5f3c2b27e3d266bbc02e808494a33223d021e904723a8eb6` |
| Confirmation | `aed58444e0b57505db563e605c10a6d5ce7d6b36695ffad4a15385c4b1be43fa` |

## Reproduce the screen

Engineers can rerun the [frozen driver][driver] to verify the full receipt. Use Windows
x64 with Python 3.12.10, [development dependencies](../../../CONTRIBUTING.md) and
PyArrow 24.0.0. Follow the [input terms](cohort.md#inputs-and-rights) and
[earlier study credits](cohort.md#protect-earlier-tasks). Save the six files as
[dev.parquet][wiki], [hotpot-256.json][hot], [quac-v02.json][quac],
[doc2dial_v1.0.1.zip][dial], [musique_ans_v1.0_dev.jsonl][musique] and [squad-dev.json][squad].
Set `WIKI_INPUTS` to their folder. Run PowerShell from this repository's root.
The screen checks each file's size and hash before parsing it.

```powershell
$d = 'docs/measurements/2027-01-01-pooled-questions'
$files = 'dev.parquet','hotpot-256.json','quac-v02.json','doc2dial_v1.0.1.zip',
         'musique_ans_v1.0_dev.jsonl','squad-dev.json'
$paths = $files | ForEach-Object { Join-Path $env:WIKI_INPUTS $_ }
$env:PYTHONPATH = (Get-Location).Path
$env:PYTHONHASHSEED = '0'
$env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OMP_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$actual = python -B -P "$d/cohort.py.txt" @paths
if ($LASTEXITCODE -or $actual -cne (Get-Content "$d/screen.json")) { throw 'Screen changed' }
```

[driver]: https://github.com/lazarevtill/Morgan/blob/3e2471fd6f73fbb2d91d90ed190ce42927f392de/docs/measurements/2027-01-01-pooled-questions/cohort.py.txt
[wiki]: https://huggingface.co/datasets/xanhho/2WikiMultihopQA/resolve/612bc5039a457880d9e7d84c3b0a4cf154b70e4f/dev.parquet
[hot]: https://huggingface.co/datasets/ragrawal36/relay-lm-eval-multihop/resolve/2138c3c77358cc03aba93fc70dca5024d2ba4f23/cohorts/hotpotqa_heldout256.json
[quac]: https://s3.amazonaws.com/my89public/quac/val_v0.2.json
[dial]: https://raw.githubusercontent.com/doc2dial/doc2dial.github.io/30fa02bacefca711cc4503f118cc50365225e9b9/file/doc2dial_v1.0.1.zip
[musique]: https://huggingface.co/datasets/dgslibisey/MuSiQue/resolve/763b65f844118a148e92bb88e7de5cb191b4c5dc/musique_ans_v1.0_dev.jsonl
[squad]: https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json
