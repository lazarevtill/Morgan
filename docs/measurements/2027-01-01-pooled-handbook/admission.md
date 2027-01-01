# Which handbook pages can enter a pooled Doc2Dial test?

Benchmark operators can use this screen to separate two page collections before retrieval.
[PR #233][previous] compared headings inside known validation pages. This study asks how
to find evidence when the caller also has to identify the page. The earlier validation
holdout remains unranked. The split and counts below were checked for feasibility before
freezing this reader. Neither panel has contributed any retrieval scores to the split.

## Inputs and reuse

Reproducers need an authorized local copy of the [Doc2Dial v1.0.1 archive][archive].
[Song Feng, Hui Wan, Chulaka Gunasekara, Siva Patel, Sachindra Joshi and Luis Lastras][paper]
created the dataset. [IBM's card][card] lists [CC BY 3.0][license]. We adapt page formatting,
assign synthetic paths and group documents. Keep all pages, dialogues, identifiers and
labels local. Publish aggregate counts and hashes only. The [reader](inputs.py.txt)
verifies SHA-256 and length before parsing each input in memory. It extracts no files.

| Input | Bytes | SHA-256 |
| --- | ---: | --- |
| ZIP | 6,221,970 | `94499fa5259f69018d2458cb948552e7a05f424711a95a562bb9e816a515dc23` |
| doc2dial_doc.json | 46,216,432 | `547ed8ee5bfd7babdadfb6246b1b3fc5fa107a4abdef972bc63c9b717000f56f` |
| doc2dial_dial_train.json | 29,657,809 | `c5e66816b28137ae4ba82e310cdc691b7608b123eda23f1f8f7021f3df8a4dff` |
| doc2dial_dial_validation.json | 5,746,065 | `9b4118e345af47451c84e8e27c1dba2844fcaafeacb059380b4ac8fbb9b62a16` |

## Partition and evidence

Reviewers can reconstruct the samples to check for overlap. Across all training and
validation pages, casefold title and body and collapse whitespace. Strip the trailing
`\s*#\d+$` part suffix from normalized titles. Join pages transitively on equal nonempty
titles or equal nonempty bodies. Remove every component touching validation. Of 415
training pages, 237 match validation keys directly and another 29 share a component.
Use only published training dialogues for the new experiment. Prior model exposure is unknown.

Hash UTF-8 `71321\0{domain}\0{doc_id}` using SHA-256 for each component's smallest page key.
The separators are NULs. Assign even final bits to development and odd to confirmation.
Use lexical page key order, paths `p000.md` onward in each panel and original dialogue
and turn order. Both panels contain 74 groups. Development has 74 pages and 3,538 eligible
replies. Confirmation has 75 pages and 3,454 eligible replies.

Reuse the [earlier formatter][formatter] and [span mapping][rules] unchanged before replacing
paths. Each required span needs every chunk covering its non-whitespace characters.
Count distinct span IDs per reply in first appearance order. Keep infeasible replies in
the denominator. A complete set must fit three chunks and 3,600 compact UTF-8 JSON bytes
including all citation fields. These paths and line numbers refer to in-memory fixtures.

Keep agent turns immediately following users. Count all other agent turns as omitted.
Form one query from the current user utterance and one by joining the last three available
user utterances including the current one with single spaces. Preserve verbatim wording.
Tag normalized current queries repeated among any validation user turns or the other
panel's eligible queries. Tag normalized tuples of up to three user turns repeated among
eligible replies in validation or the other panel. Keep both flags for sensitivity analyses.
Repeated wording alone changes no membership.

## Checks and reproduction

Engineers can verify the inputs without ranking. Stop for a changed file or page digest,
invalid source, blank query, missing or unmappable reference, or exceeded limit. Each
panel needs at least 50 contributing groups and 500 replies. Check 256 files, 64 KiB per
file, 4,096 chunks, single-chunk package fit, 4,000 query characters and 64 KiB per
compact JSON request with limit 20. These checks cover one in-memory handbook per panel.

Use the [baseline][base] with this reader, Python 3.12 and Morgan's dependencies. Supply
the ZIP and a trusted LF checkout of the formatter in that order. The reader checks the
formatter against SHA-256 `f077cbc528982f5635a77c8c4261b9ad6c5b4574cbdfd9c05b0d9f8f540356fc`
before loading it. The following PowerShell command assumes one pinned CPU.

```powershell
$env:PYTHONPATH = (Get-Location).Path
$env:PYTHONHASHSEED = '0'
$env:PYTHONUTF8 = '1'
python -B -P docs/measurements/2027-01-01-pooled-handbook/inputs.py.txt $env:DOC2DIAL_ZIP $env:DOC2DIAL_PAGES
```

`load(zip_path, pages_path, panel)` returns the report, a tuple of chunks, a list of
current and history query pairs, and aligned private labels. Omit the panel for the report
alone with empty collections. Request `dev` or `confirm` only when authorized by the study.
Give rankers just the chunks and one query pair. Labels hold group, path, per-span sets
of zero-based panel chunk indices and repeat flags. Digests use compact UTF-8 JSON with
sorted object keys, literal Unicode and sorted indices in each set. Membership hashes
cover ordered page key pairs. Check that `eligible` is true before ranking.

[previous]: https://github.com/lazarevtill/Morgan/pull/233
[archive]: https://raw.githubusercontent.com/doc2dial/doc2dial.github.io/30fa02bacefca711cc4503f118cc50365225e9b9/file/doc2dial_v1.0.1.zip
[paper]: https://aclanthology.org/2020.emnlp-main.652/
[card]: https://huggingface.co/datasets/IBM/doc2dial/blob/main/README.md
[license]: https://creativecommons.org/licenses/by/3.0/
[formatter]: https://github.com/lazarevtill/Morgan/blob/1f0ad614ad9d85967f1da1a2838e4be46debc92c/docs/measurements/2027-01-01-doc2dial/pages.py.txt
[rules]: https://github.com/lazarevtill/Morgan/blob/1f0ad614ad9d85967f1da1a2838e4be46debc92c/docs/measurements/2027-01-01-doc2dial/protocol.md
[base]: https://github.com/lazarevtill/Morgan/tree/d046439ec52519357627ae08ec51989b933b0056
