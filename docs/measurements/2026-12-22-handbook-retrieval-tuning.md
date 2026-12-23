# Team Handbook ranking: dev-selected settings on English and Russian corpora (22 December 2026)

**Implementation basis:** Morgan `8b118808c2a9438c545020a4db8989166eed2e69` plus the offline
runner [`examples/benchmarks/handbook_tuning.py`](../../examples/benchmarks/handbook_tuning.py)
added with this record. The runner reuses the
[full-corpus evaluator](2026-12-team-handbook-full-corpora.md): the same 1,200-character texts,
BM25 terms, exact-identifier rule, reciprocal rank fusion order, ONNX runtime and metrics. It
adds BM25 `k1`/`b`, the RRF constant `k`, a lexical weight, the cosine floor, model prefixes,
dev labels and Russian data. "Baseline" below means the values at that revision: `k1=1.2`,
`b=0.75`, RRF `k=60`, equal lexical and dense weight, cosine > 0.2, 512-chunk cap. Morgan's
handbook ranking now uses RRF `k=10` with the other values unchanged; the dev result below is
the basis for that choice. The runner does not change service code. Company data is not used.

## Reproduction on a different CPU

The published full-corpus run was repeated with the exact script, archives and model files
(all SHA-256 checked). BM25 is bit-identical. Hybrid differs by at most 0.0020 nDCG@10.

| Dataset | Ranking | Hit@1 | Hit@10 | nDCG@10 | Recall@10 |
| --- | --- | ---: | ---: | ---: | ---: |
| ArguAna | BM25 + exact ID | 22.33% / 22.33% | 71.05% / 71.05% | 0.4474 / 0.4474 | 71.05% / 71.05% |
| ArguAna | Hybrid: MiniLM-L3 | 23.97% / 23.83% | 77.45% / 77.45% | 0.4851 / 0.4845 | 77.45% / 77.45% |
| ArguAna | Hybrid: multilingual MiniLM-L12 | 27.03% / 26.88% | 80.80% / 80.87% | 0.5193 / 0.5179 | 80.80% / 80.87% |
| FiQA | BM25 + exact ID | 20.52% / 20.52% | 46.14% / 46.14% | 0.2206 / 0.2206 | 27.80% / 27.80% |
| FiQA | Hybrid: MiniLM-L3 | 20.99% / 20.99% | 50.77% / 50.93% | 0.2406 / 0.2409 | 31.05% / 31.10% |
| FiQA | Hybrid: multilingual MiniLM-L12 | 24.69% / 24.85% | 52.47% / 51.85% | 0.2611 / 0.2592 | 32.61% / 32.42% |

Cells are published / this host. On this host the vectors are bit-identical with 1, 2 or 8
ONNX threads, and the new runner returns the same top 10 as the published runner for every
query (it checks this on each run). Disabling ONNX graph optimizations, which changes only
the float kernels, moves every vector slightly (median cosine 0.99987) and moves ArguAna hybrid
nDCG@10 by -0.0001 (MiniLM-L3) and +0.0012 (multilingual MiniLM-L12). The published host
(AMD EPYC 9V45) had AVX-512; this one, an Intel Core Ultra 7 255H under WSL2 Ubuntu 24.04 with
16 logical CPUs and 15 GB RAM, has AVX2 and AVX-VNNI only. Float differences ahead of int8
dynamic quantization are therefore the likely cause; this was not confirmed on the original
host. Treat hybrid differences below about 0.003 nDCG@10 as noise.

## Data and models

| Data | Documents | Dev queries | Test queries | Source and licence |
| --- | ---: | ---: | ---: | --- |
| FiQA | 57,638 | 500 | 648 | BEIR archive (as before); CC BY-SA 4.0 |
| ArguAna | 8,674 | none | 1,406 | BEIR archive (as before); CC BY-SA 4.0 |
| RuBQ | 56,826 | 444 | 1,692 | [ai-forever/rubq-retrieval](https://huggingface.co/datasets/ai-forever/rubq-retrieval/tree/89e8d7cb46365ab58f0e88086e8d198589ef4c80) corpus and MTEB test labels; dev questions and labels from [RuBQ 2.0](https://github.com/vladislavneon/RuBQ/tree/fade3eae6a4807c35b19cfce20dfa805fc8c0cdf/RuBQ_2.0); CC BY-SA 4.0 |
| RuBQ EN→RU | 56,826 | not used | 1,692 | The English translations RuBQ 2.0 ships for the same test questions |

The MTEB RuBQ test labels are RuBQ 2.0's `with_answer` paragraphs (identical for 1,689 of
1,692 questions), so the RuBQ 2.0 dev split uses the same rule: 444 of its 580 questions have
such a paragraph. RuBQ question and paragraph IDs are separate number spaces, so the BEIR
same-ID mask is not applied there. File checksums are in the [JSON record](2026-12-22-handbook-retrieval-tuning.json).

| Variant | Model (revision) | ONNX file | Licence | Text sent |
| --- | --- | --- | --- | --- |
| `l3` | [paraphrase-MiniLM-L3-v2](https://huggingface.co/sentence-transformers/paraphrase-MiniLM-L3-v2/tree/4ca70771034acceecb2e72475f72050fcdde4ddc) | `model_quint8_avx2.onnx` | Apache-2.0 | as is |
| `l12` | [paraphrase-multilingual-MiniLM-L12-v2](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/tree/e8f8c211226b894fcb81acc59f3b34ba3efd5f42) | `model_quint8_avx2.onnx` | Apache-2.0 | as is |
| `e5s-raw` | [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small/tree/614241f622f53c4eeff9890bdc4f31cfecc418b3) | `model_qint8_avx512_vnni.onnx` | MIT | as is |
| `e5s-asym` | same | same | MIT | "query: " before queries, "passage: " before chunks |
| `bekko` | [bekko-embedding-v1-a8m](https://huggingface.co/hotchpotch/bekko-embedding-v1-a8m/tree/c721113d59a1d91b447450324f51c4b3332c924a) | `model.onnx` | MIT | as is |

All use 128 tokens, attention-mask mean pooling and two ONNX threads. Morgan sends the same
unprefixed text for chunks and queries, so `l3`, `l12`, `e5s-raw` and `bekko` match the
service; `e5s-asym` would need Morgan to prefix query and chunk embeddings differently. The
bekko card asks for no prefixes; its default `onnx/model.onnx` stores only the token-embedding
table as int8 and keeps the transformer layers float32. The card recommends OpenVINO over ONNX
Runtime on CPUs; only ONNX Runtime was measured here. Upstream publishes no AVX2 int8 file for multilingual-e5-small;
its AVX-512 VNNI file ran here with AVX-VNNI, and CPUs without VNNI were not tested. Against
float32 on 1,200 FiQA and RuBQ texts, the int8 vectors had median cosine 0.994 (`l12`) and
0.996 (`e5s`).

Stopped, not completed: paraphrase-multilingual-mpnet-base-v2, multilingual-e5-small with
"query: " on both sides, and multilingual-e5-base. Their dev sweeps were stopped to limit compute
and memory on the shared host; they have no dev or test result here.

## Selection protocol

Written down before any non-default test run:

- Grid per model: `k1` {0.9, 1.2, 1.5} × `b` {0.5, 0.75, 0.9} × RRF `k` {10, 20, 40, 60, 100}
  × lexical weight {0, 0.5, 0.75, 1, 1.5, 2} (dense weight 1) × cosine floor {0, 0.1, …, 0.8}.
  A lexical weight of 0 ranks by cosine alone; exact identifiers still come first.
- Objective: mean nDCG@10 over FiQA dev and RuBQ dev. Ties go to the configuration with the
  fewest changes from the baseline.
- Each variant is scored on test at the baseline and at its dev pick. When the pick ignores
  BM25 (weight 0), the best dev configuration with a lexical weight above 0 is scored too, as a
  labelled sensitivity row.
- ArguAna has no dev split and stays a held-out corpus. RuBQ EN→RU was added after selection
  started and is reported only, never used to select.

Deviations, recorded as they happened:

- `l12` picked `k=10`, the lowest grid value, so `k` {1, 2, 5} was added on dev for any pick at
  10. It did not change the `l12` pick. The e5 sensitivity rows also sit at `k=10` and at 0.5,
  the smallest non-zero lexical weight, and were not extended.
- `bekko` was added after the other dev results were known. The same grid and rule picked
  cosine-only ranking. Its test configurations (baseline; `k=10`; `k=10` with lexical weight
  0.5, all at `k1=1.2`, `b=0.75`, floor 0.2) were chosen from dev by the team lead instead of
  that pick, because the e5 cosine-only picks had lost on the held-out ArguAna.
- The `k=10` rows for the other four variants are post-hoc test runs by the team lead; see
  [below](#post-hoc-runs-by-the-team-lead-not-pre-registered).

## Results

Dev selection (nDCG@10). The objective is the mean of the two dev columns; the baseline's
objective is in brackets.

| Variant | Dev pick: `k1`, `b`, RRF `k`, lexical weight, floor | FiQA dev | RuBQ dev | Objective (baseline) |
| --- | --- | ---: | ---: | ---: |
| `bm25` | 0.9, 0.5, —, —, lexical only | 0.2324 | 0.3021 | 0.2672 (0.2568) |
| `l3` | 1.2, 0.5, 20, 2, 0.4 | 0.2695 | 0.2979 | 0.2837 (0.2210) |
| `l12` | 0.9, 0.5, 10, 1, 0.3 | 0.2857 | 0.3956 | 0.3407 (0.3212) |
| `e5s-raw` | 1.2, 0.75, 60, 0, 0.2 | 0.3033 | 0.6414 | 0.4724 (0.3755) |
| `e5s-raw`, best with lexical weight > 0 | 0.9, 0.5, 10, 0.5, 0.2 | 0.3252 | 0.5981 | 0.4616 |
| `e5s-asym` | 1.2, 0.75, 60, 0, 0.2 | 0.3065 | 0.6735 | 0.4900 (0.3841) |
| `e5s-asym`, best with lexical weight > 0 | 1.5, 0.5, 10, 0.5, 0.2 | 0.3322 | 0.6094 | 0.4708 |
| `bekko` | 1.2, 0.75, 60, 0, 0.2 | 0.3177 | 0.5942 | 0.4559 (0.3622) |
| `bekko`, best with lexical weight > 0 | 0.9, 0.75, 10, 0.5, 0.4 | 0.3274 | 0.5536 | 0.4405 |

Across the whole e5 grid with a lexical weight above 0, floors from 0 to 0.4 give identical dev
nDCG@10 (0.8 changes it by at most 0.018): e5 cosines sit so high that a 0.2 floor removes
nothing that matters. For `l12`, floors from 0 to 0.4 differ by at most 0.004.

RRF `k` alone, everything else at the baseline (dev nDCG@10, FiQA / RuBQ / objective):

| Variant | `k=60` | `k=20` | `k=10` |
| --- | ---: | ---: | ---: |
| `l3` | 0.2596 / 0.1825 / 0.2210 | 0.2660 / 0.2033 / 0.2347 | 0.2631 / 0.2100 / 0.2366 |
| `l12` | 0.2700 / 0.3724 / 0.3212 | 0.2777 / 0.3916 / 0.3346 | 0.2825 / 0.3867 / 0.3346 |
| `e5s-raw` | 0.3048 / 0.4462 / 0.3755 | 0.3155 / 0.4939 / 0.4047 | 0.3148 / 0.5238 / 0.4193 |
| `e5s-asym` | 0.3126 / 0.4557 / 0.3841 | 0.3230 / 0.5032 / 0.4131 | 0.3239 / 0.5350 / 0.4295 |
| `bekko` | 0.2959 / 0.4284 / 0.3622 | 0.3090 / 0.4695 / 0.3892 | 0.3140 / 0.4955 / 0.4048 |

`k=10` raises the dev objective for every variant, which makes it the one model-independent
change in this grid.

nDCG@10 on test for the pre-registered configurations, each scored once:

| Variant | Configuration | FiQA | ArguAna | RuBQ | RuBQ EN→RU |
| --- | --- | ---: | ---: | ---: | ---: |
| `bm25` | baseline | 0.2206 | 0.4474 | 0.2757 | 0.0605 |
| `bm25` | dev pick | 0.2245 | 0.4070 | 0.2895 | 0.0618 |
| `l3` | baseline | 0.2409 | 0.4845 | 0.1748 | 0.1053 |
| `l3` | dev pick | 0.2522 | 0.4690 | 0.2853 | 0.0817 |
| `l12` | baseline | 0.2592 | 0.5179 | 0.3619 | 0.2623 |
| `l12` | dev pick | 0.2700 | 0.5093 | 0.3777 | 0.2840 |
| `e5s-raw` | baseline | 0.3076 | 0.5289 | 0.4397 | 0.2417 |
| `e5s-raw` | dev pick (cosine only) | 0.2956 | 0.5037 | 0.6409 | 0.4492 |
| `e5s-raw` | dev best, lexical weight 0.5 | 0.3214 | 0.5261 | 0.5849 | 0.4436 |
| `e5s-asym` | baseline | 0.3201 | 0.5293 | 0.4442 | 0.2530 |
| `e5s-asym` | dev pick (cosine only) | 0.3078 | 0.4779 | 0.6626 | 0.4963 |
| `e5s-asym` | dev best, lexical weight 0.5 | 0.3279 | 0.5187 | 0.5962 | 0.4800 |

Hit@1, Hit@3, Hit@10, Recall@10 and MRR@10 for every row are in the JSON record.

- The pre-registered rule picked cosine-only ranking for both e5 variants. Their
  lexical-weight-0.5 rows are sensitivity rows, not selections.
- `e5s-raw` embeds the text Morgan sends today. Its lexical-weight-0.5 row (RRF `k=10`,
  `k1=0.9`, `b=0.5`) scores above the `l12` dev pick on all four test sets: +0.051 FiQA,
  +0.017 ArguAna, +0.207 RuBQ and +0.160 RuBQ EN→RU. That configuration still needs code
  changes: `k1`, `b` and the equal lexical and dense weights are literals in `team_handbook.py`.
- At identical settings, the prefixes the e5 card asks for change nDCG@10 by +0.000 to +0.013
  at the baseline, and by -0.026 (ArguAna) to +0.047 (RuBQ EN→RU) with cosine only.
- Ranking by cosine alone wins RuBQ by 0.05 to 0.07 but loses FiQA by 0.02 to 0.03 and ArguAna by
  0.02 to 0.04 against the lexical-weight-0.5 rows. The dev objective picked it because RuBQ
  differences are larger. It also drops BM25-only matches.
- On the held-out ArguAna, whose queries are whole arguments, every dev pick scores below its
  baseline: BM25 by 0.040, `l3` by 0.016, `l12` by 0.009, and the cosine-only e5 picks
  by 0.025 (`e5s-raw`) and 0.051 (`e5s-asym`). The BM25, `l3` and `l12` picks all use `b=0.5`.
- The English-only `l3` lowers RuBQ below BM25 at the baseline (0.1748 against 0.2757).

### Post-hoc runs by the team lead (not pre-registered)

After the runs above, the team lead scored `k=10` at equal weights (`k1=1.2`, `b=0.75`, floor
0.2) for the four variants, and `bekko` at the baseline, at `k=10`, and at `k=10` with lexical
weight 0.5. These test sets had already been scored at other configurations before `k=10`
alone was chosen, so these rows are supporting evidence, not a clean holdout. The dev result
above is the basis for the `k=10` choice.

| Variant | Configuration | FiQA | ArguAna | RuBQ | RuBQ EN→RU |
| --- | --- | ---: | ---: | ---: | ---: |
| `l3` | `k=10` | 0.2472 | 0.4866 | 0.2132 | 0.1103 |
| `l12` | `k=10` | 0.2679 | 0.5280 | 0.3708 | 0.2744 |
| `e5s-raw` | `k=10` | 0.3155 | 0.5419 | 0.5082 | 0.3091 |
| `e5s-asym` | `k=10` | 0.3209 | 0.5382 | 0.5206 | 0.3386 |
| `bekko` | baseline | 0.2841 | 0.5369 | 0.4231 | 0.4082 |
| `bekko` | `k=10` | 0.3037 | 0.5443 | 0.4830 | 0.4560 |
| `bekko` | `k=10`, lexical weight 0.5 | 0.3116 | 0.5507 | 0.5454 | 0.5601 |

`k=10` scores above the `k=60` baseline on nDCG@10 for all five variants on all four sets;
ArguAna rises by 0.002 to 0.013. `bekko` at `k=10` with lexical weight 0.5 has the highest
ArguAna and RuBQ EN→RU scores in this record; lexical weighting is not a service parameter.
RuBQ and RuBQ EN→RU are in-domain for `bekko`, as for the e5 variants: both were trained on
Russian Wikipedia pairs (see [Limits](#limits)).

### Optional reranker (post-hoc, team lead)

The team lead also tested a local cross-encoder,
[mmarco-mMiniLMv2-L12-H384-v1](https://huggingface.co/SugoLabs/mmarco-mMiniLMv2-L12-H384-v1/tree/6772eee1ea62dc82e1fcaaf3ed90c269fdcb1fcf)
(`onnx/model_quantized.onnx`, SHA-256
`6e57207c62deb625b5751a376f32ac66109281b0d199a2aec09f2671e066acf5`, Apache-2.0). It reordered
the top 20 of `bekko` at `k=10` with equal weights for 200 random test queries per set
(seed 0). Query and passage pairs were cut at 256 tokens (ArguAna 512). The script that
produced these numbers is not in the repository, and they were not rerun for this record.

| Test set | nDCG@10 without | nDCG@10 with | Difference, 95% bootstrap CI |
| --- | ---: | ---: | --- |
| RuBQ | 0.4508 | 0.6081 | +0.117 to +0.199 |
| FiQA | 0.3062 | 0.3460 | +0.013 to +0.067 |
| RuBQ EN→RU | 0.4614 | 0.5895 | +0.088 to +0.167 |
| ArguAna | 0.5609 | 0.3908 | -0.227 to -0.115 |

The service skips reranking for queries longer than 300 characters. That guard was added
after the ArguAna result and is not separately validated. After whitespace normalization,
FiQA, RuBQ and RuBQ EN→RU test queries are at most 167 characters; 99.9% of ArguAna's are
longer than 300.

## Embedding time

Morgan embeds handbook chunks 16 per request. Each request may take up to 4 s within a 4 s
retry budget, and a recall waits at most 4 s for the semantic path. An index build that a
recall starts continues in the background after that recall returns; searches meanwhile, and
for 5 s after a failed build, use BM25 only.

The latency pass ran alone on the host (one-minute load average 0.2 to 1.4), with two ONNX
threads and the 128-token cap. Queries are 200 FiQA (EN) and 200 RuBQ (RU) dev questions, one
at a time. Chunks are the first 512 documents of each corpus, at most 1,200 characters like
handbook chunks, sent 16 per request. Times are local ONNX Runtime calls without HTTP.

| Model | Query median (EN / RU) | Query p95 (EN / RU) | 16-chunk request median (EN / RU) | Request p95 (EN / RU) | Slowest request | 512 chunks (EN / RU) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `l12` | 4.2 / 3.7 ms | 5.9 / 5.3 ms | 0.22 / 0.21 s | 0.32 / 0.23 s | 0.41 s | 7.2 / 6.5 s |
| `e5s-raw` | 4.9 / 3.8 ms | 8.2 / 5.9 ms | 0.24 / 0.24 s | 0.41 / 0.30 s | 0.56 s | 8.7 / 8.0 s |
| `bekko` | 2.8 / 2.8 ms | 4.2 / 4.1 ms | 0.20 / 0.19 s | 0.22 / 0.36 s | 0.40 s | 6.3 / 6.7 s |

Every 16-chunk request finished in under 0.6 s, well inside the 4 s limit. A cold 512-chunk
index took 6 to 9 s, so it completes in the background after the recall that starts it. An
embedding endpoint without the 128-token cap embeds more of each chunk and takes longer.

## Russian text in the BM25 path

`team_handbook._terms` uses Unicode word characters and `casefold`, so Cyrillic is tokenized
and case-folded correctly. It does no morphological normalization: `написал` and `написан`,
or `ёлка` and `елка`, share no term. The identifier pattern is ASCII-only, so a key such as
`ПРОЕКТ-12` is ordinary words rather than an exact lookup. As a dev-only diagnostic (not a
service change), Russian Snowball stems plus `ё`→`е` raised RuBQ dev BM25 nDCG@10 from 0.2842
to 0.3588 at the baseline and Hit@10 from 53.4% to 66.0%.

## Limits

- Offline ranking only. The service accepts at most 4,096 sections; RRF `k` and the cosine
  floor interact with corpus size, so these results are evidence for a default, not a proof.
- Selection weighs English and Russian equally. Dev picks that drop BM25 win on RuBQ and lose
  on FiQA and ArguAna. multilingual-e5 was fine-tuned on Mr. TyDi and MIRACL training sets
  (Russian Wikipedia among them) and pre-trained on Wikipedia, Stack Exchange and Reddit pairs,
  per its model card; RuBQ is Russian Wikipedia and FiQA is Stack Exchange and Reddit. Bekko's
  current dataset cards
  ([pre-training](https://huggingface.co/datasets/hotchpotch/bekko-embedding-v1-unsupervised/tree/4db86946dc042f8f97b675bbdbe281287c254138),
  [hard negatives](https://huggingface.co/datasets/hotchpotch/bekko-embedding-v1-hard-negatives/tree/58e9bfcf71806030198ae462a3282def3e7ea7c2))
  list Russian Wikipedia query-paragraph and paragraph pairs, MIRACL, and Stack Exchange and
  Reddit pairs. FiQA, ArguAna and RuBQ are not listed on the dataset cards. Overlap with the
  test sets themselves was not assessed for any model.
- RuBQ EN→RU measures English questions against Russian text. Users asking in Russian about
  English text is the opposite direction and is not covered by public data here.
- Dev and test runs shared the host with other benchmark jobs; the latency pass ran alone.
  None of the timings is serving latency.
- `bge-m3` (MIT) was not run: a 24-layer model was not feasible on these corpora on this CPU.
  `rubert-tiny2`, `USER-bge-m3` and `ru-en-RoSBERTa` publish no ONNX file; RiaNews shows no
  licence on its card; MIRACL-ru has a 9.5M-passage corpus.

## Reproduce

Python 3.12.12 here (CI uses 3.12.16), `onnxruntime==1.23.2`, `tokenizers==0.22.1`,
`numpy==2.5.5`. Download the files named above at the pinned revisions; put the five RuBQ files
(`corpus.jsonl.zip`, `queries.jsonl`, `test.jsonl`, `RuBQ_2.0_dev.json`, `RuBQ_2.0_test.json`)
in one directory. Each `run` verifies the data checksums and records the model digest.

```sh
GRID="--k1 0.9 1.2 1.5 --b 0.5 0.75 0.9 --rrf-k 10 20 40 60 100 \
  --lexical-weight 0 0.5 0.75 1 1.5 2 --floor 0 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8"
OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false python examples/benchmarks/handbook_tuning.py \
  run fiqa /path/to/fiqa.zip --split dev --model-dir /path/to/me5-small --name e5s-asym \
  --query-prefix "query: " --doc-prefix "passage: " --cache /path/to/cache $GRID
python examples/benchmarks/handbook_tuning.py run rubq-en /path/to/rubq --split test \
  --model-dir /path/to/me5-small --name e5s-asym --query-prefix "query: " \
  --doc-prefix "passage: " --cache /path/to/cache --k1 1.2 --b 0.75 --rrf-k 10 \
  --lexical-weight 1 --floor 0.2
python examples/benchmarks/handbook_tuning.py latency fiqa /path/to/fiqa.zip --split dev \
  --model-dir /path/to/bekko --name bekko
```

`--name` keys the vector cache, so give each prefix variant its own name. Omit `--model-dir`
for BM25 only.
