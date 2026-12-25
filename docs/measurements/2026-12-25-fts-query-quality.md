# Lexical recall with long and multilingual queries

**Summary.** Keep the existing quoted OR compiler. Repeated tokens and ordinary
English words can influence rank, especially when a question is buried inside
unrelated instructions. The candidate compilers below trade relevance for
latency on some inputs. The supported caller contract is a focused retrieval
question with names and identifiers preserved, not a complete agent prompt.
The change is guidance in the CLI, MCP tool description and packaged skill,
not a ranking, storage, schema, permission or provider change.

## Question and method

Measured source: Morgan commit `049a5df56f2eecd3fdfe8bb37d8375c961915605`.
Core FTS5 file blob `4df789ee77f7e07d97b8b50e2f15cdfb8f7e2284`;
fusion blob `13261baff03f88f9f520605157578868946879b4`.
Python 3.12.16 and SQLite 3.55.0 in an isolated Linux environment.
The same FtsIndex.search SQL, unicode61 tokenizer, per-project filter and
ranking are used for each arm. Only the query compiler changes in the
offline benchmark. The index contains one document per memory ID, no
fact, revision or vector history. This is an index-level ranking ablation,
not a whole-service or agent answer benchmark.

The four arms were fixed before scoring:

- **Baseline:** every Python Unicode word token quoted and OR-ed, including duplicates.
- **Unique:** exact repeated tokens removed, preserving order and case.
- **Stop:** the fixed English list from the runner removed; retain the original
  tokens if every token would be removed.
- **Unique + stop:** both changes.

All use the original quoting semantics. No test labels tune thresholds or
choose per-query variants. The test corpus is not intended to prove arbitrary
user text always works; the safe syntax and tokenizer do not guarantee
language-independent relevance or segmentation.

Each judged query sees one original corpus, without title/body truncation.
Fetch up to 21 candidates for all datasets, then truncate to 20; for ArguAna,
first exclude the query document itself. Keep missing annotated IDs in the denominator.
Rotate arm execution order. Measure macro recall, hit, binary nDCG and MRR
over known evidence labels; count SQLite errors as misses. Include paired
wins/losses and non-padding token-length strata in the JSON. The single-run
timings cover a benchmark iteration, including query building, search,
temporary patch overhead and metric scoring. Other processes shared the CPU,
so these are indicative, not serving SLOs or a hardware comparison.

## Data and attribution

- [SciFact](https://github.com/allenai/scifact): same fixed filtered 4,401
  abstracts and 158 dev labels as the [previous measurement](2026-12-scifact-keyword-retrieval.md).
  Claims and annotations CC BY 4.0; corpus ODC-By 1.0 per
  [authors' license](https://github.com/allenai/scifact/blob/master/LICENSE.md).
- BEIR [ArguAna](https://huggingface.co/datasets/BeIR/arguana) and
  [FiQA](https://huggingface.co/datasets/BeIR/fiqa) full released test splits,
  original archives pinned in the
  [previous full-corpus measurement](2026-12-team-handbook-full-corpora.md).
  Packaging pages document CC BY-SA 4.0.
- [RuBQ retrieval](https://huggingface.co/datasets/ai-forever/rubq-retrieval):
  full corpus and all positive test judgments, CC BY-SA 4.0; no
  translation or language selection. Revision and three file hashes are
  recorded in the machine-readable receipt.
- Bundled synthetic [probes](../../tests/memory_quality/probes.json): 46
  answerable probes across 86 memories, no unanswerable cases in the score.
  This is not a replacement for the repository's live-retrieval gate.

The input data and model files stay outside Git. Only aggregated metrics
and hashes are included. Relevant documents may exist outside the released
judgments; recall is not factual correctness.

## Reproduction

Use the repository's ordinary dev environment. Download the public archives
and data from their cited sources, verify the hashes in the receipt, and keep
them outside Git. For the optional fixed-vector runs use exactly the pinned
local model/tokenizer assets from
[the full-corpus measurement](2026-12-team-handbook-full-corpora.md).
No external inference calls are required.

```sh
export PYTHONPATH=.
python tests/benchmarks/fts_query_quality.py scifact /path/to/scifact-data /tmp/scifact.json
python tests/benchmarks/fts_query_quality.py fiqa /path/to/fiqa.zip /tmp/fiqa.json
python tests/benchmarks/fts_query_quality.py arguana /path/to/arguana.zip /tmp/arguana.json
python tests/benchmarks/fts_query_quality.py rubq /path/to/rubq-data /tmp/rubq.json
python tests/benchmarks/fts_query_quality.py probes tests/memory_quality/probes.json /tmp/probes.json
python tests/benchmarks/fts_query_context.py /path/to/scifact-data /tmp/wrapper.json
```

RuBQ data directory contains `corpus.jsonl.zip`, `queries.jsonl` and
`test.jsonl` from the pinned revision's `data/` directory. The SciFact
directory contains `corpus.jsonl` and `claims_dev.jsonl`.
For the optional fusion test, use the benchmark dependencies and one of
the pinned MiniLM ONNX directories. Query/document embeddings use
128 tokens and normalized mean-pooling from the existing helper.
RRF uses exactly the production rank function, 20 candidates per signal,
and returns 10; no configured relevance floor, fact merge, or provider
failure path is modeled. Dense vectors are held constant between arms.
The RuBQ fusion arm uses a fixed hash-ranked set of 200 queries, all their
gold documents and 800 other hash-ranked documents. This is a bounded ranking
test, not a full-corpus fusion score. The synthetic probes use the full
86-memory corpus. The SciFact fusion run uses all 4,401 selected abstracts.

```sh
OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
  python tests/benchmarks/fts_query_fusion.py scifact /path/to/scifact-data /path/to/mono /tmp/scifact-rrf.json
OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
  python tests/benchmarks/fts_query_fusion.py rubq /path/to/rubq-data /path/to/multi /tmp/rubq-rrf.json
OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
  python tests/benchmarks/fts_query_fusion.py probes tests/memory_quality/probes.json /path/to/multi /tmp/probes-rrf.json
```

The fusion experiment uses preexisting local MiniLM artifacts, not the default
Morgan Qwen embedding model. To avoid duplicate provenance, the aggregate receipt
references the exact runs in the
[existing artifact receipt](2026-12-team-handbook-full-corpora.json)
at the measured main revision. The independent benchmark output still records
both file SHA-256 digests and the runner verifies them before loading. The
referenced `vocabulary_file_sha256` is the tokenizer.json digest.
This experiment does not establish a result for Qwen or a production memory corpus.

## Result and decision

Across the four public corpora: 3,904 judged queries, 127,539 indexed documents
(sum of separate corpora, not a combined corpus). All query arms completed without
SQLite errors. Five ArguAna queries reference absent gold documents; these remain
in the denominator.

| Dataset | Queries | Documents |
| --- | ---: | ---: |
| SciFact | 158 | 4,401 |
| FiQA | 648 | 57,638 |
| ArguAna | 1,406 | 8,674 |
| RuBQ | 1,692 | 56,826 |
| Probes | 46 | 86 |
| SciFact + wrapper | 158 | 4,401 |

| Dataset | Arm | Recall@10 | nDCG@10 | p50 ms | nDCG wins/losses vs baseline |
| --- | --- | ---: | ---: | ---: | ---: |
| SciFact | baseline | 0.9288 | 0.8235 | 4.8 | 0/0 |
| SciFact | unique | 0.9288 | 0.8226 | 4.7 | 1/3 |
| SciFact | stop | 0.9288 | 0.8230 | 1.7 | 0/3 |
| SciFact | unique_stop | 0.9288 | 0.8221 | 1.7 | 0/4 |
| FiQA | baseline | 0.2978 | 0.2342 | 61.2 | 0/0 |
| FiQA | unique | 0.2944 | 0.2343 | 58.1 | 15/19 |
| FiQA | stop | 0.2970 | 0.2339 | 22.2 | 17/23 |
| FiQA | unique_stop | 0.2924 | 0.2338 | 22.3 | 27/38 |
| ArguAna | baseline | 0.7504 | 0.4720 | 355.2 | 0/0 |
| ArguAna | unique | 0.7127 | 0.4398 | 104.7 | 228/389 |
| ArguAna | stop | 0.7489 | 0.4735 | 48.6 | 64/36 |
| ArguAna | unique_stop | 0.7162 | 0.4415 | 35.9 | 241/385 |
| RuBQ | baseline | 0.4656 | 0.3412 | 12.1 | 0/0 |
| RuBQ | unique | 0.4654 | 0.3411 | 12.0 | 2/2 |
| RuBQ | stop | 0.4650 | 0.3410 | 11.9 | 0/1 |
| RuBQ | unique_stop | 0.4648 | 0.3409 | 12.0 | 2/3 |
| Probes | baseline | 0.4891 | 0.3222 | 0.1 | 0/0 |
| Probes | unique | 0.4891 | 0.3222 | 0.1 | 0/0 |
| Probes | stop | 0.5000 | 0.3170 | 0.0 | 4/4 |
| Probes | unique_stop | 0.5000 | 0.3170 | 0.0 | 4/4 |
| SciFact + wrapper | baseline | 0.7305 | 0.6296 | 66.6 | 0/0 |
| SciFact + wrapper | unique | 0.8012 | 0.6684 | 26.8 | 28/9 |
| SciFact + wrapper | stop | 0.7389 | 0.6346 | 10.3 | 3/0 |
| SciFact + wrapper | unique_stop | 0.8012 | 0.6663 | 9.8 | 29/9 |

The long-query result is not uniformly improved by discarding duplicates. In
ArguAna, 1,117 queries have at least 128 extracted words. Their baseline
Recall@10 is 0.7547; unique gives 0.7207 and unique + stop gives 0.7252.
Stop alone retains this long-group recall but overall loses two hits relative
to baseline and worsens nDCG on 36 queries (improves 64). It is much faster
in this run, but not a non-regression. FiQA and RuBQ also lose recall under
the alternatives. The full group/metric/pair tables and timings are in the
[machine-readable receipt](2026-12-25-fts-query-quality.json).

### Controlled instruction-wrapper check

The same 158 SciFact claims were each prefixed with a fixed synthetic general
agent instruction; labels and corpus did not change. This does not measure
actual real-world instruction distributions. Baseline Recall@10 fell from
0.9288 on the original claim to 0.7305 on the wrapped input (19.83 pp).
Removing repeated tokens recovered some recall (0.8012) but did not restore
the original focused-question performance and worsened nDCG in nine cases
versus the wrapped baseline. Keep the request-specific terms and avoid the
unrelated instruction text instead of imposing a global lexical heuristic.

### Controlled fixed-vector fusion

| Dataset | Arm | Recall@10 | nDCG@10 | nDCG wins/losses vs baseline |
| --- | --- | ---: | ---: | ---: |
| SciFact | baseline | 0.9438 | 0.8052 | 0/0 |
| SciFact | unique | 0.9438 | 0.8075 | 2/1 |
| SciFact | stop | 0.9438 | 0.8052 | 1/1 |
| SciFact | unique_stop | 0.9438 | 0.8077 | 2/0 |
| RuBQ | baseline | 0.9094 | 0.7773 | 0/0 |
| RuBQ | unique | 0.9094 | 0.7794 | 2/0 |
| RuBQ | stop | 0.9094 | 0.7773 | 0/0 |
| RuBQ | unique_stop | 0.9094 | 0.7794 | 2/0 |
| Probes | baseline | 0.9239 | 0.6531 | 0/0 |
| Probes | unique | 0.9239 | 0.6519 | 0/1 |
| Probes | stop | 0.9239 | 0.6631 | 4/4 |
| Probes | unique_stop | 0.9239 | 0.6631 | 4/4 |

The fixed-vector runs show small, mixed early-rank effects and unchanged
mean Recall@10. Stop and unique + stop each gain one and lose one probe
on Recall@10. They do not support changing the default keyword compiler, even though
some fused variants improved a few queries. No Qwen/provider or end-to-end agent
non-regression is established.

### Validation and disposition

- Existing rank implementation stays unchanged. Add focused-query guidance
  to MCP, CLI, packaged agent skill and wiring guide. No automatic rewrite,
  no stop-word threshold, no new dependency or persistence change. This is an
  explicit caller recommendation, not an enforced length cap.
- Two new regression tests exercise a naturally phrased longer query within
  one project and accented/Greek/Cyrillic recall. Tool description tests confirm
  the guidance is actually exposed to MCP clients. All 15 targeted tests pass.
- Re-running the cleaned benchmark scripts reproduced the exact rank metrics
  for SciFact, the bundled probes and their fixed-vector fusion (exclude timings).
- The local broader memory, surface and quality suites returned 881 passed,
  34 failed, 3 skipped; the unchanged exact main returned 879 passed, 34 failed,
  3 skipped with identical failing test IDs. Failures involve local proxy/optional
  dependency and temporary directory project detection, not an established new
  regression. This is not a clean full CI result. No tests were disabled.
- Preserve the ability to benchmark a future opt-in latency/quality tradeoff
  behind an independently justified contract, but do not add that feature based
  on these data. The current default remains the reference.

### Reproducing test validation

The focused test selection, including the two added regression cases and MCP
tool-description tests, is:

```sh
python -m pytest -q tests/unit/memory/store/test_fts.py \
  tests/unit/surfaces/test_mcp_tool_annotations.py
```

The 15 tests also passed on a local checkout of the exact tree
`5726cf58b8294f0c3280c801c059981f442f512b` associated with the published
integrated candidate commit `26c0bd03a3e03a33f85e3fcba8826c8e4db14f21`.

The retained initial broader-run logs and checkpoint identify the three suite
directories below. The original full candidate working tree was not recorded
as a commit at that initial run; the subsequent exact candidate was
`02786b311e49902c38fb83fc699b71281916fb6c`, tree
`31444e9c744dd1391009d90c63d3ee6b531de854`, based on
`049a5df56f2eecd3fdfe8bb37d8375c961915605`. A fresh run in separate retained local checkouts
matching those exact trees,
with the same retained Python 3.12 development interpreter, used:

```sh
python -m pytest -q tests/unit/memory tests/unit/surfaces tests/memory_quality
```

| Run | Candidate passed / failed / skipped | Base passed / failed / skipped |
| --- | --- | --- |
| Initial retained logs | 881 / 34 / 3 | 879 / 34 / 3 |
| Fresh run, exact old candidate and base | 883 / 32 / 3 | 881 / 32 / 3 |

Both runs had identical failing-node sets between candidate and base. The two
original temporary-directory project-detection tests passed in the fresh run;
all 32 remaining failures were already present in the initial comparison.
The fresh run did not disable tests. Neither comparison is a passing full
suite or proof that these failures are harmless; the local proxy/optional
dependency and provider mocks limit what can be concluded.

Retained stdout/stderr log digests (SHA-256; logs include local paths and are
not committed):

| Run | Candidate | Base |
| --- | --- | --- |
| Initial | `d22b147be8f7bf759a7e796309faf91a5924338a2a31c4c0db4f1d04cdf7a0f0` | `f352c22b8ef62ac711635d1607dee5cdc7554f9122797215e0cf1628925d3768` |
| Fresh | `29a686a5e06f4012b761b3e1354e13469f7a1002a8e3e16a7d3634cd5961f8ae` | `2431b9cfdbd02c2164a0496ded6053dc525dbb8d0de6840f15f83b649cc7cfae` |

The sanitized initial failing-node list follows (repository-relative test IDs
only). Hashing its lexically sorted UTF-8 IDs, one per line with a final newline,
gives `0057c1e5ff7d3a223499f4e6d580ca9a8842c99e1d610efb118b5e898605b3ce`
for both initial runs, and
`eac3dabe47bbd078522455b8b8f14d7792f68e0b853a473ddb4a56e5ba4846d4`
for both fresh runs after removing just
`test_outside_a_repository_detect_project_returns_none` and
`test_a_checkout_outside_any_repository_is_none`.

```text
tests/unit/memory/store/test_projects_table.py::test_consolidate_all_projects_skips_a_project_with_consolidate_disabled
tests/unit/memory/test_checked_embedder.py::test_a_server_that_reorders_its_answers_still_passes_the_check
tests/unit/memory/test_personal_project.py::test_outside_a_repository_detect_project_returns_none
tests/unit/surfaces/test_classification.py::test_a_checkout_outside_any_repository_is_none
tests/unit/surfaces/test_doctor.py::test_a_chat_server_that_is_down_does_not_hide_working_embeddings
tests/unit/surfaces/test_doctor.py::test_an_embedding_server_that_is_down_is_reported_while_chat_answers
tests/unit/surfaces/test_doctor.py::test_embeddings_are_probed_on_the_chat_server_when_they_fall_back_to_it
tests/unit/surfaces/test_doctor_data_flow.py::test_no_key_appears_in_the_report_or_its_rendering
tests/unit/surfaces/test_doctor_embedding_space.py::test_a_fingerprint_the_model_still_answers_matches
tests/unit/surfaces/test_doctor_embedding_space.py::test_a_model_of_another_width_is_a_mismatch_by_width
tests/unit/surfaces/test_doctor_embedding_space.py::test_a_same_width_model_that_answers_differently_is_a_mismatch
tests/unit/surfaces/test_doctor_refused.py::test_a_200_that_is_not_json_is_refused_naming_the_endpoint
tests/unit/surfaces/test_doctor_refused.py::test_a_200_with_too_few_vectors_is_refused_naming_the_endpoint
tests/unit/surfaces/test_doctor_refused.py::test_a_401_from_the_chat_host_serving_embeddings_names_the_chat_key
tests/unit/surfaces/test_doctor_refused.py::test_a_401_is_refused_and_names_the_key_the_request_carried
tests/unit/surfaces/test_doctor_refused.py::test_a_404_is_refused_and_names_the_endpoint_setting
tests/unit/surfaces/test_doctor_refused.py::test_a_501_on_the_embedding_probe_is_refused
tests/unit/surfaces/test_doctor_refused.py::test_a_chat_endpoint_on_the_wrong_path_is_refused_by_its_own_setting
tests/unit/surfaces/test_doctor_refused.py::test_a_slow_200_is_still_slow
tests/unit/surfaces/test_doctor_refused.py::test_an_answer_a_retry_may_mend_is_slow_not_unreachable[429]
tests/unit/surfaces/test_doctor_refused.py::test_an_answer_a_retry_may_mend_is_slow_not_unreachable[503]
tests/unit/surfaces/test_doctor_slow_endpoint.py::test_a_host_that_misses_the_timeout_names_the_setting
tests/unit/surfaces/test_doctor_slow_endpoint.py::test_a_slow_answer_prints_its_seconds_beside_the_setting_it_crossed
tests/unit/surfaces/test_doctor_slow_endpoint.py::test_a_slow_host_is_slow_not_unreachable
tests/unit/surfaces/test_doctor_vectors.py::test_a_clean_sample_reports_its_minimum
tests/unit/surfaces/test_doctor_vectors.py::test_a_failed_sample_read_is_reported_as_what_it_was
tests/unit/surfaces/test_doctor_vectors.py::test_a_nan_comparison_between_clients_counts_as_a_disagreement
tests/unit/surfaces/test_doctor_vectors.py::test_a_zero_or_non_finite_vector_is_reported_failing_not_raised
tests/unit/surfaces/test_doctor_vectors.py::test_one_wrong_row_is_named
tests/unit/surfaces/test_doctor_vectors.py::test_the_audit_is_skipped_when_the_embedding_host_refused
tests/unit/surfaces/test_doctor_vectors.py::test_the_stderr_notice_appears_and_stdout_stays_pure_json
tests/unit/surfaces/test_doctor_vectors.py::test_two_clients_name_the_one_that_disagreed
tests/unit/surfaces/test_doctor_vectors.py::test_vectors_writes_nothing
tests/unit/surfaces/test_strict_surface.py::test_app_provider_constructor_failure_closes_memory_connection
```
