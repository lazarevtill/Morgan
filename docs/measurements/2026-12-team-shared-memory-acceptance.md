# Shared memory acceptance: scope, lineage, replay and restart

Summary: this bounded synthetic integration panel verifies the memory service's behavior across
explicitly selected work contexts, declared derivations, overlapping corrections and concurrent
deliveries. No LLM, external data, production deployment or workflow execution is involved.

## Reproduce

From the repository root, using the development environment in
[CONTRIBUTING](../../CONTRIBUTING.md):

```bash
python -m pytest -q -s tests/integration/test_team_shared_memory_acceptance.py
```

The five test cases start disposable real team HTTP server processes on literal loopback,
use fresh random fixture credentials, separate clients and temporary SQLite databases, then
terminate and start a new process over the same storage. The config omits embedding providers;
no model credentials or user data are required. Only the tests print timings.

Base main revision: `ffa1de0d0a61e8c0487f9bb1e011a7239d10ae27`; tree
`dc5956f1d160f70a76b08e3570b2cbcfd719a1af`.
The run used the exact base tree plus the new test file, not a released package.
Test SHA-256: `91d102986ca967b4229053c682131f96b54a6483e1c52a357c1cde5663378d7b`.

Environment: Linux x86-64, Python 3.12.16, SQLite 3.55.0, pytest 9.2.0,
pytest-asyncio 1.5.0, Pydantic 2.14.4, HTTPX 0.29.0, sqlite-vec 0.1.9,
Starlette 1.11.2, Uvicorn 0.58.0.

## Observations

Five tests passed in 8.09 seconds on 24 December 2026. No production behavior was
changed; the following are observations on the fixture, not a service throughput guarantee.

| Case | Observed result |
| --- | --- |
| Context A → B → A | Three scoped lookups before and three after restart returned the expected current record. The separate common reference was read explicitly before/after restart. An empty space was rejected by the SDK and an absent result stayed empty. |
| Declared lineage | Three summaries pointed to one original, and a separate original with the same text remained a separate record. After a correction, inspection showed stale transitive evidence even though the direct references were still current. |
| 8 concurrent writers | 64 unique writes, 64 matching replays; all 64 recovered by exact ID and lexical lookup after restart. |
| 32 concurrent writers | 128 unique writes, 128 matching replays; all 128 recovered by exact ID and lexical lookup after restart. |
| Concurrent corrections | Two overlapping corrections were retained after restart. Top-1 recall exposed both eligible current leaves and conflict state; explicit reconciliation retained history. |

| Concurrent writers | Records/writer | Total write/replay elapsed | First write p50 | First write p95 |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 8 | 369.6 ms | 20.7 ms | 43.9 ms |
| 32 | 4 | 716.5 ms | 85.2 ms | 112.5 ms |

Elapsed time includes worker startup, loopback HTTP, writes and exact replay calls; excludes
server startup, shutdown and post-restart reads. Individual samples include each first write
only. p95 is the nearest rank over 64 or 128 samples. One run per condition with synthetic
short notes; overlapping client requests do not establish parallel SQLite writer execution.

The full eligible source set and expected results are built by the tests before each lookup.
There is no competing memory baseline, semantic-retrieval quality claim, model answer score,
claim of verified independent evidence, crash-in-the-middle test or production load inference.
The next matched workflow comparison is proposed in the
[research review](../research/2026-12-24-shared-memory-swarm-evidence.md).

## Source-grounded metadata projection (CoMemBench v1)

A separately invoked, model-free benchmark uses the public CoMemBench annotation files,
not upstream document contents or hidden gold answers. It tests the exact workflow/partition
metadata and the scoped storage mechanism only. It does not run a CoMemBench agent, task,
native evaluator, or any third-party executable. No official score is computed.

The source is [CoMemBench v1](https://huggingface.co/datasets/anonymous-submission-333/anonymous-submission),
read on 24 December 2026, revision `d1cef0fb70ada0ddf9b80d23aa30ed86ee56e016`.
Its annotation license is CC BY 4.0, with separate upstream source terms.
Only local temporary copies of three annotation files were used; they are not distributed
in this repository. To reproduce, create a disposable directory and obtain the following files
using this pinned revision: [file tree](https://huggingface.co/datasets/anonymous-submission-333/anonymous-submission/tree/d1cef0fb70ada0ddf9b80d23aa30ed86ee56e016/data).

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `topology_descriptors.jsonl` | 281937 | `9a110bcffa16a3e39a83542d4ffa381f810b3971a0905e0d45ef3f1971daf47d` |
| `node_contexts.jsonl` | 9851202 | `33397c47a8cd2b22f9b3dcd4d8592534435b8348eb9665becb2d634ebbd3ec24` |
| `workflow_families.jsonl` | 21663547 | `f443b9bef88099b4fac928642a37aa3a5d3befa59cddeb1301c84ea0c6dfdf14` |

```bash
COMEMBENCH_METADATA_DIR=/path/to/pinned/annotations \
  python -m pytest -q -s tests/benchmarks/comembench_scope_metadata.py
```

The script checks lengths and hashes before parsing. Test SHA-256:
`7f16408076609ca3cf4dfd8d5026e2ba933734ed9985547181d142d50a18f9ec`.

Observed in the same Python runtime, one pass in 3.29 seconds:

- 800 families, 8,975 unique graph node/context references, 16,453 edges with valid
  endpoints. All actual graph node references matched their context rows.
- The v16 topology descriptors' node counts differed from the v19 graph's for 764
  families, and edge counts differed for 760. This is a count discrepancy across
  published schema versions, not evidence the workflow is invalid. The cause is not
  established. Use the actual graph and context records, not the descriptor counts,
  to derive this projection.
- Select offline-retrieval families with at least two partition rows (198 eligible),
  sort by family ID, take every tenth, and take the first two sorted partition IDs.
  Store only family, node, partition and candidate document IDs, one record in each
  of 40 test spaces. No question text, task instructions or document contents.
- After server restart, exactly 60 scoped recall and exact-evidence pairs from 20
  A → B → A sequences returned the expected record ID and text.

These 60 exact metadata lookups do not demonstrate that an LLM can select a correct
partition, recover evidence from the original corpus, complete a task or reject every
invalid handoff. The official scoring oracles are unavailable in the published data.

## Independent checks and local limits

An independent source-tree reproduction ran the same five integration cases (5 passed,
8.41 seconds) and the optional metadata projection (1 passed, 3.27 seconds; subsequent
comment-only clarification did not alter its behavior). It obtained the same record
counts, corrections, scopes and graph-count discrepancies. Timing differences are
expected with concurrent clients.

The full local test run was not green: the first attempt inherited a host proxy without
its optional SOCKS dependency; a clean-environment retry reached failures involving
the local model guardian. At least one model-cycle failure was reproduced on the
unchanged base tree in the same isolated wheel environment. The full local attempt
was stopped; this is not a claim of full-suite success. A direct run of the trusted model
fixture identified the local restriction: creating a Unix socket returned
`PermissionError: [Errno 1] Operation not permitted`. No model weights or provider were involved.
The unchanged base and the candidate's first two revisions passed the ordinary full GitHub
test workflow, without disabling tests:
[base run](https://github.com/lazarevtill/Morgan/actions/runs/51616729713),
[first candidate](https://github.com/lazarevtill/Morgan/actions/runs/51672319074), and
[prose-wrap revision](https://github.com/lazarevtill/Morgan/actions/runs/51674856221).
The local optional metadata test remains separate from normal CI.

## Measurement receipts

The original run outputs are retained in the private local measurement `receipts/` archive
at the time of this report, not distributed with the public repository. The following
filenames are relative to that archive; hashes identify the unmodified files, which may
include local environment paths. The commands, pinned inputs and public observations above
allow an independent rerun without that archive.

| Receipt file | Bytes | SHA-256 |
| --- | ---: | --- |
| `focused-and-timing.log` | 1291 | `1ecb437b5784c7e0a84117746824818ee871ed79a8823a952600fb40ea7d1ea1` |
| `comembench-final.log` | 1059 | `c783fce383333b79352c765bf56f2489a0ebd8c8163e6a9cd3cac8c17076c001` |
| `team-regression.log` | 181730 | `ac86fca13e9f4c46fe8f71796c80ceb6d7e62819a94b3f1067ff72cc439f6331` |
| `initial-suite-interrupted-proxy.log` | 989 | `8f0c4eb62e97bf1f77c269ce4c7248589e1877213e886b2f424b40b66d4cbea0` |
| `clean-env-suite-interrupted.log` | 8367 | `d832c711c21a5d7034e0794c8f6d95363e4a95e8233ddfdcef5cb0fb58b217f4` |
| `baseline-model-cycle.log` | 1919 | `de31344f62a498a9bbb2311c048ae0ea8a689bd6d6d4488255848670efb5962a` |

Selected output from the first two receipts is reproduced below verbatim except for pytest
progress characters and the runner-path warning, neither of which affects the values.

```text
{"fixture": "Concurrent writers, one retry per record", "writers": 8, "items_per_writer": 8, "unique_records": 64, "replayed_deliveries": 64, "exact_and_recall_after_restart": 64, "batch_wall_ms_including_retries": 369.6, "first_write_p50_ms": 20.7, "first_write_p95_ms": 43.9}
{"fixture": "Concurrent writers, one retry per record", "writers": 32, "items_per_writer": 4, "unique_records": 128, "replayed_deliveries": 128, "exact_and_recall_after_restart": 128, "batch_wall_ms_including_retries": 716.5, "first_write_p50_ms": 85.2, "first_write_p95_ms": 112.5}
5 passed in 8.09s
{"descriptor_edge_count_differs_from_graph": 760, "descriptor_node_count_differs_from_graph": 764, "families": 800, "graph_edges": 16453, "graph_nodes_and_context_refs": 8975, "official_comembench_score": null, "post_restart_scoped_recall_and_exact_reads": 60, "sampled_retrieval_families": 20, "scope_records": 40}
1 passed in 3.29s
```

The separately retained relevant-suite output ends with `221 passed, 10 subtests passed
in 113.40s (0:01:53)`. The interrupted local full attempts are retained as failures, not
counted as completed runs. No raw public annotation files or private runner logs are committed.
