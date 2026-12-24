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
The next matched workflow comparison is proposed in the [research review](../research/2026-12-24-shared-memory-swarm-evidence.md).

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
was stopped; this is not a claim of full-suite success. CI on the candidate is required.
