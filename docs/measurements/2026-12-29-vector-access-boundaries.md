# Vector and hybrid retrieval access boundaries

**Basis:** main `7879158edff87414e6b4d3ccdd6cb9fb603b3f8a`; no production
retrieval or authorization changes. All records and credentials in these
experiments were temporary synthetic fixtures. This is a content and ranking
check, not a penetration test or evidence of production tenant isolation.

## What is actually scoped

| Surface | Enforced boundary | Not provided |
| --- | --- | --- |
| Local `MemoryGate` | Caller-supplied owner and selected project(s); eligible event candidates inside vector KNN | Authentication of a human or per-agent grants; local file and shared single-owner MCP privileges must be controlled externally |
| Team HTTP / SDK / MCP | Static named agent credential; exact read/write grants, including explicit inherited team grants; one named space per operation and a database per space | OIDC or human identity lifecycle, per-item/author read ACLs inside a space, execution grants |
| Team note embeddings | Optional validated local model, queried only after route authorization; scoped vector and lexical candidates | Per-agent model process isolation or guaranteed independent latency/resources |
| Team handbook | Per-space configured pinned sources and per-space in-memory index | Shared unrestricted source search or proof that a model answer is correct |

`SqliteVectorIndex.search` puts `v.user_id`, the project metadata filter,
and the eligible-event rowid set inside sqlite-vec's KNN, before top-k.
`MemoryModule._recall_once` constructs the candidate set for the requested
owner/project and effective time; fact matching and hydration retain their
selected scope. The local `Scope.PRIVATE` / `Scope.SHARED` labels and author
are metadata, not independent retrieval entitlements. A local owner can
explicitly request `include_personal` or `all_projects`; do not expose these
local capabilities to untrusted tenants. Exact project-bound `evidence` is
different from local `get`, which is owner-scoped.

Team `_TeamRoutes.handle` authenticates the agent and checks the exact
space grant before parsing the request body, opening storage or reaching an
embedder. `TeamStorage.path` is one database per space. The internal note
owner is the literal `team` inside that database, not shared global tenant
identity. Team notes are keyword-only without `note_embedding`, hybrid with
a healthy configured model, and can fall back to lexical-only during model
failure/cooldown. Optional note reranking operates only on that space's
retrieved rows. Handbook search uses a distinct per-space index. Read and
write grants are independent, not per-record or per-author.

## Reproducible fixtures and observations

Run from the repository root in a separate Python environment with the
runtime dependencies and `dev` extra installed. For a fresh environment,
`python -m pip install -e '.[dev]'` resolves the version ranges in
`pyproject.toml`; it is not a locked dependency install. The measured run
used an existing environment rather than installing new packages:

```sh
python -m pytest -q tests/integration/test_vector_access_boundaries.py \
  tests/unit/memory/store/test_sqlite_vector.py \
  tests/integration/test_include_personal.py \
  tests/integration/test_team_note_embeddings.py \
  tests/integration/test_team_portability_revocation.py \
  tests/integration/test_team_handbook.py \
  tests/integration/test_team_rerank.py
```

The panel passed **89/89** in 68.62 seconds on Python 3.12.16, pytest 9.2.0,
SQLite 3.55.0 and sqlite-vec 0.1.9. Ruff 0.17.8 format/check passed the two
new Python files. The retained test environment has these direct dependency
versions (not a transitive lockfile): pydantic 2.14.4, pydantic-settings
2.16.4, httpx 0.29.0, httpx2 2.18.1, openai 3.74.1, structlog 26.1.0,
mcp 1.30.0, starlette 1.11.2, uvicorn 0.58.0, pytest-asyncio 1.5.0,
hypothesis 6.177.1, mypy 2.4.1 and bandit 1.9.4. These results include
the existing note, handbook, reranking and revocation regressions; they are
not an all-repository test count. The new
five cases use real SQLite with sqlite-vec 0.1.9, and FTS5. The
controlled-vector provider is a disposable loopback HTTP embedding fixture;
the local hash backend is also deterministic, not a semantic model.

- **Vector candidate isolation:** for Alice/work, two distinct-score permitted
  rows survived 96 exact-query vectors inserted into Bob/work, Alice/family
  and Alice/personal. Both ordered IDs, scores and payloads were identical.
  A caller owner with no rows had no vector hits. This directly exercises the
  store KNN rather than global top-k post-filtering.
- **Local gate:** six records with the same text span four projects and two
  owners. Alice/work returned only its two rows, including both metadata
  scope labels. Adding personal explicitly returned just work/personal;
  all-projects returned all five Alice rows and no Bob row. Calling the
  trusted local gate with Bob's owner value returned his row: the filter
  is not authentication.
- **Shared FTS statistics counterexample:** two Alice/work words (alpha,
  beta) initially ranked alpha first after ten Bob/work beta insertions.
  Forty Alice/family alpha insertions flipped the permitted ordering to
  beta first. No forbidden ID appeared. The same pattern with actual
  provider-backed `MemoryGate` hybrid fusion flipped permitted order
  `[a,b,c]` to `[b,a,c]`. The vector branch ranked the same controlled
  vectors; lexical IDF and reciprocal-rank fusion can affect hybrid
  output. This is a documented limitation test, not a performance goal.
- **Team HTTP hybrid:** started the actual CLI service on a disposable
  loopback port with five distinct credentials, four context spaces
  (work/family/personal/product), and inherited work-reader grant.
  Two permitted work notes ranked from embeddings with no shared query
  words. Inserting 18 exact-query, lexically matching foreign notes
  into the other three spaces left the complete work recall response
  unchanged. Four separate database paths existed. Foreign IDs were
  missing from work evidence. Read-only write, write-only recall,
  foreign/unknown-space access were refused; supplied owner, cross-project
  options, invalid limits and oversized body were rejected. None of
  those requests reached the embedding fixture.
- **Reload and revocation:** valid roster reload moved the reader's
  inherited work read grant to explicit personal read. Work was then
  forbidden, personal returned only personal notes, and the other work
  writer's response was unchanged. The independent deny file revoked
  that writer despite an invalid roster reload. The revoked read/write
  requests never reached the model. After restart with retained deny
  state and a valid reader work grant, the original work response was
  recovered intact; revoked writer and cross-space reader stayed denied.

## Independent actual embedding arm

The optional benchmark uses the existing locally cached multilingual
MiniLM ONNX model and tokenizer. It verifies their SHA-256 against the
canonical `paraphrase-multilingual-MiniLM-L12-v2` run in
[the previous full-corpus receipt](2026-12-team-handbook-full-corpora.json),
then embeds exactly three original synthetic English texts (query plus
two permitted notes) with the repository's existing CPU ONNX helper:
128-token maximum, mean pooling with attention mask, two CPU threads.
The 96 foreign vectors are exact copies of the resulting query embedding.

```sh
python -m tests.benchmarks.vector_access_local_model /path/to/local/model \
  > vector-access-local-model.json
```

Optional ONNX Runtime, tokenizers and NumPy must already be available
in the local environment. No model download or network access is made.
Measured with Python 3.12.16, SQLite 3.55.0, sqlite-vec 0.1.9,
ONNX Runtime 1.23.2, tokenizers 0.22.1, NumPy 2.5.5, 384 dimensions:

| Ordered hit | Before foreign inserts (cosine) | After foreign inserts |
| --- | ---: | ---: |
| second | 0.27555137872695923 | 0.27555137872695923 |
| first | 0.2736150622367859 | 0.2736150622367859 |

Scores and order were exactly equal in this run. The same command reran
offline against reviewed integration commit `99a5ecff5b70509c8e511ac5778b500bf5d9314d`
and reproduced both scores exactly; its unedited stdout is retained in
[the JSON receipt](2026-12-29-vector-access-local-model.json). These small
synthetic texts do not establish retrieval quality or population-level metrics.

## Limits and deployment decision

The shared local FTS5 table uses global BM25 corpus statistics despite
scope predicates on the returned rows. If separate humans, families or
business products require strong ranking noninterference, keep different
authorization domains in separate databases or use explicit Team spaces.
Do not infer authorization from a shared user, project name, document author
or model-generated intent. A reader of a Team space sees its shared
readable content; create another explicit space for a more restricted
audience rather than inserting private records and trusting a label.

The checked Team access boundary governs new requests at the current
configuration; admitted in-flight operations or previously copied/exported
content are not recalled by revocation. This fixture does not prove
latency, cache, resource, storage, traffic, model-provider or fault
noninterference, OS account isolation, IdP/SAML/OIDC integration, malware
resistance, or per-document access policy. A shared model runtime may
process authorized content from multiple spaces; it is a separately trusted
processor, not a privilege boundary. The local FTS counterexample also
precludes a claim of universal hybrid ranking noninterference within
a shared owner/project database.
