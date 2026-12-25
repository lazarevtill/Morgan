# Colleague-to-colleague handoff pilot (synthetic)

This is an executable acceptance walkthrough for the shared memory substrate,
not a deployment, workflow orchestration, or user study. It uses the exact
merged main code from `d773cd902bb67dd93452bfef770fd83987ccda3c`
(tree `e9eb97bfd4887509d099bfc56e6a5b05ee11d904`) plus a test fixture.
The initial fixture was tested on main `0d64296c29facbdb21f7a7a1f0f1f106ef82b88c`
(tree `a677a989060d5f9c06e0c2268124320b23e8c981`); after integration, the
focused team-memory and FTS regression panel passed 91 tests and 10 subtests.

Run from the repository root (development dependencies installed):

```sh
python -m pytest -q -s tests/integration/test_team_colleague_handoff.py
```

The fixture makes three independent credentials and starts the existing Team
HTTP server in a disposable directory and actual stdio MCP subprocesses. It
uses the hash/model-free demo path, fabricated text, no Slack connection, no
corporate data and no real provider requests. Each result is asserted rather
than judged by an LLM.

| Step | Existing interface | Expected observation |
| --- | --- | --- |
| A records decision and private note | SDK, separate explicitly granted spaces | Two immutable source IDs |
| B searches shared context | MCP recall | One focused hit, private note absent |
| B checks source | MCP exact evidence with portable namespace | Exact bytes/hash and namespace match the SDK; MCP supplies its own UTC cutoff |
| B tries foreign ID and private space; C tries shared space | MCP evidence | Foreign/unknown IDs both missing, two HTTP 403 denials |
| B proposes next step | MCP remember_artifact | Proposed handoff with exact parent and no execution authority |
| A corrects decision | SDK revision | Original exact text preserved, old inactive, corrected active |
| B rechecks | MCP evidence and inspect_artifact | Historical observation retained, current source changed, stale lineage and stale new proposal refused (409); explicitly reconsidered proposal using corrected source succeeds under the same uncommitted request ID |

The namespace is asserted to be 64 lowercase hexadecimal characters. The SDK
and MCP calls independently sample their observation cutoffs; the test compares
the records and namespace, not the timestamps.

The original decision is deliberately simple; one successful retrieval does
not measure corpus-level search quality. The authenticated credential is an
agent identity, not proof of an individual human. A namespace and content
digest identify scoped evidence, not permission or authenticity outside the
trusted service. The namespace format alone establishes neither privacy nor
authenticity. The handoff is only a proposed record: no external target,
task execution, rights transfer, cross-space copying, or claim of lossless
transfer across deployments. The historic observation is not a current
permission or a guarantee that the decision stays current after delivery.
Real SSO, recipient consent, production retention/withdrawal, delivery races,
and a multi-user human pilot require separate evaluation.

## Reproducing the regression panel

The fixed fabricated fixture uses the Orion rollout decision (Thursday, then
Friday), a separate unrelated private note, and a proposed handoff with an
explicit original or corrected source. The three credentials and database
locations are generated for each run. This is not a real user dataset.

A fresh run on the integrated base named above and the unchanged handoff test
in the published candidate tree `1357ddff63ab88e24dd1d73e3309557afbfe578d`
used Linux x86_64, Python 3.12.16, SQLite 3.55.0, pytest 9.2.0 and
pytest-asyncio 1.5.0 (subtests are reported by pytest). Relevant installed
dependencies were MCP 1.30.0, Uvicorn 0.58.0, Starlette 1.11.2,
Pydantic 2.14.4, pydantic-settings 2.16.4, HTTPX 0.29.0, httpx2 2.18.2,
OpenAI 3.76.1, sqlite-vec 0.1.9, structlog 26.1.0 and Hypothesis 6.177.3.
Run from the repository root using that development environment.
Proxy variables were removed for local loopback calls only; all test data
and subprocess state live in fresh temporary directories.

```sh
scratch=$(mktemp -d)
env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY \
  -u http_proxy -u https_proxy -u all_proxy \
  python -m pytest -q -s tests/integration/test_team_colleague_handoff.py \
  --basetemp "$scratch/pilot"

env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY \
  -u http_proxy -u https_proxy -u all_proxy \
  python -m pytest -q \
  tests/integration/test_team_colleague_handoff.py \
  tests/integration/test_team_mcp.py \
  tests/unit/test_team_client.py \
  tests/integration/test_team_artifact_portability.py \
  tests/integration/test_team_context_preview.py \
  tests/integration/test_team_portability_revocation.py \
  tests/integration/test_team_memory.py \
  tests/integration/test_team_catalog.py \
  tests/integration/test_team_revisions.py \
  tests/integration/test_team_shared_memory_acceptance.py \
  tests/unit/memory/store/test_fts.py \
  tests/unit/surfaces/test_mcp_tool_annotations.py \
  --basetemp "$scratch/panel"
```

Both commands exited with status 0. The captured pytest summary lines were:

```text
1 passed in 2.19s
91 passed, 10 subtests passed in 20.93s
```

The standalone fixture printed the following ten assertion-backed observations
(JSON reformatted from a single line for readability):

```json
{
  "focused_hits": 1,
  "original_hash_verified": true,
  "namespace_and_cutoff_verified": true,
  "foreign_ids_missing": 2,
  "cross_space_denials": 2,
  "proposed_only": true,
  "record_preserved_after_correction": true,
  "old_observation_historic": true,
  "stale_lineage_refused": true,
  "corrected_retry_accepted": true
}
```

There were no failures in this selected panel, and no tests in the selection
were disabled. The deliberately denied requests are asserted outcomes, not
failed tests. The run does not establish a green full repository suite,
production readiness or retrieval quality beyond the selected tests. It did
not evaluate alternative runtime or ranking configurations. The prior
integrated run also passed the same 91 tests and 10 subtests.

Raw captured logs are retained outside the repository because they include
local paths. Their SHA-256 digests are:

- Standalone: `6e61bc23385dc8c684d5316a34dc5081598fe9de26f17fdd466daac07fc69745`
- Panel: `37d906451c535eb2a096e32ce94fc9b56df42e3284e4b02e0efdeb5117a959a1`
