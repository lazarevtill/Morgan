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
| B checks source | MCP exact evidence with portable namespace | Exact bytes/hash, 64 lowercase hexadecimal namespace, UTC cutoff; matches SDK |
| B tries foreign ID and private space; C tries shared space | MCP evidence | Foreign/unknown IDs both missing, two HTTP 403 denials |
| B proposes next step | MCP remember_artifact | Proposed handoff with exact parent and no execution authority |
| A corrects decision | SDK revision | Original exact text preserved, old inactive, corrected active |
| B rechecks | MCP evidence and inspect_artifact | Historical observation retained, current source changed, stale lineage and stale new proposal refused (409); explicitly reconsidered proposal using corrected source succeeds under the same uncommitted request ID |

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
