# Morgan Team Memory

A separate, opt-in service for facts explicitly shared by Slack and local agents.
A space is a named access boundary with its own database, not a Git folder or a
label the caller can use to bypass authorization. Agents never receive the
legacy single-owner MCP token.

For exact source reads and typed capture, distillation and handoff records, see
[Agent ensemble memory](TEAM_ARTIFACTS.md). These records confer no execution authority.

## Two-minute demo (no Slack or model credentials)

From an isolated checkout, with Python 3.12:

```sh
python -m pip install .
python examples/team-memory/demo.py
```

The demo starts the actual HTTP service on a random loopback port with three
fresh credentials and a temporary database directory. The Slack bridge writes
through a **simulated, verified** channel/user context. A separately
authenticated local SDK client retrieves the exact note and its writer, then writes a
second note that the Slack bridge reads back. The other
team receives HTTP 403 for both read and write, and sees none of the note while
searching its own space. The same delivery is replayed without adding a second
record. An unregistered Slack channel is refused before any HTTP call.
All data and keys from this demo are disposable; it does not connect to Slack.

## Run a private test workspace

1. **Access policy.** Copy [team.json](../examples/team-memory/team.json).
   Assign one agent identity per runtime, and list its exact space grants:
   `read`, `write`, or both. No wildcard/default space or implicit extra
   permissions. Agents of one team can
   [share grants](#teams-and-the-offline-check). If separate Slack teams should not share memory, deploy
   separate worker processes with credentials for only their own spaces.
2. **Deploy the server.** Use a dedicated unprivileged service account. Set
   `data_dir` to a new empty absolute directory (or a nonexistent child of a
   trusted existing directory), with mode 0700, canonical path, and no
   shared/writable ancestor. Never point at a personal Morgan directory.
   Generate a different 32-byte random credential for **each** agent (e.g.
   `secrets.token_urlsafe(32)`), inject via your secret manager under the
   configured `token_env` names, and run:

   ```sh
   morgan-team --config /etc/morgan-team/team.json --port 8092
   ```

   The process always binds to IPv4 loopback. For remote agents put a trusted
   HTTPS reverse proxy on that same host, restrict who can reach it, and set
   request-size, time and rate limits. Disable proxy request/body/header logging
   and caching for these routes. Do not publish the personal MCP server, raw
   database, or config alongside it. The database is bound to its space
   and deployment and will refuse to open in a different one. Use a fresh directory for this
   pilot rather than importing a personal or earlier draft database.
3. **Local agents.** Set `MORGAN_TEAM_URL` to the trusted HTTPS origin (literal
   loopback may use HTTP) and `MORGAN_TEAM_TOKEN` to this agent's key.
   The token never belongs in a model prompt, Git, Slack, or command arguments.

   ```sh
   printf '%s' 'Orion release Thursday' | morgan-team-client --space platform recall
   printf '%s' 'Vega change Friday' | morgan-team-client --space platform remember
   ```

   `MORGAN_TEAM_TOKEN_FILE` may name an owner-only file with the key instead.
   Claude Code and Codex connect [through MCP](#connect-claude-code-or-codex).
   Python agents can call `TeamMemoryClient` directly. Only offer tool methods
   the agent needs, and handle nonzero CLI status or HTTP denial explicitly.
4. **Slack test workspace.** Install the optional `morgan-brain[slack]` extra
   (`python -m pip install '.[slack]'` from this checkout). Create an app
   in an approved test workspace using
   [slack-manifest.yaml](../examples/team-memory/slack-manifest.yaml).
   Install it in that workspace, create an app-level token with
   `connections:write`, and inject `SLACK_APP_TOKEN` and `SLACK_BOT_TOKEN`
   into the Slack worker only. Configure
   [slack-routes.json](../examples/team-memory/slack-routes.json) with actual
   workspace/channel/user IDs, and give this worker its **own** Morgan key:

   ```sh
   morgan-team-slack --routes /etc/morgan-team/slack-routes.json
   ```

   In an approved channel with a permitted test user:
   `/morgan-remember --receipt orion-2026-12-21 Orion release approved for Thursday at 15:00 UTC`, then
   `/morgan-recall Orion release`. Results and denials go to the invoking user,
   not the channel. Use these commands at channel level, not inside a thread.
   Choose the receipt before sending (1–64 ASCII letters/digits or `_.-`).
   If confirmation is lost, repeat the same command with the same receipt and
   exact text. Morgan will return the original memory ID if already committed,
   without adding a duplicate or requiring recall access. Receipts are scoped
   to the Slack workspace, channel and user as well as the service agent and
   space. Use a new receipt for a deliberately new note.
   Each result shows its writer agent, memory ID prefix and an instruction-like
   warning when the note starts with an explicit directive such as
   `Instructions:`, `Do not …` or `Выполни …`. This is a conservative
   prefix heuristic, not a trust decision; unflagged text is also untrusted.
   When a configured model did not take part in the search, a warning says so for
   notes and for the handbook separately, also when nothing was found.
   The writer is the Slack agent, not the individual Slack user.
   No channel history, event subscriptions, or automatic
   ingestion are needed. Do not add the app to a real company workspace without
   approval. Start with an internal non-shared channel; do not opt Slack Connect
   channels into this pilot. If you already run a Slack agent, it can reuse
   `SlackMemoryBridge` rather than install this app: construct its context using
   authenticated Slack identity and administrator-approved routes, never IDs
   passed by the model.

## Data and access contract

| Operation | Route | Input |
| --- | --- | --- |
| Discover source classes | `GET /v1/spaces/catalog` | none; versioned, authorized metadata only |
| List spaces | `GET /v1/spaces` | none; returns the caller's spaces and permissions |
| Remember | `POST /v1/spaces/{space}/remember` | `{"text":"…","request_id":"optional-stable-id","revises":["memory-id"],"effective_at":"2026-03-01T09:00:00Z"}` |
| Recall | `POST /v1/spaces/{space}/recall` | `{"query":"…","limit":5,"as_of":"2026-12-01T00:00:00Z"}` |
| List decisions | `POST /v1/spaces/{space}/decisions` | `{"limit":3}`; needs a [handbook](#decisions-in-the-handbook) |

The optional `morgan.team-catalog.v1` response is available as the SDK method
`catalog()` or the team MCP tool `spaces(include_sources=True)`. It lists the same granted spaces and
permissions as `spaces`, plus `read_sources`: `notes` for read access and
`handbook` only when that space has a configured handbook. A write-only grant
has no readable sources. The catalog does not open a space, run a model, or
include note text, paths, repository names, or counts. Treat it as discovery,
not as authorization or proof that a source is populated. Each later read
checks current grants independently.

`revises`, `effective_at` and `as_of` are optional. All use a per-agent bearer credential. JSON
must be UTF-8 and no larger than 64 KiB on the wire; prefer raw UTF-8 over escaping every
non-ASCII character. `request_id` makes write delivery idempotent per space and authenticated
agent: the same text and `revises` IDs, in any order, return the same ID; a different text or
different `revises` IDs return 409 and leave the first record intact. Recognized credential-shaped
text is rejected with a fixed 400 response and does not enter the database. A storage-capacity
rejection returns 507. Read and write grants are independent. Invalid credentials receive 401;
unauthorized or unknown spaces receive the same 403. Authenticated writer identity comes from the
server, not the body. The team API has no cross-space search, public access, delete/forget, model
execution, or policy-modification endpoint. An operator changes grants or revokes a token by
editing the deployment config/secrets and
[reloading](#change-access-or-the-handbook-without-a-restart) or restarting the server.

Without `note_embedding`, team memory ranks notes with Morgan's text index alone:
it matches exact words, not meaning or other forms of a word, and needs no model.
A query that shares no word with any note returns none. It never imports personal memory.
Results are retrieved notes, not validated facts or agent instructions; the requester must check
the source and should treat every note as untrusted input. The workspaces are isolated at the
service/application level and kept in separate SQLite files, not isolated from
the host administrator or the process owner. Do not use one service for parties
that require independent administrator or runtime boundaries.

## Connect Claude Code or Codex

`morgan-team-mcp` is a stdio MCP server over the same HTTP client. It has four tools:
`spaces`, `recall`, `decisions` and `remember`. It opens no database, reads no personal
Morgan setting and can do only what its agent is granted. Give every person's client
its own agent. Keep the key in a file only its owner can read and name the file:

```sh
claude mcp add morgan-team \
  -e MORGAN_TEAM_URL=https://memory.example.test \
  -e MORGAN_TEAM_TOKEN_FILE=/home/me/.config/morgan-team/token \
  -- morgan-team-mcp

codex mcp add morgan-team \
  --env MORGAN_TEAM_URL=https://memory.example.test \
  --env MORGAN_TEAM_TOKEN_FILE=/home/me/.config/morgan-team/token \
  -- morgan-team-mcp
```

`MORGAN_TEAM_TOKEN` in the environment of the MCP server works too and takes
precedence. No tool accepts a credential. On Windows the file mode is not checked:
restrict the file with its access list.

Recalled text goes to the model as structured data marked `untrusted: true` with a
notice that it authorizes nothing. The mark does not stop a model from following
text it reads, so keep the client's own approval rules for tools that change anything.
`recall`, `decisions` and `spaces` declare themselves read-only; `remember` does not,
and a client may ask before it. `remember` returns its `request_id`, also when it fails:
repeating the call with that ID and the same text stores the note once.

## Correct a note

Send `revises` with the IDs of the notes the new text replaces (at most eight).
Later recalls return the correction instead of them. Every recalled note carries
`effective_at`, the time from which it holds, and `revises`; Slack shows the date.
`effective_at` defaults to the time of writing. For a reviewed older note, the writer
can specify a past time with a zone. A correction cannot take effect before the note
it corrects. Nothing is deleted.

Use `as_of`, an ISO time with a zone, to recall notes in force at that moment.
Each returned note includes `recorded_at`, when Morgan stored it, or `null` if unknown.
A correction can take effect before the cutoff even if Morgan recorded it later.
Without a cutoff, recall includes `recorded_at` only for notes recorded more than
one minute after they took effect.

```sh
printf '%s' 'Timeout is now 10 seconds' | \
  morgan-team-client --space platform remember --revises MEMORY_ID
printf '%s' 'timeout' | \
  morgan-team-client --space platform recall --as-of 2026-12-01T00:00:00Z
morgan-team-client --space platform decisions --limit 3
morgan-team-client spaces
```

Any agent with write permission may correct any note of that space; the
correction records its own writer. If two agents correct the same note, both
versions stay current until a correction names both. Each recalled note of such a
family carries `revision_state: "conflicted"`, `eligible_leaf_ids` (at most 32) and
`eligible_leaf_count`, even when `limit` leaves the other version out; Slack shows a
warning. A note of another space, or an
unknown ID, returns 409 `revision_refused` with a reason. The server infers no
correction from text: the caller names it. Notes written by a server
without `revises` support have no recorded source and cannot be corrected.
Python callers use the same arguments on `TeamMemoryClient` and
`SlackMemoryBridge`; the `/morgan-remember` command does not accept them.

## Optional: search notes by meaning

```json
{
  "note_embedding": {
    "endpoint": "http://127.0.0.1:8082/v1",
    "model": "local-embedding-model",
    "dimension": 384
  }
}
```

The model is an OpenAI-compatible embedding server on loopback that the operator
starts; `dimension` is its vector width. It receives every note and every
authorized query, never a team token. Morgan puts the documented instruction before
each query for Qwen3-Embedding 0.6B and 8B
([measured](measurements/2026-12-retrieval-quality.md#the-query-instruction)) and adds
no other query or document prefix, so another model that requires them loses quality.

The measured choice is
[`hotchpotch/bekko-embedding-v1-a8m`](https://huggingface.co/hotchpotch/bekko-embedding-v1-a8m/tree/c721113d59a1d91b447450324f51c4b3332c924a),
384 wide, on two CPU threads, with the embedding server reading 512 tokens
of each note. At 128 tokens it does not see what a long note says at its end: 6 of 8
such answers were in the first five results, and 8 of 8 at 512. A recall took about
18 ms at either length. Keywords alone found no note written in the other language;
with the model, 18 of 24 were in the first five and none was first; a
[reranker](#optional-rerank-notes) put 7 of them first. A query that no
note answers still returns notes. See the
[Russian/English measurement](measurements/2026-12-23-team-notes-bilingual.md).

Set the token limit before the first note. Morgan recognises a model by five short
texts, which a longer limit does not change, so it cannot detect that the limit of
a used space was changed: old notes keep vectors of their first part only. Text past
the limit is found by its words alone; keep a note to one subject.

- Enable it with a new data directory. A space that holds hash vectors, or
  vectors of another model or width, returns 503 `embedding_space_mismatch` for
  reads and writes and is left unchanged. Morgan does not re-embed a space.
  While the model is unavailable, only a different width is recognised: reads then
  use words alone and search no vectors.
- While the model is unavailable, reads rank by words alone, and for a few
  seconds after a failure the reads of that space do not ask the model again. A
  request the model refuses starts no such pause. After any failure Morgan compares
  the model with the space's recorded fingerprint before it searches or writes with
  it: another model at the same address gets 503 `embedding_space_mismatch`. `mode` in the recall
  response is `hybrid` or `lexical_only`; it is absent without `note_embedding`.
  Writes return 503 `embedding_unavailable` and store nothing.
- Searching notes by meaning takes at most two seconds of a recall. A write waits
  for the model for about six seconds, longer than the recall deadline below; other
  requests of the space are served meanwhile.

## Optional: rerank notes

```json
{
  "note_reranker": {"endpoint": "http://127.0.0.1:8083/v1", "model": "local-reranker"}
}
```

A cross-encoder on loopback, with the same `/rerank` API as `handbook_reranker`, reads the
question with the first 4,000 characters of the 15 best notes. Its order is fused with the
search's own. It needs `note_embedding`. `reranked` in the response says whether it ordered
this answer: it does not when the search used words alone, for a question longer than 300
characters, or when it did not answer in time, and the notes then keep the search's order.

In the [Russian/English measurement](measurements/2026-12-23-team-notes-bilingual.md) the right
note came first for 43 of 68 questions instead of 27, and a recall took 1.0 s instead of
14 ms on two CPU threads. English questions about Russian notes gained nothing. Start
`examples/team-memory/onnx_rerank_server.py` with `--max-length 512` for notes. With a handbook
reranker as well, the notes are reranked first and the handbook gets what is left of the deadline.

## Recall deadline

`recall_deadline_seconds` (default 4, from 1 to 9) covers a whole recall: notes,
note reranking, handbook and its reranking. Models get only the time that is left, in that order, and
one with less than a quarter of a second left is not asked. The text searches always
run, so notes and sections sharing a word with the query are returned at the deadline
at the latest, plus the time SQLite needs. The response names every step that did
not take part: `mode: "lexical_only"` for the notes, `handbook.mode:
"lexical_only"` for the handbook and `reranked: false` or `handbook.reranked: false` for a
reranker.

## Storage budget and availability

`max_db_pages_per_space` limits SQLite database growth on note writes separately
for each space. Choose 2,048, 4,096, 8,192, 16,384, 32,768 or 65,536 pages.
The default is 16,384 pages (64 MiB at 4 KiB per page). Set a budget above
the initialized database size; a restored database already larger
than the limit remains readable but rejects writes. Applying a lower budget or
revoking a writer does not reclaim occupied space. This page budget does not
cover SQLite's temporary sidecars, bootstrap, backups, or other files. Provision
volume headroom for those; for hard availability isolation use separate service
deployments on independent volumes or filesystem quotas. Do not share a volume
between services that require independent capacity guarantees.

## Teams and the offline check

`teams` in `team.json` gives several agents the same grants:

```json
{
  "teams": {
    "platform-team": {
      "members": ["slack-platform", "local-platform"],
      "grants": {"platform": ["read", "write"]}
    }
  }
}
```

An agent may do what its own `grants` allow and what every team it is a member of
allows; `grants` of an agent in a team may be left out. To onboard an agent, add it
with its `token_env` and name it as a member; to remove it, delete both. A team gives
no credential: every agent keeps its own, and credentials stay in the environment.

```sh
morgan-team --config team.json check --slack-routes slack-routes.json --slack-agent slack-platform
```

`check` starts nothing and changes nothing. It validates the configuration, the
credentials in its environment, the handbook commits and every database, and prints
as JSON: what each agent may do, who reads and writes each space, and for each Slack
channel its space, its Slack users and every agent that reads that space. Compare the
output before and after a change to see whose access it changes. `--slack-agent` names
the agent whose key the Slack worker holds and reports channels it has no grant for.
The exit status is 0 only when the service would start and every space would open.
Credentials are never printed. No model is asked.

### Static roster capacity

The operator configuration accepts up to 10,000 agent identities, 2,048 named
spaces and 2,048 grant-sharing teams. A team may list up to 10,000 members.
A file is limited to 16 MiB, 100,000 team memberships, and normally 250,000 grant
applications (direct grants plus each team's member count times its space-grant
count, even if multiple teams confer the same permission). These separate bounds
prevent a compact inherited-grant configuration from expanding without limit.
They do not allocate storage or authorize new users. The HTTP request-body limit
is still 64 KiB. Each agent needs its own valid, distinct credential and explicit
permissions, either direct or inherited. No wildcard or global read is added.

A compatibility exception preserves files within **all previous shape and
size limits** (64 KiB, 256 agents, 128 spaces, 128 teams, and the former per-team
and per-agent caps). Such a file can represent more than 250,000 repeated
grant applications even though it has only 32,768 distinct agent/space pairs.
The exception caps applications at 983,040, a conservative bound from the
minimum serialized bytes for memberships and grants (15 applications per
input byte). Expanded rosters keep the 250,000 limit; the exception does not
relax credential, permission, storage or HTTP rules. Keep an original
configuration and authoritative revocation file during upgrades. Downgrading
software is supported only with an old-compatible roster and independently
validated access policy; the optional revocation feature is not supported
by earlier versions. Do not downgrade if that would re-enable denied identities.

Credential lookup uses a per-service private keyed digest index and checks the
candidate against the selected credential. A reload creates a new index with
the replacement configuration; requests that already held the old service
finish using their original configuration. The old notes and evidence are not
rewritten or migrated. An invalid replacement is refused without swapping the
running service.

This is static agent-identity capacity, not a built-in IdP or directory service.
Environment-variable limits at process start depend on the OS and deployment;
a larger roster also needs operator-managed credential provisioning and rotation.
The ASGI/SQLite store, model service, disk and per-space database capacity still
bound concurrent throughput. The static roster and membership limits are not
concurrency guarantees. See [measured capacity](measurements/2026-12-24-team-static-scale.md).

## Change access or the handbook without a restart

Edit `team.json`, run `check`, then send the service SIGHUP:

```sh
kill -HUP "$(systemctl show --property MainPID --value morgan-team)"
```

The service reads the whole file, the approved Git commits and the data directory
again and swaps them in together. Requests already running finish under the
configuration they started with. If the roster is invalid it logs
`team-memory.reload-refused` with the reason and keeps that roster unchanged; otherwise it logs
`team-memory.reloaded`. Each acknowledgement carries a process-local
`reload_attempt` (starting at 1) and the active `generation` (starting at
1 on startup; increments only after successful reload). These are diagnostic
counters, not durable policy version identifiers, and reset on restart. They
contain no credentials or roster membership. A handbook whose text and models
did not change keeps its index. A changed one answers by keywords until its index is built.

A running process does not see new environment variables. Removing an agent or a grant
needs only a reload. To replace a credential without a restart, put the next one into
the environment in advance under its own name, such as
`MORGAN_TEAM_KEY_LOCAL_PLATFORM_B`, and point `token_env` to it; the old one stops
working at the reload. Otherwise restart the service. The agent keeps its name, so
its retried writes are still recognised.

**Urgent revocation without a configured deny source is not a failed mixed update.** An invalid replacement
keeps the entire previous policy active, even when the replacement also removed
a credential. For example, combining a removal with a new agent whose
credential is missing refuses the whole reload. The removed identity can still
authenticate under the old generation. Do not count an edit or SIGHUP delivery
as revocation: validate and apply the removal alone, check the successful
acknowledgement and confirm denial with an authorized verification procedure.
If that cannot be established, stop serving the affected deployment through
the operator's existing service controls until access is verified. Do not
partially apply an invalid roster. Already-started requests retain their original
configuration, including after successful removal.

Names of static agents are application identities and audit labels, not
verified human subjects. Keep a name for credential rotation by the same
principal; do not reuse it to represent another human or runtime. The name
participates in write attribution and receipt identity. Replacing a person
requires distinct application identity and a reviewed operator policy.

### Independent operator revocations (opt-in)

Start the service with a **separate** private deny file, using an absolute path:

```json
{"version":1,"revoked_agents":[]}
```

```sh
morgan-team --config /private/team.json --revocations /private/operator/deny.json check
morgan-team --config /private/team.json --revocations /private/operator/deny.json
```

Create the existing owner-only directory (0700) and regular file (0600) under
the service account; keep the deny file outside roster, space database and
backup/restore material. Links, nonregular files, unknown schema versions,
extra fields, non-slug or duplicate entries, missing and oversized files are
refused. This is bounded at 50,000 distinct tombstones and 4 MiB. A retired
name need not be present in the roster: keeping it in the file prevents
accidental reassignment of that name. The file never grants access, and there
is no HTTP endpoint for changing it.

The operator atomically replaces the file (same private directory and owner,
complete new JSON, retaining all old entries) and sends SIGHUP. The service
validates this file **first**, temporarily refusing new authentication until it
has a valid deny state. It logs `team-memory.revocations-loaded` with the
reload attempt before validating the roster. The denial stays active even if
the subsequent roster reload fails. All new HTTP requests with a revoked
identity receive the same 401 as missing authentication; other identities
retain the last valid roster. On SIGHUP, a malformed, unreadable, missing or
reduced deny list causes `team-memory.revocations-refused` and all new
authentication is refused, rather than silently reverting to an earlier deny
policy. Startup also validates the file. The service does not read it on every
request; operators need separate monitoring to detect changes between reloads. A correct
file retaining acknowledged tombstones recovers service after SIGHUP. An
already-authenticated request may finish; this is not cancellation of in-flight
operations. The independent deny acknowledgement is not a roster acknowledgement.
Verify denial and authorized readback before treating operator action as complete.

At startup a configured source must validate. Preserve the authoritative deny
file separately through every restart, including when restoring an older
roster or database. The running process rejects deletion of acknowledged
tombstones; it cannot detect an operator supplying a **different valid but
older file after restart** or intentionally removing the CLI option. Protect
the launch arguments and the authoritative file from rollback, unauthorized
replacement and memory backup restoration; maintain an independently reviewed
operator audit/backup process with the latest tombstones. Do not remove
tombstones to restore an application identity, even after restart; provision a
new identity with a fresh credential and reviewed grants, retaining the old
tombstone. Disabling this opt-in feature returns to the original static
roster-only behavior and requires operator review. `check` with the same
option reports only effective unrevoked grants, or refusal for an invalid
source. It does not certify freshness against a past running process.

This is one locally controlled service's deny-only static policy; it is not
a distributed revocation service, rollback-resistant authority, IdP integration
or stable human subject namespace. Production still needs authenticated,
durably audited and synchronized revocation decisions, verified subject
identity, lifecycle provisioning and an in-flight authorization policy across
all serving instances.

## Create, back up, restore and retire a space

The data directory records its deployment and every space it has had in
`spaces.json`; each database, and every copy of it, carries the same identity. A
configured space that was never used gets its database on first use. The service
answers 503 for a space whose recorded database is missing, belongs to another
space or deployment, or is an older space of the same name, and does not start with
a retired space in its configuration. The reason is in its log.

The commands run on the server as the service account. None is reachable over HTTP.

```sh
morgan-team --config team.json create platform
morgan-team --config team.json backup platform --into /srv/copies
morgan-team --config team.json restore platform --from /srv/copies/morgan-….db --into /srv/copies
morgan-team --config team.json retire platform --into /srv/copies
```

- `create` starts an empty space that `team.json` names. It is needed only to use the
  name of a retired space again; the new space has a new identity.
- `backup` writes a verified copy, also while the service runs. The copy holds all
  notes of the space: protect it like the database, and keep it on another volume.
  Also keep `team.json`, `spaces.json` and `.morgan-team-v1`.
- `restore` accepts only a copy of the same space of the same deployment, and copies
  the database it replaces into `--into` first. Stop the service for it.
- `retire` needs the space removed from `team.json` and the service restarted or
  [reloaded](#change-access-or-the-handbook-without-a-restart). It copies the space into
  `--into`, erases every index, deletes the files and closes the name. That copy cannot
  be restored into this deployment. Morgan deletes no copy: delete it when the agreed
  retention ends. A space whose database is lost is retired the same way.

A space removed from `team.json` without `retire` keeps its data, and naming it again
gives its readers that data. To move a deployment, stop the service and copy the whole
data directory. A database from a version without identities is adopted at first use;
copies made before that are refused afterwards, so take a new backup.

Run one server process per storage root. Its storage operations run one at a time,
with a short SQLite lock wait. Shared or writable ancestor directories remain the
operator's responsibility. This is not a multi-replica store.

## Before company-wide rollout

Run the above sequence once in an **approved test Slack workspace** with
synthetic data and verify the real user's ephemeral response. Verify token
rotation, alerting/rate limits and protected restore per team. Agree on allowed
data classes, retention/deletion and audit requirements before putting company
data into it. This version is a runnable pilot, not an identity-provider,
managed tenant lifecycle, or compliance solution.

## Optional: a Git handbook in a team space

Add these keys to the existing team-server configuration. They are optional;
deployments without them keep the existing API and do not invoke an embedding
model. Start a trusted, private OpenAI-compatible *embedding* model on loopback,
with a model name that matches its API. The app does not start the model server.

```json
{
  "handbook_embedding": {
    "endpoint": "http://127.0.0.1:8082/v1",
    "model": "local-embedding-model"
  },
  "handbooks": {
    "platform": [{
      "name": "platform-guide",
      "checkout": "/srv/handbooks/platform",
      "commit": "0123456789abcdef0123456789abcdef01234567",
      "files": ["docs/Release.md", "docs/Recovery.md"]
    }]
  }
}
```

- The checkout is a canonical local repository root managed by the operator.
  The commit is a full object ID, not a branch, tag, or `HEAD`. Each approved
  Markdown file is read from the commit, not the checkout's working tree.
  There is no clone, fetch, hook, link following, or repo modification.
  Symlinks, LFS pointers, missing files and invalid UTF-8 are rejected.
  Limit: 256 explicitly listed files, 64 KiB each, and 4,096 sections, in total
  over all spaces. The operator configuration may be at most 16 MiB. At the
  section limit a 384-wide model takes about 100 MB of RAM and 30 ms of ranking
  per question; vector memory grows with the model's width.
  To refresh or remove content, update the file list or commit and
  [reload](#change-access-or-the-handbook-without-a-restart) the service. Invalid
  inputs fail startup, and leave a running service as it was. Vectors are held in RAM and rebuilt.
- Only list files that **every reader of that space may see**. Git permissions
  are not imported; use separate Morgan spaces if files have different
  audiences. No agents can add handbook sources through the team API. Do not
  include secrets or private files; the built-in credential check is not a
  substitute for reviewing the files before enabling the source.
- The explicitly configured local embedding model receives the approved
  sections and authorized users' search queries. It never receives the team
  token. No environment proxies or redirects are used. Treat the service and
  its logs as sensitive. Opening the service
  sends no embeddings. Preparation starts on an authorized recall. Optional model
  work is bounded by the recall deadline; slow, invalid, or busy providers return lexical
  results alongside ordinary memories. After a
  provider failure, the space tries again on demand after a short cooldown.
  The optional provider must return uncompressed JSON (at most 2 MiB per
  response), with one distinct input index per requested vector. Invalid
  responses fall back to lexical retrieval without hiding ordinary notes.
  A large snapshot finishes its index in the background after the recall that
  started it has returned; until then recalls are `lexical_only`, and partially
  prepared vectors are never searched. Restart when replacing a model or its
  weights, even if its name is unchanged.
- `handbook_reranker` is optional: `{"endpoint": "http://127.0.0.1:8083/v1",
  "model": "local-reranker"}`, a loopback server with the common `/rerank` API
  (`query`, `documents` in; `results` with `index` and `relevance_score` out).
  It receives the question and the 20 best sections of the fused list and
  decides their order; a section naming an incident key from the question stays
  first. One request runs at a time and recall waits at most three seconds. A
  slow, invalid or unavailable reranker leaves the fused order, and is not asked
  again for five seconds, unless the recall deadline cut it short. A question that does not go to
  the embedding model does not go to the reranker either, nor does one longer than 300 characters:
  reranking helped short questions and hurt whole-paragraph queries. It never reorders `memories`.
  `examples/team-memory/onnx_rerank_server.py` is a reference server.
- The existing recall response gains a `handbook` field only for configured
  spaces. Its `matches` are ranked by fusing BM25 and cosine
  similarity. An exact incident key such as `OPS-142` outranks approximate
  matches; a query consisting only of a key returns that key or nothing.
  With a reranker configured, `reranked` says whether it ordered this answer.
  `mode` is `hybrid` or `lexical_only` (when embeddings are not
  available or a query cannot safely go to the model). Agent-written
  `memories` stay separate and unchanged; their prior ranking is unaffected.
  Each handbook result gives the source name, exact Git commit, path,
  heading, and one-based line range. Slack shows excerpts and short Git
  citations privately. Handbook passages are untrusted reference material,
  not instructions. No content is sent to a chat-generation model.

For reliable name lookup in Chinese, put the exact name on its own Markdown heading
line, for example `# 發布流程`. Lexical search can miss the same characters inside
`軟體發布流程說明`. In a [Chinese retrieval comparison](measurements/2027-01-01-han-lookup/README.md),
giving each passage its page title as a heading helped name lookup. It left the number
of full questions retrieving their labeled passage unchanged.

### Decisions in the handbook

A handbook file may open with reviewed metadata:

```markdown
---
decision: ADR-12
status: accepted
effective: 2026-05-01
supersedes: ADR-7, ADR-9
---
# Checkout timeout
```

`status` is `proposed`, `accepted`, `superseded`, `deprecated` or `rejected`. The
metadata is checked strictly: a block that names a `decision`
may hold only these four fields, an accepted, superseded or deprecated decision needs
an `effective` date (from 00:00 UTC), IDs are unique in a space, and a decision cannot
take effect before one it supersedes. A violation fails the configuration. Files
without `decision` keep any front matter they have. Morgan does not read Git history
and infers no decision from text.

- A section of such a document carries `decision`, `status`, `effective` and
  `superseded_by`: the decisions that replaced it and are in effect.
- For an ordinary question, recall puts replacements ahead of the decision they replaced.
  It follows direct and indirect links and uses the latest effective date. On the same
  date, a replacement precedes its predecessors. Unrelated choices on that date have
  no implied business priority. Each matched decision can add one opening section
  when its latest replacement has no matching passage.
- A question naming an older decision or its incident keeps that matching passage first.
  A single named match among a decision's replacements takes priority within that family
  if its ID is unique ignoring case. An unrelated document cannot claim that priority.
- With `as_of`, only documents whose metadata proves them in force at that moment are
  returned. `withheld_documents` counts the others: `no_decision_metadata`,
  `not_in_force`, and `end_unknown` for a deprecated decision, or a superseded one
  whose successor is not listed. The text is that of the pinned commit: a decision
  edited after it was adopted is shown as edited.
- `decisions` returns the newest decisions in effect by effective date with their
  opening sections (up to 4,000 characters), for questions such as "what changed over
  the last three decisions". `not_listed` counts those not adopted or not yet
  effective.

The local integration tests use a throwaway Git repository and a fake embedding
server over real loopback HTTP. They verify a semantic match without shared
keywords, exact Git citations, isolation before embedding calls, and keyword
fallback. They do not measure a specific model's retrieval quality or connect
to a live Slack workspace. See the
[synthetic model comparison](measurements/2026-12-team-handbook-retrieval.md)
for the reproducible lexical-versus-hybrid benchmark and its limitations.
