# Morgan Team Memory

A separate, opt-in service for facts explicitly shared by Slack and local agents.
A space is a named access boundary with its own database, not a Git folder or a
label the caller can use to bypass authorization. Agents never receive the
legacy single-owner MCP token.

## Two-minute demo (no Slack or model credentials)

From an isolated checkout, with Python 3.12:

```sh
python -m pip install .
python examples/team-memory/demo.py
```

The demo starts the actual HTTP service on a random loopback port with three
fresh credentials and a temporary database directory. The Slack bridge writes
through a **simulated, verified** channel/user context. A separately
authenticated local CLI retrieves the exact note and its writer, then writes a
second note that the Slack bridge reads back. The other
team receives HTTP 403 for both read and write, and sees none of the note while
searching its own space. The same delivery is replayed without adding a second
record. An unregistered Slack channel is refused before any HTTP call.
All data and keys from this demo are disposable; it does not connect to Slack.

## Run a private test workspace

1. **Access policy.** Copy [team.json](../examples/team-memory/team.json).
   Assign one agent identity per runtime, and list its exact space grants:
   `read`, `write`, or both. No wildcard/default space or implicit extra
   permissions. If separate Slack teams should not share memory, deploy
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
   database, or config alongside it. Use a protected backup per space; treat it
   as access to that space's full contents. The database is bound to its space
   and will refuse to open in a different one. Use a fresh directory for this
   pilot rather than importing a personal or earlier draft database.
3. **Local agents.** Set `MORGAN_TEAM_URL` to the trusted HTTPS origin (literal
   loopback may use HTTP) and `MORGAN_TEAM_TOKEN` to this agent's key.
   The token never belongs in a model prompt, Git, Slack, or command arguments.

   ```sh
   printf '%s' 'Orion release Thursday' | morgan-team-client --space platform recall
   printf '%s' 'Vega change Friday' | morgan-team-client --space platform remember
   ```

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
   `/morgan-remember Orion release approved for Thursday at 15:00 UTC`, then
   `/morgan-recall Orion release`. Results and denials go to the invoking user,
   not the channel. Use these commands at channel level, not inside a thread.
   The stored writer is the Slack agent, not the individual Slack user.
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
| Remember | `POST /v1/spaces/{space}/remember` | `{"text":"…","request_id":"optional-stable-id"}` |
| Recall | `POST /v1/spaces/{space}/recall` | `{"query":"…","limit":5}` |

Both use a per-agent bearer credential. `request_id` makes write delivery
idempotent per space and authenticated agent: same text returns the same ID;
different text with the same ID returns 409 and leaves the first record intact.
Read and write grants are independent. Invalid credentials receive 401;
unauthorized or unknown spaces receive the same 403. Authenticated writer
identity comes from the server, not the body. The team API has no cross-space
search, public access, delete/forget, model execution, or policy-modification
endpoint. An operator changes grants or revokes a token by editing the deployment
config/secrets and restarting the server.

Team memory uses Morgan's retrieval core with the built-in deterministic
embedding backend and text index. It requires no LLM or external embedding
provider and never imports personal memory. Results are retrieved notes, not
validated facts or agent instructions; the requester must check the source and
should treat every note as untrusted input. The workspaces are isolated at the
service/application level and kept in separate SQLite files, not isolated from
the host administrator or the process owner. Do not use one service for parties
that require independent administrator or runtime boundaries.

## Before company-wide rollout

Run the above sequence once in an **approved test Slack workspace** with
synthetic data and verify the real user's ephemeral response. Verify token
rotation, alerting/rate limits and protected restore per team. Agree on allowed
data classes, retention/deletion and audit requirements before putting company
data into it. This version is a runnable pilot, not an identity-provider,
managed tenant lifecycle, or compliance solution.
