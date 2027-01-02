# Wiring and running

This guide covers the memory CLI and MCP server. Optional task and owner workflows have
separate contracts in the [decision index](decisions/README.md).

## 1. Install

For development, follow [the virtual-environment setup](../CONTRIBUTING.md). To make the
commands available on your user PATH, an alternative is:

```bash
uv tool install --editable .
```

That installation uses its own environment. It does not install dependencies into your
system Python, and a checkout change changes what it runs. Use a
[pinned, verified runtime](decisions/pinned-runtime.md) for deployment.

## 2. The model server

Morgan uses OpenAI-compatible chat and embedding endpoints. Compatibility depends on the
server's supported request modes, model IDs and embedding dimensions; test them with
`morgan doctor` before capture. Strict native answers additionally need the
[counted llama.cpp backend](decisions/strict-native-context.md).

A typical llama.cpp setup uses separate processes for chat and embeddings:

```bash
llama-server -m /path/to/chat-model.gguf --port 8081
llama-server -m /path/to/embedding-model.gguf --embedding --port 8082
```

Use the model IDs advertised by those servers. Ollama exposes compatible endpoints under
`/v1`; a server that serves both models can use one endpoint. A remote server receives the
text sent for embedding or generation. Choose endpoints you trust.

## 3. Configure

The user file is `${XDG_CONFIG_HOME:-~/.config}/morgan/.env`.
The CLI reads that file, then `./.env`, then environment variables. Later values win.
Morgan's MCP settings read the user file and environment only.

Create the user file without overwriting an existing configuration:

```bash
config_dir="${XDG_CONFIG_HOME:-$HOME/.config}/morgan"
mkdir -p "$config_dir"
test -e "$config_dir/.env" || cp .env.example "$config_dir/.env"
```

Edit it to match your servers. This example assumes separate endpoints and 1,024-dimensional
embeddings; replace the model IDs and dimension with the actual served values:

```dotenv
MORGAN_OWNER_USER_ID=owner
MORGAN_LLM_ENDPOINT=http://localhost:8081/v1
MORGAN_LLM_MODEL=your-chat-model
MORGAN_EMBEDDING_ENDPOINT=http://localhost:8082/v1
MORGAN_EMBEDDING_MODEL=your-embedding-model
MORGAN_EMBEDDING_DIM=1024
```

| Setting | Purpose |
| --- | --- |
| `MORGAN_LLM_API_KEY` | Outbound authentication to the chat endpoint. |
| `MORGAN_EMBEDDING_API_KEY` | Outbound authentication when a separate embedding endpoint is set. |
| `MORGAN_API_KEY` | Inbound bearer token for Morgan's HTTP MCP listener. |
| `MORGAN_LLM_JSON_MODE` | Structured output mode: `json_schema`, `json_object` or `prompted`. |
| `MORGAN_DATA_DIR` | Memory directory; defaults to `~/.local/share/morgan`. |
| `MORGAN_TEMPORAL_DB_URL` | Explicit SQLite URL; otherwise derived from the data directory. |
| `MORGAN_SNAPSHOT_DIR` | Snapshot directory; otherwise `snapshots/` under the data directory. |
| `MORGAN_RECALL_FLOOR_MARGIN` | Optional model-specific relevance threshold; [calibrate it](DIAGNOSTICS.md#calibrate-the-relevance-floor). |
| `MORGAN_EMBEDDING_QUERY_PREFIX` | Text put before a question when it is embedded. Unset: the documented instruction for Qwen3-Embedding 0.6B and 8B when no floor is set, nothing for any other model. Empty: nothing. |
| `MORGAN_EMBEDDING_BACKEND` | `provider` for semantic embeddings; `none` to work without a model server; `hash` for tests. |

Without a separate embedding endpoint, embeddings go to the chat endpoint and use its key.
With a separate endpoint, its key is used instead. The inbound MCP key is independent.

See [.env.example](../.env.example) for retry, timeout, fingerprint and project-classification
settings.

### No model server, or another embedding model

With `MORGAN_EMBEDDING_BACKEND=none`, `remember`, `recall`, `facts`, `evidence` and `forget`
need no server. Recall matches words, not meaning. `morgan doctor` counts the memories without
a vector as `vectors_missing`.

To add vectors later, or to change the model of an existing database, set the endpoint, model and
dimension, stop other writers and run:

```bash
morgan reembed
```

It takes a snapshot, sends the text of every memory without a vector of that model to the
embedding endpoint, and replaces the vectors only once all of them are ready. `--all` embeds
every memory again. A snapshot keeps the vectors it was taken with: after restoring one, set
the settings back or run `morgan reembed`. Refit `MORGAN_RECALL_FLOOR_MARGIN` for a new model.

### Choose a working directory for stdio

If `morgan-mcp` or `morgan-team-mcp` fails to start in a project, check for a
`UnicodeDecodeError`. FastMCP tries to decode `./.env` in the server's working directory.
A project file in another encoding can stop startup even though Morgan ignores that file.

If your client supports it, start the child in an empty private directory outside the project.
Keep the client's working directory unchanged. Do not copy the project's `.env` into the
child's directory. With the Python MCP SDK, pass
`StdioServerParameters(command=executable, cwd=directory, env=server_env)` to `stdio_client`.
Use absolute paths for the executable and directory. Supply the intended server settings in
`server_env` and keep any configured paths absolute, including those for user configuration,
data, SQLite, snapshots or the team token file. A relative path can select a different database.
Python MCP SDK 1.30.0 does not inherit `XDG_CONFIG_HOME` or `XDG_DATA_HOME` by default.
If you use them, set their intended absolute values explicitly in `server_env`.

See the [stdio startup comparison](measurements/2027-01-02-stdio-launch/README.md)
for the Python SDK 1.30.0 checks and their limits.

## 4. Check: `morgan doctor`

```bash
morgan doctor --project demo --json
```

Doctor reads database state without migrations or writes and explicitly probes the model
endpoints. It reports configuration sources, provider status, embedding identity, pending
migrations and scoped counts. See [diagnostics](DIAGNOSTICS.md) for interpretation and
`doctor --vectors` sampling.

## 5. The CLI

Use `morgan --help` and `morgan COMMAND --help` for current arguments. The examples below use
an explicit project so their scope does not depend on the working directory.

```bash
morgan remember "The deployment uses PostgreSQL" --project demo --source user_stated
morgan recall "Which database does deployment use?" --project demo --json
morgan facts --project demo --json
morgan facts --project demo --effective-at 2026-03-01T00:00:00Z --json
morgan evidence SOURCE_ID --project demo --json
morgan context inspect SOURCE_ID --project demo --json
morgan ask "Which database does deployment use?" --project demo
morgan consolidate --project demo
```

Replace `SOURCE_ID` with an actual stored ID. `evidence` accepts up to 32 IDs;
`context inspect` accepts up to 16. Both read an existing database without embedding or
chat calls and refuse cross-project lookup. See the [revision](REVISION_CLIENT.md) and
[inspection](CONTINUATION_CONTEXT.md) contracts for effective time and exact selections.

Capture actual user statements as `user_stated`, tool observations as `tool_observed`,
and agent conclusions as `agent_inferred`. Omitted source is `unknown`. Optional
`--author-id` reports attribution, not authentication. Consolidation uses eligible active
user/tool evidence; unknown captures are not promoted. Replies to `ask` are agent inferences.
Each `morgan ask` continues the project's one CLI conversation; an MCP session has its own.

To correct a stored statement, name it; a second unlinked statement leaves the first current:

```bash
morgan remember "The deployment uses SQLite" --project demo --source user_stated \
  --revises-event-id SOURCE_ID
```

Without `--project`, the CLI uses the enclosing repository name, including linked worktrees,
or `personal` outside one. Repository-derived writes also record the repository's classification,
remote and root; explicit project names do not imply a filesystem location.

When two repositories have the same folder name, a write from the one that is not recorded is
refused and nothing is stored. Another checkout of the recorded remote is the same project. Give
the second repository its own name in the user file, or pass `--project`:

```dotenv
MORGAN_PROJECT_IDS=~/side/api=side-api
```

Memories that both repositories stored before stay in the shared project: Morgan does not guess
which belongs to which.

`morgan recall QUERY --include-personal` searches the project and `personal`. Each result names
its project.

The CLI's `--top-k` and the SDK's `MemoryQuery.top_k` default to eight results. Use a
nonnegative integer. Zero returns no records. A negative limit fails before retrieval.
The MCP tool has its own range of 1 to 20.

Use a focused retrieval question as `QUERY`, preserving names and exact identifiers. Do not
use a whole system prompt or unrelated conversation history as the search string. Morgan
does not automatically discard terms or rewrite the query. Separate unrelated topics into
separate recall calls, preserving their intended scopes.

### JSON scope and recall status

`remember` reports `project_defaulted: true` when no project was supplied and no repository was
found, so the write landed in `personal`. A named project is not an authenticated identity.

`recall` includes `abstained` and `reason`. An empty result is `empty` when the scope has no
eligible results, or `declined` when the configured relevance floor rejects the matches.
Returned matches have `too_few_to_judge` or `no_floor` when that floor did not judge them,
and `null` when they passed it. `keyword_only` is reserved for an unimplemented fallback;
no current path emits it. See [exact evidence and fact protection](MEMORY_GUARANTEES.md#exact-evidence-contract)
for ID lookup fields and source-protection rules.

### Snapshots, restore and migrate

These commands act on the whole database:

```bash
morgan snapshot
morgan snapshot --list
morgan migrate --dry-run
```

A heavy migration requires `morgan migrate` and takes a snapshot first. Restore replaces the
database and requires all users of that file to stop. Follow the
[upgrade and recovery procedure](OPERATIONS.md#upgrade-and-recover) before either operation.
`morgan forget --project NAME` erases that scope and keeps an undo snapshot; retained snapshots
still contain forgotten data.

### Import

```bash
morgan import /path/to/conversations.json
```

Before writing anything, inspect the selected local export:

```bash
morgan import /path/to/conversations.json --preview --json
```

Preview reports counts per destination using the same visibility, split and chunking rules.
It never reads or writes the memory database or invokes a model. It screens recognized
credential-shaped text and reports only counts, not message text or identifiers. Counts assume
a fresh import, not replay compatibility, complete secret detection or verified human ownership.
Preview reads up to 256 MiB of source JSON in memory. See the
[import preview and lifecycle audit](decisions/import-preview.md).

Import accepts an explicitly selected ChatGPT export. It writes to `archive/chatgpt` and
reserves one fifth of conversations in `archive/chatgpt-holdout`; it takes no `--project`.
Import resumes per event. Exact replay skips stored events; changed content under an existing
identity is refused. See [conversation export](decisions/explicit-conversation-export.md).

The import canary checks embedding identity periodically and at completion. A mismatch stops
the run and reports suspect IDs already stored. It does not repair their vectors; replay skips
them. A transient wrong vector between successful checks can escape detection.
`doctor --vectors` samples stored vectors; it is not a complete repair operation.

### Errors and retries

Under `--json`, failures use the JSON error envelope on stdout; diagnostics go to stderr.
Invalid configuration exits 1 without creating a database. Provider failures name the endpoint
and relevant setting, with bounded, credential-redacted excerpts.

Embedding calls retry transient failures within configured budgets: 60 seconds interactively,
600 seconds for import, and five seconds when no connection can be made. Refusals such as
401, 403, redirects and 501 are not retried. Chat calls are single-attempt; partial streaming
output is not replayed after failure.

## 6. The MCP server

The seven tools are `remember`, `recall`, `facts`, `forget`, `ask_morgan`, `evidence`
and `inspect_context`. Pass `project` explicitly: omitting it uses `personal`. `forget` has no
default and needs either `project` or `all_projects: true`. `recall` takes `include_personal` to
search `personal` beside the named project. The configured owner applies to all tool calls.

| Tool behavior | Tools |
| --- | --- |
| Read-only | `recall`, `facts`, `evidence`, `inspect_context` |
| Writes | `remember`, `ask_morgan` |
| Destructive, with snapshot | `forget` |

```bash
morgan-mcp --transport stdio
morgan-mcp --transport http
```

HTTP defaults to loopback on port 8090. A non-loopback bind requires a real `MORGAN_API_KEY`.
For client configuration, transport protection and explicit remote binding, see
[operations](OPERATIONS.md#mcp-clients). No service is installed by these commands.

`recall` and `facts` return bounded results over MCP. `recall` takes `top_k` 1 to 20 (default 8);
`facts` takes `limit` 1 to 200 (default 50), newest recorded first, and reports `remaining`.
For a historical listing set `effective_at` and verify its value in the response.
The [revision guide](REVISION_CLIENT.md) explains how later corrections affect that listing.
A text over 800 characters is cut and marked `truncated: true`; `evidence` returns it whole.
Records keep ID, project, source, author, dates, conflict and support state. CLI `--json`
returns every field and the whole text.

## 7. Teach your agents: `morgan install-skill`

```bash
morgan install-skill
morgan install-skill --mcp-server brain
```

The installer previews its changes and asks before writing. `--yes --json` supports explicit
scripted installation. It writes the packaged usage skill for detected Claude Code, Codex,
OpenCode and Cursor installations, and supports OpenResearch's upload store.

Claude Code settings permit the four read-only tools. Write tools retain their existing
permission boundary. Under Claude Code `dontAsk`, tools such as `remember` remain blocked
unless the owner explicitly permits them. An unrecognized skill or unparseable settings file is left
alone.
Run the installer again after an upgrade. For OpenResearch with a custom data directory,
set `ORX_DATA_DIR`; its sessions need `morgan` on PATH for the CLI fallback.

## 8. Docker

The Compose service publishes port 8090 and mounts `./data` at `/app/data`. Create a local
`.env` beside the Compose file with reachable model endpoints, matching model IDs/dimension
and a real `MORGAN_API_KEY`. Container localhost is not the host's model server.

The image runs as UID/GID 10001:10001, not root, and prepares its own writable data
directory. A bind mount replaces that directory: before the first Compose start,
prepare the host's `./data` directory so this mapped UID/GID can read, write and
traverse it, including any SQLite sidecar and snapshot directories. The image does not
recursively change host ownership. Under rootless Docker or user-namespace remapping,
consult the host UID/GID mapping rather than assuming the numeric ID is identical.
Do not make the data directory world-writable or set the service back to root.

```bash
docker compose build && docker compose up -d
```

The image binds to `0.0.0.0` and refuses startup without the key. Protect the published port
with your network policy. For an upgrade, follow [the recovery procedure](OPERATIONS.md#upgrade-and-recover).
Stop other database users. Keep the current image under a unique tag, then snapshot with
that image before building its replacement. Record the tag printed below and retain the matching
Compose/configuration files privately for rollback:

```bash
(
  set -eu
  morgan_previous_image="morgan-mcp:pre-upgrade-$(date -u +%Y%m%dT%H%M%SZ)"
  morgan_current_image="$(docker compose images -q morgan-mcp)"
  docker tag "${morgan_current_image:?No existing container; identify and tag its image manually}" \
    "$morgan_previous_image"
  printf '%s\n' "$morgan_previous_image"
  docker compose stop morgan-mcp
  docker compose run --rm --no-deps morgan-mcp morgan snapshot
  docker compose build
  # Confirm the bind-mounted data is readable/writable as the replacement's
  # unprivileged user. If not, stop and migrate host permissions deliberately.
  docker compose run --rm --no-deps morgan-mcp sh -c 'test -r /app/data && test -w /app/data'
  docker compose run --rm --no-deps morgan-mcp morgan migrate --dry-run
)
```

The subshell stops on any failed step. Do not continue after a failure. Record both the image tag
and the snapshot's printed container path; retain both. If a failure occurred after the build
started, do not rerun the block from the top: retain the original tag/snapshot, resolve the failure,
and resume only the remaining steps. Review the pending steps before applying
them and restarting:

```bash
docker compose run --rm --no-deps morgan-mcp morgan migrate
```

Inspect the result. Resolve any error or `fingerprint: "unverified"` before restarting:

```bash
docker compose up -d
```

Snapshots remain in `./data/snapshots` unless you override the configured directory. Any override
must point to a mounted volume; files in a one-off container disappear when `--rm` removes it.

For rollback, stop all database users, including this service. Restore using the **new image**,
without a rollback override: it can read the migrated database and the old snapshot. An older
runtime refuses the newer schema before it can take the required before-restore snapshot.
Use the container path printed by the original snapshot, not the host's `./data/` path:

```bash
docker compose stop morgan-mcp
docker compose run --rm --no-deps morgan-mcp morgan restore /app/data/snapshots/SNAPSHOT.db
```

Replace `SNAPSHOT.db` with the saved filename (or use the printed path for a custom mounted
directory). The preview exits 2. Review the database and snapshot it names before confirming:

```bash
docker compose run --rm --no-deps morgan-mcp morgan restore /app/data/snapshots/SNAPSHOT.db --yes
```

Only after restore succeeds, start the old image with the matching prior configuration. Use a
local `rollback.compose.yml` selecting the exact saved image tag:

```yaml
services:
  morgan-mcp:
    image: morgan-mcp:pre-upgrade-REPLACE_WITH_SAVED_TIMESTAMP
```

With the matching prior configuration and restored database:

```bash
docker compose -f docker-compose.yml -f rollback.compose.yml up --no-build -d
```

Keep using the rollback override while the old image is active; a plain `docker compose up`
selects the newly built image. Do not prune the saved image or snapshot until rollback is no
longer needed.
The [dependency audit](measurements/2026-11-dependency-audit.md) records the image's known
unresolved findings; a pinned base image is not a claim of zero vulnerabilities.

## 9. Consolidation on a schedule

Morgan does not schedule consolidation. An owner-managed scheduler can invoke
`morgan consolidate --all-projects --json` with an absolute executable path and explicit
configuration. That command sends eligible memory text to the configured model endpoint.
Account for logs, failures and the per-project consolidation switch in the surrounding job.
