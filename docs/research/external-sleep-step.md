# Morgan local sleep step over stdin/stdout

An external runner can invoke Morgan as a subprocess. This transport accepts one
UTF-8 JSON document (up to 64 KiB), then EOF. It emits one versioned JSON envelope
on stdout. Treat stderr as diagnostics, not protocol. Only use a Morgan-configured
local worker and model endpoint approved for the named workspace.

Example in a disposable environment:

```sh
export MORGAN_DATA_DIR="$(mktemp -d)"
export MORGAN_EMBEDDING_BACKEND=hash
python -m morgan_brain.sleep_step_cli --apply <<'JSON'
{"schema_version":"morgan.sleep-step.v1","action":"run","user_id":"demo","project":"pilot","run_id":"pilot-001","event_ids":[]}
JSON
python -m morgan_brain.sleep_step_cli <<'JSON'
{"schema_version":"morgan.sleep-step.v1","action":"preview","user_id":"demo","project":"pilot","run_id":"pilot-001"}
JSON
```

Replace the empty array only with existing evidence IDs authorized for that
explicit owner/project. The request cannot supply an endpoint, access token,
source content, or filesystem path. Replays should use the same run ID and exact
request, not a new run ID after an interrupted process. A preview is read-only
and never initializes or invokes the model. This command does not schedule work
or deliver a heartbeat externally.

Exit status 0 means the step returned an `ok` envelope. Status 2 means transport
or authorization-flag refusal (invalid arguments, malformed/schema-invalid input,
oversize request, or missing `--apply`). Status 3 means the runtime or scoped
step failed. Callers should inspect `error.code`, not parse stderr or infer a
commit from an exit code alone. The output does not echo inputs or include source
content; only aggregate receipt counters are intended for the caller.

## Discover the contract

```sh
python -m morgan_brain.sleep_step_cli --schema > morgan-sleep-step-v1.json
```

Schema discovery does not read stdin, open a database, or construct a provider.
Pin the worker version and use the request and response definitions for your
client. Do not assume that field-level JSON Schema replaces transport and
runtime checks: Morgan rejects duplicate JSON keys and IDs that collide after
trimming. The byte limit applies to the actual UTF-8 document.

A trusted operator can request `"action":"abandon"` with the original scope and
operation ID, no manifest, and `--apply`. This fences any pending in-flight
commit without invoking a model. It retains previously admitted events and
cannot roll back an already committed receipt. An abandon attempt after commit,
against an unknown ID, or after abandonment returns `not_pending`. That is
not a claim about which case occurred; preview the original ID if needed.

## Integrate it into an existing worker

1. Resolve the authenticated owner and project in the host. Accept event IDs only
   from the host's authorized ingestion and selection, not from arbitrary model
   output or a caller claiming a different owner.
2. In the host journal, reserve a **unique operation ID** for this exact stage
   occurrence and persist its request before spawning Morgan. A session/thread
   ID alone is not a suitable operation ID. Pass the request over stdin with a
   fixed argv (no string interpolation or shell). Keep retries and timeouts in
   the host. On a timeout, assume the worker may have committed.
3. Recover in a new process using `preview` for that journaled operation. A
   receipt means the local transaction completed. If `preview` reports
   `not_found` in the expected database, retry only with the persisted manifest
   and the same ID. Stop on `step_unavailable` and verify the database path
   before retrying; a fresh database is not recovery. A preview by ID does not
   prove a new request has the same manifest; the `run` action checks that.
4. Treat `saved`, `no_change`, `pending`, `deferred`, `excluded`, source
   dispositions and admission counts independently. Partial coverage, exclusion,
   and erasure redaction are not success for every input. A new pass needs fresh
   authorization and a new ID. If desired, schedule a heartbeat separately
   from the receipt with its own delivery journal and permission check.

This works as a framework-independent process adapter (local agent, graph node,
or job worker) with access to the **same persistent Morgan database and scope**
across attempts. A transient container must mount the same data directory on an
appropriate local filesystem. The process is not a graph checkpointer, HTTP
service, scheduler, or Telegram sender. A downstream notification may fail
after a successful write; retry the notification separately, never rerun memory
consolidation because delivery failed.

## Operator recovery for a legacy queue

`manifest_conflict` means the operation ID belongs to another manifest or
entry point; do not overwrite the host's journal or change the request and retry
under that ID. `backlog_unclaimed` means the new manifest omits runnable work
already admitted for that project. Review those IDs with the trusted producer.
Start a fresh request only after the scope and complete manifest are authorized.
The adapter never silently adds omitted IDs.

`backlog_over_limit` means more than 500 runnable events are already present,
usually after legacy enqueue batches. There is no valid v1 manifest for that
state. Stop legacy producers for the scope before migrating. Only when the
operator is authorized to process **all existing admitted work** in that scope,
run a bounded legacy pass against the same database, with its own migration ID:

```sh
python -m morgan_brain.sleep_cli run \
  --user demo --project pilot --run-id migration-001 --cap 30 --apply
```

This path rechecks current evidence and shows at most 30 eligible events per
pass. After an interrupted migration pass inspect it with legacy `preview`,
then reuse the same pass ID if retrying. Keep serial passes bounded, use a
new ID only for the next pass, and stop if the queue is not making progress.
Once the remaining authorized runnable IDs fit into one manifest, resume the
external step with exactly those IDs. If the operator cannot establish approval
for the legacy scope, stop and reconcile with the source of queue admissions;
do not edit SQLite directly or broaden the scope to make migration pass.
