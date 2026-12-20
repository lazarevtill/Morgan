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
