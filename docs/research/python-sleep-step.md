# Python adapter for the local sleep step

Use this adapter if the orchestrator already owns the trusted, authorized Morgan
application context. Do not accept the owner/project straight from arbitrary
model output. Resolve them at the orchestration boundary, authenticate the caller
there and admit only previously ingested, scoped evidence IDs.

```python
from morgan_brain.sleep_runner import SleepRunner
from morgan_brain.sleep_step import SleepStep, SleepStepRequest


async def run_memory_stage(app, authorized_owner, authorized_project, stable_job_id, event_ids):
    # The connection, gate and consolidator must belong to the same application context.
    step = SleepStep(SleepRunner(app.conn, app.gate, app.consolidator))
    request = SleepStepRequest.model_validate({
        "schema_version": "morgan.sleep-step.v1",
        "action": "run",
        "user_id": authorized_owner,
        "project": authorized_project,
        "run_id": stable_job_id,
        "cap": 30,
        "event_ids": event_ids,
    })
    envelope = await step.execute(request)
    return envelope.model_dump(mode="json", exclude_none=True)
```

Keep the request and job identity on the caller side before invoking Morgan.
After an interrupted worker, inspect with the same owner/project/run ID and
`action: "preview"` (without a manifest or cap). If no committed receipt is
available, retry the **same** run ID with the same manifest and cap. Do not
allocate a fresh run ID merely because a connection failed. For a genuinely new
run, supply a new ID. Include explicitly authorized deferred queue work if you
intend to drain it; separate unrelated queues with different projects.

A successful envelope means the local receipt is available, not that every event
became a fact. Inspect `source_outcomes`, remaining work, redaction and admission
counts before reporting completion. Never treat a receipt as authorization for
a send, as delivery to a person, or as proof of semantic entailment. If a
provider permanently cannot finish a still-pending run, a trusted operator can
submit a request with `action: "abandon"` and the same owner, project and run
ID (no manifest or cap). This fences pending in-flight work and retains queued
IDs for an authorized continuation. It cannot undo a committed run. See [the stdin/stdout transport](external-sleep-step.md) for callers in
another process or language.

For an evaluation-only comparison of a second model reviewer, see
[the synthetic paired benchmark](sleep-critic-evaluation.md). It is not part of this SDK.
