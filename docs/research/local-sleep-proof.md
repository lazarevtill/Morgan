# Explicit local sleep pilot

On this proof branch, `sleep_cli` is opt-in. It does not read a conversation archive,
run nightly, or send messages. Run it as the trusted local Morgan user and point
the existing CLI configuration at a disposable database before trying it. Scope
is explicit; the CLI does not infer ownership from text.

```sh
python -m morgan_brain.sleep_cli enqueue --user demo --project pilot --event-id event-1
python -m morgan_brain.sleep_cli run --user demo --project pilot --run-id pilot-1 --cap 10 --apply
python -m morgan_brain.sleep_cli preview --user demo --project pilot --run-id pilot-1
```

`enqueue` only admits existing, eligible evidence in the named scope. Repeat
`--event-id` for multiple inputs; `requested` and `enqueued` differ for duplicates
or ineligible records. `run` may submit eligible selected evidence to the model
configured for Morgan; only use an endpoint approved for that data. A run ID is scoped
to one owner/project; reuse it after an interrupted run to reconcile the result
rather than starting over. A completed ID returns its saved accounting. The next
batch uses another ID. Preview opens the existing database read-only without a model,
shows counts only, and returns `receipt: null` if that run has no committed result.
A local preview is not proof of external delivery or semantic coverage.
