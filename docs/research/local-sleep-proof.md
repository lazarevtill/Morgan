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

## Coverage and larger project inventories

The receipt's operation counters (`saved`, `no_change`) and per-source
`source_outcomes` use different units. An explicit NOOP references reviewed source
IDs. A source missing from all operation outcomes stays `unrepresented`, not
`no_change`. Protected and no-match operations stay pending; events outside the
cap are deferred to a later run. The read-only command exposes counts, not source
IDs or text. A receipt created before coverage tracking does not invent missing
per-source history. Erasure suppresses the scoped receipt and coverage data.

An empty explicit run does not build a project fact inventory or call the model.
With a nonempty batch and more than 256 current facts, the first bounded step
suggests exact subject/predicate pairs from the authorized evidence without fact
values. This step cannot write. The next step sees current facts only for the
selected pairs, then revalidates exact sources and the current state of those
pairs in the same transaction as writes and accounting. A write outside the
selected pairs, or a changed source or target pair, is refused. Excessively wide
and ambiguous work can remain pending; this is key-level scoping, not a semantic
guarantee that the model named every useful key. The ordinary consolidation path
and its complete-inventory checks are unchanged.

The pilot still requires explicitly selected local evidence and an explicit run.
It adds no always-on importer, timer, or external delivery.
