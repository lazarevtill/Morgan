# Cancellation during model cleanup

Maintainers can use this finite check to decide whether an existing local model session honors
[its shutdown contract](../../decisions/bounded-model-cycle.md). The owner-loop STOP test
reported [a retained lock][job]. In a pilot the same assertion failed twice in five attempts on
both [main][base] and [the unrelated handbook patch][handbook]. This motivates the check.
The pilot cannot identify the interleaving in CI.

## Hypothesis and boundary

Reviewers should compare `d046439ec52519357627ae08ec51989b933b0056` with one change to
`managed_model`. Current [shielding][shield] can leave the caller cancelled while cleanup runs.
Test whether joining the existing launch and shutdown through cancellation keeps the supervisor
lock and socket directory alive until cleanup completes. Do not change guardian signals,
deadlines, lock protocols, STOP, approval, input, scheduler behavior or retry policy.
No service, remembered content, real model, network endpoint or external authority is involved.

## Required observations

Validation engineers should freeze the synthetic harness before testing a product change.
Use isolated POSIX workspaces, real locks and events to delay simulated process creation,
readiness or shutdown. Compare the identical cases in clean checkouts.

- Check ordinary exit, body error, STOP, a child already exited, launch failure and cleanup
  failure. Include cancellation with launch pending and while shutdown is already running.
  Repeat cancellation on separate event loop turns. Cover both error and normal unwinding.
- While blocked on cleanup, require the caller to be pending, its supervisor lock held and
  the temporary directory present. Do not poll for locks after return. A failed launch
  gets no shutdown. A successful launch gets one. Require cancellation to propagate after
  successful cleanup and real errors to remain observable. No detached tasks may remain.
- Reserve real synthetic-process tests for confirmation. Run the unchanged model-cycle,
  owner-model and owner-loop suites. Repeat the existing STOP, shutdown and expiry cases
  five times per arm each. Keep the eight-second test deadline, immediate lock assertion,
  attempt marker and no-proposal checks. Record all failures. No retry to turn a miss green.

## Decision

Use exact outcomes for this bounded matrix. Require a deterministic premature exit on main,
all deterministic checks passing on the candidate, independent reproduction at its exact
revision and no candidate integration failures. Stop on any new lifecycle or integrity error.
Repeats on one host cannot estimate production incidence or prove the cause of the CI failure.
Budget one CPU, 512 MiB RAM, 64 MiB scratch and ten minutes per run. Use CPython 3.12
and offline local fixtures only. No change to unrelated task execution is proposed.

[job]: https://github.com/lazarevtill/Morgan/actions/runs/53113311305/job/164471875850
[base]: https://github.com/lazarevtill/Morgan/tree/d046439ec52519357627ae08ec51989b933b0056
[handbook]: https://github.com/lazarevtill/Morgan/tree/be0e3015211d45d71efd1760e6e0cc13f27e4b83
[shield]: https://docs.python.org/3.12/library/asyncio-task.html#shielding-from-cancellation
