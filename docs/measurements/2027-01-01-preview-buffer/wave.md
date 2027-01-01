# Import preview decision

Maintainers can use this continuation of the [research ledger][previous] to see what
earned a change to [#218][pr]. The [earlier decisions][earlier] remain specific to
their revisions. No user data, model or provider was involved.

| Hypothesis | Owner | Baseline | Candidate | Dataset | Quality delta | Cost delta | Security | Independent reproduction | Decision | Evidence | Next step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bounded reads with early release fix address-space failures and reduce ASCII peak | Import | A at 9226100f, C at ae2b3fa9 | E at 420b4a80 | Two synthetic panels, five runs | 30/90 to 90/90 correct constrained reports vs A, ties C | 30.62–30.71% lower 8 MiB peak vs A and 31.95–32.04% vs C | All guards passed, no database writes | Both panels passed independently on CPU 9 | ACCEPT | [Results](README.md) | Review this revision and CI before merge |
| Early release alone suffices | Benchmark | E | One capped read, early release | 1 KiB and 8 MiB ASCII | 0/10 constrained diagnostics vs 10/10 | Same reduced-cap peak | One read cannot handle arbitrary short reads | Failed both panels on CPU 9 | REJECT | [Control](confirm-9/controls.json) | Retain the loop |
| The saving transfers to every JSON shape | Review | C | E | Escapes, literal non-BMP, one large field | Same reports | No saving on literal non-BMP | No resident-use veto | Repeated at both seeds | REJECT | [Counterexamples](README.md#allocation-and-counterexamples) | Limit the claim to measured inputs |

## Dependencies and next questions

Research engineers can use these links to verify what was fixed before implementation.
The [design][design] preceded the [generator][generator] and product. The scorer and
heads were [frozen][driver] before the first run.

```mermaid
flowchart LR
    Archive[Earlier failed latency gate] --> Design[Freeze new allocation rules]
    Design --> Inputs[Freeze two sets of inputs]
    Inputs --> Reader[Release before parsing]
    Reader --> Dev[Development on CPUs 4 and 9]
    Dev --> Held[Confirmation on CPUs 4 and 9]
    Held --> Replay[Repeat confirmation on CPU 4]
    Replay --> Review[Review code and raw receipts]
```

1. Measure the cost of sorting keyword matches when most records are out of scope.
   Reject any change to eligible IDs or rank behavior. Keep the current query if the
   available time falls short of the whole-request threshold.
2. Defer a larger import trial until there is a reason to measure a higher memory
   ceiling. The 8 MiB workload cannot justify predictions about a full 256 MiB export.
3. Keep generated answer quality separate. No retrieval, model or disclosure change
   follows from allocating less memory during preview.

[previous]: https://github.com/lazarevtill/Morgan/blob/d7b912d4bbd5e386964baeef1bdb6f665d617099/docs/measurements/2027-01-01-quac-abstention/wave.md
[pr]: https://github.com/lazarevtill/Morgan/pull/218
[earlier]: ../2027-01-01-import-preview/README.md
[design]: https://github.com/lazarevtill/Morgan/commit/a833e1a69077dacd902e4167b70a93caf5803daa
[generator]: https://github.com/lazarevtill/Morgan/commit/7c11f37cce4a362a5758b0bf35f7304f14a31c93
[driver]: https://github.com/lazarevtill/Morgan/commit/b1d6041ef680b1ee651b1f463ec7b3c3fa32d16b
