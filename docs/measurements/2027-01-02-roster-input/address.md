# Does a small roster fit in less virtual address space?

Operator reviewers can use this diagnostic to check whether the traced improvement
has a concrete effect under a process limit. We designed it after the two development
runs, before looking at address-space outcomes. It cannot rescue a failed gate.
A failure on B where A succeeds requires review before proceeding to confirmation.

## Controls

Engineers should use [the same drivers and dependencies](protocol.md) in clean
checkouts on Linux and the same two development rosters at rotation 1. Prewrite each
input outside the reader process. Include a padded 16 MiB accepted file and a file
one byte larger. Open the private synthetic file with `TeamMemory.from_file` in a
fresh interpreter without tracing. Check all expected agent names, direct grants
and inherited access or the exact size refusal. Use no network or private inputs.

On CPU 10 run A then B. An independent operator reverses the order. Run each case
with 8, 12, 24, 40 and 64 MiB of additional virtual address space after imports and
synthetic credential setup, once per operator. This brackets the 16 MiB fixed read
and two full buffers, plus headroom. Each disposable process sets only its own soft
[RLIMIT_AS][limit] below its original allowance and restores it before reporting.
Preserve all memory errors, refusals and successes. An unexpected status, mismatched
grant or successful oversized input is a failure. No real service is started.

These are specific process conditions, with no assumptions about typical deployments.
Already allocated arenas can hide some extra demand. This diagnostic measures neither
physical memory saved nor throughput under load.

[limit]: https://docs.python.org/3.12/library/resource.html#resource.RLIMIT_AS
