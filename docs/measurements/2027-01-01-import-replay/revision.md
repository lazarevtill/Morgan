# Avoid constructing a second proposed event for exact replay

Maintainers can use this registration to check a revised import path.
The [first trial](protocol.md) caught all 72 shortened turns on development
on both platforms. B at `5add6e1f` also crossed a registered cost limit.
It is rejected. Keep all observations. Confirmation remains sealed.

## The failed block and the follow-up

Performance reviewers should separate the original [timing](B-cost-4.json)
from the follow-up attribution. Mean paired CPU cost on 128 exact replays rose
by 38.48% and 114.02 microseconds per message at the median. All eight B
workers had a large sample at index 120, 121 or 122 (zero-based).

One additional worker per arm on CPU 9 recorded CPython collection events
while replaying the same inputs three times. Generation 2 ran at index 120
in [B](gc-B.json) and 137 in [A](gc-A.json). It consumed about 96% of the
CPU time of those two calls. There were no such callbacks in the original
timed workers. This suggests a sensitivity to the length of the measurement
window. It cannot identify the cause of every original spike. Do not turn
off collection, force it, change thresholds or remove samples.

## Revised candidate C

Import reviewers should compare the validated stored event directly with
the expected project, role, author, explicit source time and conversation.
On an exact match the importer currently constructs a proposed `Memory`
and discards it. Avoid that construction and the unused working-directory
lookup on replay. Keep the real gate read, checks on the actual persisted
record, source identity, whole-turn screening before the first changed
piece, and every erasure fence. A new or changed piece must still go through
the normal fully validated proposal and the gate. Keep B's continuation check.

The data contract concerns the export and stored events. Resolving the
current working directory can fail after directory removal. Replay needs
no new location label. New writes still require their current location.
Keep timestamp errors and field ordering deterministic. No storage, ID or
model change is proposed.

## Required decisions before confirmation

Reproducers must apply the **same** 288 cases, guard fixtures and all
[original vetoes](protocol.md#cost-and-decision). Use the frozen
[cost driver](cost.py.txt) unmodified on CPU 4. Require an independent
repeat on CPU 9. Test C versus main. Proceed only after a clean development
panel on Linux and Windows. Repeat all gates for C even if B already passed
them. A failure keeps confirmation closed.

On each CPU also measure a separate uninstrumented 384-call exact-replay
control with the same preparation, eight warmups, the same 128 files in
the same sequence repeated three times, and eight alternating process pairs.
Use [extend.py.txt](extend.py.txt) to generate the long driver from the
original. No resume cases in this control. Keep the same absolute and
relative veto for mean and block p95. Both lengths must pass on each CPU.
This makes a moved boundary spike harder to mistake for a saving. A pass
means only that the measured overhead is acceptable on these fixtures.

Keep the original resource caps per run. Independent runs use separate
checkouts and sequential CPU measurements. No attempt to improve a failed
score by repeating it or replacing a worker is allowed.
