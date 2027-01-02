# Before generating an answer

For chat maintainers, test whether a turn already invalidated by database maintenance
can skip its answer request without changing successful replies, refusing a recoverable
read or weakening [atomic persistence][atomic]. Main is
`d046439ec52519357627ae08ec51989b933b0056`. The service in this study is a local fake.
There is no live model, inference charge, personal database or external endpoint.

## Decisions to make before the run

Reviewers can use [the global erasure contract][erase] to distinguish this question
from [the direct recall control](reads.md). An explicit forget of even an empty project
invalidates storage for the entire database. Reembedding also advances the generation.
A retry of the read can succeed, yet this chat turn still cannot commit.

- **A** runs unmodified main. **B** checks the original generation through the gate once
  immediately before generating a default answer or after successful strict packing.
  Retain all checks under the write lock. Skip the model-free conflict path.
- Simpler alternatives are to keep A or check just after recall. A post-recall check alone
  misses erasure during strict counting. Record how many target requests that would miss.
  Do not cap direct reads, retry user intent, hold locks across awaits or add a setting.
- Reject a new answer call on any previously invalidated target, a missed controller
  operation, an altered supported reply, prompt, provenance, count sequence or scope,
  a changed prior refusal, any partial write, a failed explicit recovery or a changed
  direct read. An interruption remains an operational error with explicit retry for
  ordinary callers, or `store_interrupted_by_forget` with empty IDs for `ask_evidence`.
  The explanatory prose may name the interrupted operation.
- Check generation only after successful preparation. This intentionally leaves strict
  template and token counts unchanged, including recounts of already selected evidence.
  A skipped call cannot produce a hypothetical provider error. The check cannot cancel
  work in flight, retract earlier payloads or close a race after the check.

## Frozen chat schedules

Reproduction engineers should use CPython 3.12 on Ubuntu WSL2 with SQLite 3.45.1,
sqlite-vec 0.1.9, one numerical thread, hash seed 0 and a fixed UTC clock. Seed a matching
source, prior session history, another project and an unrelated owner with an overlapping
history key. Use two gates on two connections to one fresh temporary file. The controller
captures its data version before each verified temporary snapshot and uses it as
`unchanged_since` for the erasure. Never await model work inside a transaction.

Development uses English, seed 1729, `ask` and `ask_evidence`. Confirmation uses Russian,
seed 7919, distinct identifiers and insertion order, `ask_with_provenance` and
`ask(strict_context=True)`. Use model `fake`, four-wide fake embeddings, a deterministic
count of the entire test template, a cited answer and a 10000 / 32 / 7 total, output and
safety token budget. For forced trims, set the second count to 10000. The third fits after
history drops. No live template accuracy is implied.

| Phase of one committed forget | Default | Strict | Expected on A → B |
| --- | ---: | ---: | --- |
| Query embedding, each of four scopes | 4 | 4 | 7 generations → 0, one strict missing evidence |
| Base count, each scope | 0 | 4 | 3 → 0, one strict missing evidence |
| Fitting packed count, each scope | 0 | 4 | 4 → 0 |
| Final fitting recount, each scope | 0 | 4 | 4 → 0 |
| During oversized second count, selected scope | 0 | 1 | 1 → 0, third count still runs |
| Already inside answer, first or second store embedding, selected scope | 3 | 3 | 6 → 6, all interrupted |
| Stable, no maintenance | 1 | 1 | 2 → 2, both saved |
| Malformed or exhausted final count with erasure | 0 | 2 | 0 → 0, prior errors preserved |

Cross the selected project, sibling, unrelated owner and empty project where indicated.
The 31 cases in each panel include 19 answerable interruptions before dispatch. In both
revisions, only a forget during query embedding needs a second query embedding. Count
logical requests by stage. The primary metric is answer dispatches on the 19 targets.
Require 19 → 0 for each panel and each of three fresh paired repetitions. Report the six
later interruptions, supported answers and earlier refusals separately. Do not pool
repetitions as extra cases. Stop before confirmation if any development gate fails.

## Storage and cost gates

For lifecycle reviewers, compare requested evidence, ordered session history and new
turn rows before and after reopen. Verify no attempted turn persisted on a failure,
no other scope in any request, exact surviving source identities and correct author and
origin on both successful turn rows. Retry explicitly with a new request after reopening,
restoring a new source through the gate if needed. Exercise cancellation, counter and
provider errors, rollback, compatible and incompatible reembedding and conflict replies
as separate regression controls. A failed guard never excuses a storage regression.

For performance reviewers, allow at most one extra generation read per answerable stable
turn and none on a conflict reply. Measure complete stable turns with fresh, independently
seeded in-memory databases outside the timer. Include recall, counting if applicable, fake
answer and atomic persistence. Each process runs eight warmups then 64 timed turns per
mode. Use eight alternating AB/BA fresh process pairs per operator on logical CPUs 4 and 9
of the same Ryzen AI MAX+ 395 host. Serialize these trials. Record CPU and elapsed mean,
p50, p95 and p99 using nearest rank. Resample the eight paired blocks 10000 times with
seed 213 for a 95% interval on the median of the p95 deltas.

Veto a repeatable stable-turn p95 elapsed slowdown exceeding **both 10% and 100 µs** in
the paired medians for a mode on both CPUs. This requires a relative and a material
absolute increase (one second per 10000 turns at that boundary). Publish isolated
overruns, both CPU results and intervals. These are local overhead controls. Field
frequency, actual model latency, monetary savings and an atomic send guarantee are unknown.

Freeze code, manifest and hashes before development. Use one CPU per operator, under
512 MiB RAM and 50 MiB scratch per run, ten minutes per panel and no GPU or downloads.

[atomic]: ../../decisions/atomic-chat-turns.md
[erase]: ../../decisions/0010-prepared-store-erasure-generation.md
