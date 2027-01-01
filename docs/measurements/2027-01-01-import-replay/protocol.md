# Can a shorter turn pass for an unchanged import?

Import maintainers can use this registration to test the [replay contract][adr]
against [main][base]. Morgan splits long text before storing it. A source turn
can lose one or more trailing pieces while every remaining piece keeps its
identity and content. The current loop visits only pieces in the new file.
Test whether the importer reports success and retains the omitted text
without flagging the change.

## Acceptance and limits

Reviewers should first reproduce the defect without changing any product file.
For a replay of one nonempty visible turn, require `EventIdentityConflict`
when an imported continuation survives after all the supplied pieces. The
diagnostic may name `content` only for a pure truncation. No message text,
user, ID or tail detail should appear in that diagnostic. Keep the original
evidence unchanged. No new row, deletion, embedding or canary call is allowed.

The minimal candidate is one extra owner-scoped gate lookup of the first
omitted deterministic identity, only after a full replay. Require a matching
project, import origin and compatible session (the same conversation or
empty legacy session). Keep the original validation, credentials, transaction,
erasure and replay callbacks. Do not change split boundaries, IDs, schema,
search visibility or preview. A new completed-message manifest would require
a separate design, migration and compatibility study.

A prefix alone can reflect an interrupted import. Accept later completion.
Do not infer a deletion from a missing, filtered or empty turn. The proposed
check cannot distinguish an append from an interrupted prefix, notice gaps
past a missing next piece or reconstruct whitespace removed by the splitter.
The importer has no atomic whole-export write. Earlier committed turns remain.

## Frozen functional panels

Benchmark engineers should freeze a fixture manifest with source and piece
digests, IDs, explicit times, project assignment and expected counts before
testing. Generate only synthetic JSON and disposable file-backed databases.
Use a deterministic recording fake embedder and the real gate and importer.
Use development seed 49721 and confirmation seed 86143. Vary IDs, script,
lengths and whitespace between panels. Reserve all confirmation results
until the unchanged and candidate development runs meet their gates.

Cross user and explicitly final assistant, archive and holdout conversations,
and four-piece turns cut at 6,000 characters by hard cuts, spaces or paragraph
breaks. Verify the expected cuts for each prefix before executing. Run both
immediately and after close and reopen. This gives 24 groups of 12 cases
per panel, 288 total. Use a fresh starting history for incompatible cases.

| Input per group | Cases | Expected |
| --- | --- | --- |
| First one, two or three complete pieces | 3 | Refuse content change |
| Shorten within a piece, edit a middle piece, change known session | 3 | Preserve refusal |
| Exact turn, exact from a new directory, same text with new message ID | 3 | Two exact skips and one distinct import |
| Interrupt after each of the first three pieces and resume original | 3 | Store just the suffix |

Check the database serialization and total change count before and after
each refusal and exact replay. Check stored ID, text, owner, author, role,
event time, session, project and available indexes. Count calls and inspect
the final imported set for new and resumed cases. Record every mismatch.
Require **288 of 288** on both panels, including all 72 complete-prefix
conflicts per panel. Each accepted false replay violates the contract, so
no average improvement can compensate for an incorrect case. The units are
controlled examples with shared structure. They imply no field failure rate.

## Independent checks

Correctness reviewers should test a real offline CLI, legacy attribution,
unrelated suffix IDs (other user, project, origin or known session), a
long and short duplicate in one export, a subsequent turn after a refusal,
unchanged skips, exclusion of hidden turns and erasure during replay.
Verify that the original suffix is still searchable. Include an independent
operator on the same pinned revision, Windows and Linux, and use existing
tests of credentials, forget, canary failure, changed roles and source time.
Do not send a source to a provider or consult a personal database.

## Cost and decision

Performance reviewers can test the tradeoff on Linux CPython 3.12.3.
Allow at most one additional indexed identity read per fully replayed turn.
No additional model call or write is acceptable. Use eight alternating
AB/BA pairs of fresh processes, each pinned to one CPU. Include eight warmup
messages per workload and time 128 one-piece exact replays and 32 four-piece
resumptions from the first two pieces. Use synthetic files and prebuilt
prefixes. Measure one whole import call per message, keeping setup out of
timing. Record per-call process CPU time and elapsed time. Report p50,
p95 and p99 and paired mean CPU cost per message. Use nearest-rank percentiles
for calls and 10,000 paired block resamples, seed 301, for the median relative
change interval. Reject a median paired increase in mean CPU cost or block
CPU p95 above **both** 10% and 100 microseconds per message on either workload.
The absolute guard limits added CPU work to about one second per 10,000
messages, while allowing small relative variation on short reads. Do not
interpret a fake embedding time as a real model estimate.

Use one CPU per operator, 512 MiB RAM, 100 MiB temporary files and 15 minutes
per run. Use no GPU, downloaded model, untrusted external code, real export,
credential or paid inference. Stop on an integrity regression. Repeat the
frozen functional checks independently. A failed performance gate requires
revision or rejection before promotion.

[base]: https://github.com/lazarevtill/Morgan/tree/d046439ec52519357627ae08ec51989b933b0056
[adr]: ../../decisions/explicit-conversation-export.md#replay-and-search
