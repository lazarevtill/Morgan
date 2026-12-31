# Peak Python memory during fact recall

This protocol gives maintainers a separate test of how many full records Morgan needs to
allocate during recall. It compares only main `7fba46a7cb65dfb284112edf94a7161494351449`
with deferred fact projection. No revision SQL experiment is included.

## Hypothesis and scope

A reader needs only the fact text for matching. Score the identical subject, predicate and
object string once per fact. Project a full memory only when the existing support check
admits it to the fact budget. Preserve the temporal store, exact evidence, ordering, all
support checks, statuses, caller limits and episodic reservation. The simpler baseline creates
all the projections up front. Both still read and validate the temporal rows.

## Inputs and comparisons

Benchmark engineers should generate one private baseline database per split, then reuse it
across arms. Use Python 3.12.3, SQLite 3.45.1, sqlite-vec 0.1.9 on one pinned Ryzen AI Max+
395 CPU under Ubuntu WSL2. No chat, embeddings, inference fees, private data or model downloads.

- Development uses 256 current facts per main owner project, seed 1163. Confirmation uses
  1,024, seed 9479. Keep the confirmation inputs sealed unless development passes.
  Use three projects including personal and a second owner with overlapping project names.
  Include varied lengths, repeated terms and distinct keys, supported and intrinsic facts,
  legacy unsupported facts, correction, conflict, future and historical records.
- Use eight k=8 probes per scope for named project, project with personal and all projects.
  Include two unrelated, two broad, one predicate, one mixed episodic and two time cutoffs
  one microsecond apart at replacement. Include low-k ties and empty results as controls.
  Freeze source, input digests, clock and query order in the harness and receipts.
- Run seven paired blocks in alternating AB and BA order with fresh processes. Use two
  warmups per mode. Build queries before timing. Drop prior responses and collect garbage
  before measuring each recall. With one traceback frame record peak traced Python bytes
  above the initial trace while holding the response. Stop tracing before checks. Record
  untraced elapsed times separately. Do not infer SQLite allocation or RSS from these peaks.

## Acceptance

Reviewers should reject a saving that depends on omissions or slower tails. The 20% threshold
requires substantial headroom on complete reads despite the retained temporal objects.

Require 20% lower median peak over the 24 probes, measured as the median paired reduction
of block medians. Require at least six wins and a positive lower 95% percentile bound from
10,000 resamples of whole pairs, seed 301. Require 20% savings separately on broad and
unrelated probes, no median peak loss by scope and at most 10% regression on median untraced
block total and median block p95. Apply the same gates on both splits and independent
replication. Require identical full ordered projections, reasons, abstentions, provenance
and exact evidence. Verify malformed records still fail and invalid supports cannot win a slot.
Reject any authorization, recovery, error or compatibility regression. No general ranking
or model quality claim follows from this workload.
