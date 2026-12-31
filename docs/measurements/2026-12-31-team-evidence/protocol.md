# One snapshot for a team evidence read

Use this protocol to decide whether maintainers can remove two SQLite opens from a common
small evidence request without weakening the checks on a space. The baseline is
[`f2d8857`](https://github.com/lazarevtill/Morgan/tree/f2d8857d41928d60f456461b61afdf7f076c91cc).
The server checks the file identity, looks for a provisioned but empty database and then
opens the evidence gate. Each step currently opens the same file.

## Candidate and limits

Service maintainers should test one read-only connection per initialized evidence request.
Check file privacy, ledger, identity, the exact empty schema, supported database version
and required source columns. Use the same SQLite snapshot for identity, schema and the
gate read. Preserve the second ledger and identity check for portable reads. Keep all
grants and revocation checks, deadlines, cutoffs and response shapes. Close on failure.
Confirm three opens become one outside the timed region. A denied request must open none.

The smaller alternative combines only the first two opens. That leaves the gate on a
different snapshot from the initial identity check. Neither variant may share connections
across requests or put a cache in front of authorization.

## Workload

Benchmark engineers should use the authenticated `POST /v1/spaces/{space}/evidence`
route with HTTPX ASGI transport. Create one private synthetic deployment per split with
two populated spaces, an overlapping reader, an unrelated agent, ephemeral keys and a
revocation file. Populate once through the baseline authenticated write path with explicit
request IDs and past UTC effective times. Compare both arms against those same files.
No network, models, private data, handbooks or external providers.

- Development uses seed 3461 and 64 notes per space with 80–240 characters. Confirmation
  uses seed 7057 and 192 per space with fresh IDs and 120–640 characters of mixed Unicode.
  Include corrections, an unresolved fork and a merge in each space.
- Each block has 64 successful reads. Cross 1, 4, 8 and 32 IDs with both spaces, normal
  and portable requests and four samples. Shuffle with a deterministic order per pair.
  Preserve exact input order within requests. Include active, superseded and conflicted
  notes. The primary panel combines 1 and 4 IDs, representing a root and a small batch.
- Use eight pairs of fresh workers pinned together to one CPU. Reuse one application and
  client in each worker. Warm each with 16 requests, one per width, mode and space.
  Run full blocks serially in ABBA order, reversing to BAAB on alternate pairs.
  Pool both blocks per arm within each pair. Time each complete post through response
  JSON decoding with `perf_counter_ns`. Exclude setup, synchronization and assertions.
- Use Ryzen AI Max+ 395, WSL2 Ubuntu 24.04, Python 3.12.3, SQLite 3.45.1, sqlite-vec
  0.1.9, HTTPX 0.29.0, Starlette 1.11.2, Pydantic 2.14.4, hash seed 0 and one thread.
  Allow 30 minutes of measurements, 768 MiB of RAM and 120 MiB of scratch per execution.

## Integrity and acceptance

Reviewers should reject any change in status or ordered JSON, including scope, lineage,
attribution, text digests, missing IDs and namespace. Check portable `observed_at`
against the UTC observation window before excluding only that field from paired equality.
Verify no change to database content or ledger. Check denied and revoked access, a foreign
ID, an unknown ID, duplicates, historical reads, new and provisioned-empty spaces.
Also check missing, retired and wrong databases, partial schemas, file privacy, a concurrent
commit and exception cleanup against controlled fixtures.

Require at least 20% median paired saving on the primary block totals, seven wins in
eight pairs and a positive lower 95% percentile bound. Resample whole pairs 10,000 times
with seed 301. Allow at most 10% increase in the median block total for each width and each
mode, and in median block p95 for the primary panel and for all calls. Use exact ratios at
the inclusive boundaries. Report p50, p95 and p99, including any slowdowns on larger reads.

The 20% threshold requires a material difference after authentication and serialization.
Large batches may spend most of their time reading records, so they have separate guards.
Stop at a failed development gate. Require the same gates on confirmation and independent
reproduction at the same revisions. This is serial in-process latency on a warm local service.
It does not establish network performance, concurrent throughput or retrieval quality.
