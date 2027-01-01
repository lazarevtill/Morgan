# Can shallow team previews avoid a discovery request?

Team SDK maintainers can test whether changing the read sequence helps more than dropping
a verification step. The [initial screen](protocol.md) attributed only 2.26% and 2.22%
of full preview time to the second verification. Keep both checks. This independent
comparison uses the same public SDK and authenticated service with new synthetic inputs.

## One candidate

Reviewers should compare A at `9226100f5596468749b3f58f12690eca59c704ae`
with B, limited to portable observation reads. Both start with the same ordinary read
of the root. Singleton captures still require a final portable read. For a short derived
root, B requests root plus deduplicated direct IDs in the second call, with the portable
flag. Reuse that one snapshot only if the exact graph closes there. Deeper graphs still
use bounded frontier discovery and a complete final authorized portable read.

A repeated 9,000-character root would cost at least 9,000 extra response bytes on a deep
graph. Skip the optimization above 3,072 UTF-8 bytes of encoded root text. This leaves
roughly 1 KiB for metadata and quoting against a 4 KiB overhead allowance. Measure the
actual bytes. No prior preview ID list, cross-request cache or new endpoint is allowed.

| Graph | A request widths | B request widths for short roots |
| --- | --- | --- |
| 1 capture | 1, 1 portable | Same |
| 5 or 17 shallow | 1, N−1, N portable | 1, N portable |
| 32 deep | 1, 2, 29, 32 portable | 1, 3 portable, 29, 32 portable |

A complete read defines the observation instant. A later correction or grant withdrawal
can fall after B's last read even if A would have made another read. Document that
earlier boundary. No authorization, withdrawal, namespace, history or integrity check
may be weakened on a request. Denial at any attempted read must still stop the operation.

## Workload and gates

Benchmark engineers should use the in-process SDK transport and graphs in
[the attribution runner][runner]. Seed through the service once per run. Keep the database
files and ledger unchanged throughout comparison. Use 56 standard previews and 16
controls with 9,000-character roots. Add eight controls per width at 17 and 32 using
two roots per space and both selections. Each large root has short sources.
Development uses seed 12919 with ASCII bodies, confirmation seed 13729 with multilingual
bodies. Preserve all 72 queries, even if a standard root exceeds the cutoff. Keep probes
outside both sets for focused tests.

Use 12 alternating AB/BA pairs of fresh workers per CPU. Shuffle with the split seed plus
zero-based pair index. Warm up four times per ordinary width. Time only the complete
public preview. Preserve raw nanoseconds, permutations, request counts and request and
response body byte totals. Check each timed transcript after timing, including requests,
response contents, observation cutoff, namespace and both digests. Compare ordered
preview values after validating and accounting for the different timestamps and digests.

1. Require at least 20% median paired block-total savings **separately at 5 and 17**
   standard records. Require ten of twelve wins and a positive 95% lower bound in each.
   Bootstrap 10,000 whole pairs with seed 301 using sorted ranks 250 and 9,750.
2. Veto a median block p95 regression above 10% in any of six groups, or a median
   block-total regression above 10% on singleton, deep or either large-root group.
   Require three to two requests on eligible shallow graphs and unchanged counts elsewhere.
   Reject any deep case with both over 10% and over 4,096 extra response bytes.
3. Report overall and per-group results including p50/p95/p99 and actual eligibility.
   Use independent runs on CPUs 4 and 9. Stop at any development failure. Require the
   same gates on confirmation. Report the outcomes on fixed workloads only.

Separate correctness controls must cover changed or missing roots, missing descendants,
invalid, cyclic and truncated lineage, shared ancestors, historical and conflicted states,
cross-space denials, revocation before repeated reads, changed deployment, stale previews
and retained verification. A mismatch rejects B even if latency improves.
Compact resolution stays unchanged. Every final record must come from one authorized
read. No additional UI, worker, provider, real credentials or external data.

Limit each run to 600 seconds, 512 MiB RAM and 100 MiB temporary storage. Run Linux
CPython 3.12.3 on one core with hash seed zero. No loopback deployment result is required
for a negative decision.

[runner]: https://github.com/lazarevtill/Morgan/blob/c9e0f20131bd5c25146638d45ea3212172a639bf/tests/benchmarks/preview_cost.py
