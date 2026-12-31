# Count distinct oversized requests in one strict turn

Maintainers can use this protocol to test one failure inside
[`pack_context`](../../../morgan_brain/app/strict_context.py). When a fact already
includes a retrieved source, halving the group list may leave the rendered request
unchanged. Repeating an exact count can exhaust the four calls before a smaller
complete group gets a chance. The [strict contract][adr] still requires an exact count
of the selected request. The [earlier equal-budget study][prior] addressed answer
quality. Here the outcome is whether the packer returns a specific admissible request.

[adr]: ../../decisions/strict-native-context.md
[prior]: ../equal-budget-2026-10-01.md

## Arms and frozen inputs

Benchmark engineers should compare the following policies on the same closures,
base request and reserves. No live counter, answer generation or provider is needed.

1. Run `cc91292269b1dabc168dab2a748d94d210746565` unchanged.
2. Model a simple fallback that tries the first whole group without history on the
   last available call. Otherwise use the same schedule.
3. Skip only consecutive identical requests after a verified over-budget count within
   the same call to `pack_context`. Preserve the order, history removal, halving of
   complete groups, byte bound, template checks and counter cap. Every accepted
   request must have its own fresh exact count.
4. Enumerate the scheduled prefixes without the count cap as an offline reference.
   Drop history first, then halve the group count down to one. Deduplicate IDs in
   first-seen order. The first feasible whole request defines the target fingerprint.

Use Python 3.12.3, SQLite 3.45.1, sqlite-vec 0.1.9 and Morgan's existing
[`FakeExactBackend`](../../../tests/unit/app/test_strict_context.py) on Ubuntu WSL2,
Ryzen AI Max+ 395. Use a fixed UTC clock, hash seed 0, one CPU per run and no embedding
backend. Counter units come from an invented template. The study measures neither
real tokens nor latency. Use a clean process per revision and split. Freeze the
generator and evaluation code before scoring any candidate.

Generate 24 independent projects for each of four equally weighted families, using
seed 5741 for development and 9413 for confirmation. Disjoint IDs and content include
English and multilingual notes of 40 to 160 characters and alternating user and tool
observations. Use keyword recall at eight slots and resolve each closure via the gate.

| Family | Facts | Four matching sources or other matches |
| --- | --- | --- |
| Single | Four, each citing one distinct source | The same four sources |
| Pair | Four, each citing two adjacent sources cyclically | The same four sources |
| Separate | Four, each citing a source outside the matches | Four unrelated matching events |
| Events | None | Eight distinct matching events |

Cross each project with no history or two turns of history and total budgets of
2,048, 4,096, 5,120, 6,144 and 12,288. Use the usual 256 output and 32 safety reserves,
four calls including base and unchanged byte, closure and read caps. Keep all 960
cases per split. Record input, closure, request and outcome digests. Check the intended
group overlaps before scoring. A mismatch invalidates the study.

## Decision before confirmation

Reviewers should require all of the following on development and then on the untouched
confirmation split. Repeat on clean revisions in a separate process on a second CPU
of the same host. One CPU, 256 MiB and five minutes per split and run are sufficient.

- The fraction of all 960 cases matching the reference request must rise by at least
  five percentage points over main and reach or beat the simpler fallback. Infeasible
  cases contribute zero to all arms. Report refusals on those cases separately.
  Five points requires 48 recovered cases beyond the isolated example.
- The paired lower 95% percentile bound on improvement must exceed zero. Resample
  whole projects with replacement within family, preserving all ten related cases.
  Use 10,000 draws, seed 301, sorted indices 249 and 9749.
- Preserve every main success, including order, history and final request. Use no
  more counter calls in any case. Require identical outcomes on requests without a
  repeated oversized count, exact validated final counts and no infeasible admission.
- Check conflicts, missing evidence, mixed scopes, byte limits, malformed counts,
  changed templates, expiry and failure before persistence with separate controls.
  Reject any integrity regression. No request or count survives across turns.

Stop on development failure. Do not infer deployment prevalence, real-model performance,
answer accuracy or improved retrieval. In particular, a recovered request can lead
to generation where the original refused. Report this separately from saved calls.
