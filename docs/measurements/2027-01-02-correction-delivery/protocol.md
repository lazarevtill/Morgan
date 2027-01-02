# Can a correction reach a proposer behind 50 redundant sources?

Consolidation maintainers can use this preregistration to test delivery of explicit
corrections before proposing fact operations. The [current reader][a] takes the newest
50 eligible sources, uncited first. The [novelty selector][select] prioritizes revisions
only inside that window. An old correction can therefore miss every prompt. This study
counts deliveries to a deterministic NOOP client. It cannot verify truth or durable
fact correction. [The earlier cost study][prior] tested a SQL change to that reader.

## Frozen panels

Benchmark operators should use the real gate and consolidator with in-memory SQLite,
a four-dimensional fake embedder and a fixed clock. Make ordinary records repeat an
existing fact exactly unless marked useful. Useful records have disjoint vocabulary.
An explicit correction may repeat known words. Store its parent first. Give the active
correction an earlier effective and recording time than every ordinary record. All
ordinary records are uncited. Each case starts in a separate database.

| Parameter | Development | Confirmation |
| --- | --- | --- |
| Deterministic ID prefix | d | h |
| Ordinary source counts per primary series | 49, 50, 51, 96, 192 | 47, 52, 63, 125, 241 |
| Language | English | Russian |
| Explicit source | user stated | tool observed |
| Facts in regular cases | 1 | 7 |

Run each count with one correction and again with three independent corrections.
Run the following controls at 50 ordinary sources in development and 52 in confirmation.

- No revision, a cited correction, conflicted siblings, a future correction, and
  corrections for an unrelated owner and an unrelated project must stay silent.
  Check an inactive correction replaced by a current cited leaf too.
- With one older correction, make only the oldest ordinary record in the initial
  window useful, the newest five useful, or every record useful. Include a useful
  record just beyond that window beside the correction. Preserve ordinary evidence.
- Include a 256-fact case and a 257-fact refusal before any generation. Directly
  check that preparing 51 sources fails. Include 31 independent recent revisions
  without ordinary records. Only the newest 30 fit.

## Comparisons and decision

Reviewers should compare against A at `d046439ec52519357627ae08ec51989b933b0056`.
Calculate two offline ID lists from the generator's known order. Reserve one slot
by replacing the last captured source with the newest qualifying uncited correction
if none is in the window. The alternative offers that single correction only if
nothing would reach the proposer. Both use the original 30 prompt slots. These
controls predict delivery only. Measure actual calls and bytes on A and the
candidate. Pin the candidate before scoring development, then require two operators
to pass development before testing confirmation.

1. Require all four otherwise missed single corrections per panel on both explicit
   invocations. One miss would already lose a quarter of the intended cases.
   Include the nearest in-window positive control. For multiple hidden revisions
   require the newest eligible one and report all omissions. Do not count retries
   or repeated invocations as independent samples.
2. Preserve every already successful initial prompt, including order, schema, bytes
   and one-call count. An additional call is allowed only for an explicit invocation
   whose initial prompt was empty and whose qualifying correction was missed.
   Require exactly one new call in that case, containing only the newest qualifying
   correction, with no automatic retry. No extra calls elsewhere.
3. Require exact visible IDs, full request digest and size parity on replay, no
   database writes during consolidation, and no disclosure across time, conflicts
   or scope. Every capture stays within 50 sources and 256 facts. Report additional
   captures separately. Never expand an individual request beyond 30 sources.
4. For each nonempty result require the measured byte limit to succeed, one byte
   less to refuse before dispatch and a deliberately invalid reply to hit the
   same ceiling before a second dispatch. Empty results must remain silent with
   a one-byte limit. Retain refusals and first failures. Any integrity, provenance
   or authorization regression stops advancement.

Use three separate counts for initial calls, repeated explicit calls and independent
guard controls. Sum compact UTF-8 request bytes across initial calls using the same
model label, JSON schema and client. No API, model endpoint or external data is
needed. A specialist lookup can find the test correction by ID if the caller already
knows that ID. This experiment asks about automatic selection inside an explicitly
invoked consolidation. It gives no evidence of workload prevalence or latency.

## Replay

An independent operator should work in clean Linux checkouts with CPython 3.12.3,
SQLite 3.45.1, Pydantic 2.14.4 and sqlite-vec 0.1.9. Use one CPU per operator,
450 MiB RSS, 60 MiB scratch and 120 seconds per panel. Record the driver SHA-256
before comparing the two arms. Set `driver` to the absolute LF `bench.py.txt`
file, `out` to fresh private scratch, `cpu` to one available CPU and `panel`
to dev or confirm. Primary runs A then B on CPU 3. A separate operator reverses
the order. Both must reproduce identical per-revision receipts.

```bash
set -eu
export HOME="$out" XDG_CONFIG_HOME="$out/config" MORGAN_DATA_DIR="$out/data" TMPDIR="$out/tmp"
mkdir -p "$TMPDIR" "$XDG_CONFIG_HOME" "$MORGAN_DATA_DIR"
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD"
rev=$(git rev-parse HEAD)
taskset -c "$cpu" timeout 120 python -B -P "$driver" "$panel" "$rev" > "$out/$panel-$rev.json"
# After both arms, set A and B to their commit hashes.
python -B -P "$driver" score "$panel" "$out/$panel-$A.json" "$out/$panel-$B.json" "$B"
```

The earlier exploratory screen used only 49, 50 and 51 redundant English records with
a single correction and an empty operation list. Development intentionally revisits
these counts. Confirmation changes the text, source, facts and depths while sharing
the mechanism. These finite controls give no population interval.

[a]: https://github.com/lazarevtill/Morgan/blob/d046439ec52519357627ae08ec51989b933b0056/morgan_brain/memory/module.py#L703-L731
[select]: https://github.com/lazarevtill/Morgan/blob/d046439ec52519357627ae08ec51989b933b0056/morgan_brain/memory/knowledge/surprise.py
[prior]: https://github.com/lazarevtill/Morgan/pull/191
