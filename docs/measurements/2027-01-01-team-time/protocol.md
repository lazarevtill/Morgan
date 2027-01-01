# Recording times on historical team recalls

Service maintainers can use this frozen test to decide whether an agent auditing an
earlier state can recover both times from one ranked response. An effective cutoff
chooses eligible revisions. A correction recorded *after* that cutoff may still
qualify. Comparing exact ingestion times also matters when two qualifying notes
both arrived before the cutoff. An effective timestamp alone cannot order those writes.

## Decision and comparisons

Reviewers should require a complete audit trail per hit, since one missed time can
hide the last write. The baseline is `d046439ec52519357627ae08ec51989b933b0056`.
[The runner](run.py.txt) measures each pinned checkout as `observed` and compares it
with three paired alternatives on those same ranked results.

| Arm | What the team client receives |
| --- | --- |
| observed | The actual recall response. Main includes the stamp when the delay exceeds a minute. |
| late_only | Estimate for keeping main's stamps and adding stamps strictly after the cutoff. |
| all | Estimate for including the exact recording time on every historical hit. |
| follow_up | Actual recall plus one batched exact evidence read per nonempty response, at the same cutoff and in rank order. |

The two estimates use matching evidence values and compact UTF-8 JSON. They measure
payload and coverage only. The reference client incurs a second authorized operation
and observes a separate snapshot. No intervening writes occur here. Compare a candidate
to main's `follow_up` even if the runner also measures the extra call on the candidate.

Pass both development and confirmation independently. Require the following on each.

- Recover 100% of exact recorded timestamps, including every late hit and every
  nonempty result set. Improve over both main's single response and `late_only`.
  The candidate must achieve that in actual HTTP results.
- Match main's fixture, probe schedule, hit counts and `current`, `bare` and `exact`
  SHA-256 digests. These cover ordinary recall, historical rank and fields other
  than the stamp, and the full evidence responses. Refuse any scope, replay,
  provenance, revision or restart regression.
- Use one request per historical probe and fewer response bytes in total than
  main's batched alternative. Allow at most 49 more response bytes per newly
  stamped hit over main, at most 980 per 20-hit result. A UTC ISO timestamp
  occupies up to 32 ASCII bytes plus 17 bytes for its JSON field. Exclude
  request bodies, headers, setup, validation-only calls and transport overhead.
- Require two identical receipts per revision and panel plus independent replay
  on the pinned candidate. Freeze the candidate after development. Open
  confirmation only after all development checks pass. Keep failed runs visible.

## Frozen controls

Benchmark operators can check the [team correction contract][notes] against two fixed
synthetic histories. No corpus sampling or model is involved. The source fixes the
inputs and query order. Hash seed is zero. Random credentials exist only for local
authorization and never enter metrics. Use one WSL2 CPU on the Ryzen AI Max+ 395,
400 MiB RAM and 50 MiB scratch as ceilings. The service uses keyword recall with
its default hash storage, no reranker, handbook, provider, sockets or paid calls.

Both histories alternate two writers, correct a statement, fork the correction,
resolve all siblings and add 20 independent notes with identical effective times.
A new application reopens the same temporary storage and replays every request ID
one day later. A third agent has grants only in a different space. The script
patches the service and composition UTC clocks in process. It checks expected
active IDs from parent links, observed metadata against exact evidence and
evidence times, text, author and parents against the schedule.

Development crosses the end of leap day UTC with +05:45 inputs, with two siblings and
59.999999, 60 and 60.000001 second delays. Confirmation crosses a UTC year boundary
with −03:30 inputs with three siblings, changed delays, a one-microsecond correction
and a different bulk cadence. Times in the generator start in UTC. Query the
chain before its first event, at each effective time, one microsecond before each
recording and at recording, removing duplicate cutoffs. Query the 20 independent
notes one microsecond and two minutes after their common start. Two current
queries and one denied request serve as separate controls.

These are exhaustive fixture counts. Hits recur across cutoffs, so do not treat
them as independent trials or calculate population confidence intervals. The two
panels share a generator. They cannot establish real-world frequency or latency.
All new writes have known recording times. Unknown legacy values need separate
compatibility checks. The current compact view may still omit short delays.

## Replay

Independent validators can reproduce a receipt from an exact clean Linux checkout
with the repository development dependencies. Save the absolute runner path as
`program` before changing into the tested checkout. Use a separate disposable
scratch directory per run. Replace `dev` only after the development gate.

```bash
set -eu
scratch=$(mktemp -d)
export HOME="$scratch" XDG_CONFIG_HOME="$scratch/config" MORGAN_DATA_DIR="$scratch/data"
export TMPDIR="$scratch/tmp" PYTHONHASHSEED=0 PYTHONPATH="$PWD"
mkdir "$XDG_CONFIG_HOME" "$MORGAN_DATA_DIR" "$TMPDIR"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset -c 11 timeout 60 python -B -P "$program" dev > "$scratch/report.json"
echo "$scratch/report.json"
```

Each case lists the cutoff, query, hit count, late hits and observed exact stamps.
`complete` counts nonempty sets with every stamp. `late_exact` counts late hits
with their timestamp. The runner hashes the publication bodies, writers and clock
values as `fixture`, and records runtime versions, driver hash and revision. Compare
the JSON files byte for byte across repeats on the same stack.

[notes]: ../../TEAM_MEMORY.md
