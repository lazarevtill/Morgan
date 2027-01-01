# Recording times in historical team recall

**ACCEPT for review.** Team maintainers can use these results to assess a small
response change. With an explicit `as_of`, [B][b] returns `recorded_at` on every
note, including an explicit null for an unknown time. [A][a] shows the field only
when the recording delay exceeds a minute. Current recall keeps that compact rule.

A note that took effect at noon and arrived at 12:00:30 can appear at a 12:00:15
cutoff. An auditor can now see that it arrived later. The cutoff still selects
notes by effective time. Reconstructing what the system knew then would require
different semantics. This decision covers the [candidate contract][contract] only.

## Coverage and cost

Reviewers can compare a single historical response with the alternatives from the
[frozen protocol](protocol.md). Counts cover exact recording times on all hits,
the subset recorded after the cutoff, and nonempty responses with every time.
Each panel also includes one empty probe. Bytes count compact UTF-8 response
bodies across the panel, excluding headers, requests and setup.

| Panel | Method | Exact hits | Late hits | Complete responses | Requests | Bytes |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Dev | [A](dev-a.json) | 4/58 | 2/27 | 0/16 | 17 | 15,818 |
| Dev | Late only, estimate | 29/58 | 27/27 | 6/16 | 17 | 16,952 |
| Dev | All, estimate | 58/58 | 27/27 | 16/16 | 17 | 18,247 |
| Dev | A plus evidence | 58/58 | 27/27 | 16/16 | 33 | 53,206 |
| Dev | [B](dev-b.json) | 58/58 | 27/27 | 16/16 | 17 | 18,247 |
| Confirm | [A](confirm-a.json) | 3/66 | 2/30 | 0/19 | 20 | 20,921 |
| Confirm | Late only, estimate | 31/66 | 30/30 | 7/19 | 20 | 22,279 |
| Confirm | All, estimate | 66/66 | 30/30 | 19/19 | 20 | 23,973 |
| Confirm | A plus evidence | 66/66 | 30/30 | 19/19 | 39 | 65,843 |
| Confirm | [B](confirm-b.json) | 66/66 | 30/30 | 19/19 | 20 | 23,973 |

Adding only late timestamps to A leaves earlier writes hard to order. B matched
the full estimate and added 2,429 bytes for 54 new timestamps in development
and 3,052 for 63 in confirmation. Each field adds 42 or 49 bytes depending on
fractional seconds. The largest increases came from the 20-hit probes. Ten
fractional timestamps gave 910 extra bytes in development and 19 gave 973 in
confirmation, both within the 980-byte limit.

Against A plus one batched evidence read per nonempty response, B saved 65.7%
and 63.6% of response bytes. The extra read returns richer records and observes a
separate snapshot. No writes intervened here. Repeating that read on B would
cost 55,635 and 68,895 total bytes at the same 33 and 39 requests.

## Controls and limits

Service reviewers can check which properties held across both revisions. The
[runner](run.py.txt) used 25 development events and 26 confirmation events,
including competing corrections, resolution, application restart and request
replay. Fixture hashes, probe schedules, hit counts and the `current`, `bare`
and `exact` hashes matched. These compare current responses, historical rank
and fields apart from recording time, and full evidence responses.

The separate [controls](controls.py.txt) on CPU 7 recorded eight denials per
revision ([A](controls-a.json), [B](controls-b.json)). A revoked agent and an
outsider each received HTTP 403 for recall and evidence after reload and again
after restart. Authorized reads stayed scoped. The checks covered omitted and
null cutoffs. A gate stub simulated a missing legacy time. A stub SDK supplied
the historical response to the MCP tool to check forwarding and the untrusted
notice. Legacy database upgrades and end-to-end client compatibility remain open.

These are exhaustive synthetic keyword fixtures over in-process ASGI. Hits recur
across cutoffs and the two panels share a generator. Population intervals, live
traffic frequency, latency and retrieval quality gains cannot be inferred.

## Reproduce the receipts

Independent validators can replay the [frozen runner][design] and verify each
output with the [checker](check.py.txt). CPU 11 ran AABB and an independent
operator on CPU 8 ran BAAB. All four outputs per revision and panel matched
byte for byte. One copy of each is retained.

Start at the repository root on Linux with both Git objects available, LF files
and development dependencies active. Match the receipt versions for byte comparison
(Python 3.12.3, SQLite 3.45.1, httpx 0.29.0, Starlette 1.11.2, sqlite-vec 0.1.9,
Pydantic 2.14.4). The Bash commands use fresh scratch directories, stop on any
mismatch and retain outputs in the printed directory.

```bash
set -eu
src="$PWD/docs/measurements/2027-01-01-team-time"
out=$(mktemp -d)
echo "$out"
git worktree add --detach "$out/a" d046439ec52519357627ae08ec51989b933b0056
git worktree add --detach "$out/b" 419ace0342fcf91f992ac47e9981a8ec4357fe37
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
replay() (
    cpu=$1 arm=$2 panel=$3
    cd "$out/$arm"
    scratch=$(mktemp -d "$out/run.XXXXXXXX")
    export HOME="$scratch" XDG_CONFIG_HOME="$scratch/config" MORGAN_DATA_DIR="$scratch/data"
    export TMPDIR="$scratch/tmp" PYTHONPATH="$PWD"
    mkdir "$XDG_CONFIG_HOME" "$MORGAN_DATA_DIR" "$TMPDIR"
    if [[ $panel == controls ]]; then
        set -- "$src/controls.py.txt" "${arm^^}" "$(git rev-parse HEAD)"
    else
        set -- "$src/run.py.txt" "$panel"
    fi
    taskset -c "$cpu" timeout 60 python -B -P "$@" > "$scratch/report.json"
    cmp "$scratch/report.json" "$src/$panel-$arm.json"
)
for arm in a b; do replay 7 "$arm" controls; done
for panel in dev confirm; do
    for arm in a a b b; do replay 11 "$arm" "$panel"; done
    for arm in b a a b; do replay 8 "$arm" "$panel"; done
    python -B -P "$src/check.py.txt" "$src/$panel-a.json" "$src/$panel-b.json"
done
git worktree remove "$out/a"
git worktree remove "$out/b"
```

[a]: https://github.com/lazarevtill/Morgan/commit/d046439ec52519357627ae08ec51989b933b0056
[b]: https://github.com/lazarevtill/Morgan/commit/419ace0342fcf91f992ac47e9981a8ec4357fe37
[contract]: https://github.com/lazarevtill/Morgan/blob/419ace0342fcf91f992ac47e9981a8ec4357fe37/docs/TEAM_MEMORY.md
[design]: https://github.com/lazarevtill/Morgan/commit/6ce783d602e568d5d002f94f6243c96f01649841
