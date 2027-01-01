# Skip the answer after a chat turn has been invalidated

For maintainers reviewing [#237][proposal], a read and a chat turn have different outcomes
after maintenance. A fresh read can complete. A turn that started under an older generation
cannot commit. The proposed check removed all 19 unnecessary answer requests in each synthetic
panel. It left direct recall alone. **Accept for review** against [main][main]. See the
[decision log](wave.md) and [combined tests](combined.md) for the other controls.

## Results per panel

Operators can compare the [English development](chat-A-dev.json) and
[Russian confirmation](chat-A-confirmation.json) schedules with the candidate's
[development](chat-B-dev.json) and [confirmation](chat-B-confirmation.json) receipts.
The schedules share boundaries. Language, identifiers, insertion order and public entry
points differ. These are deterministic controls. There is no estimate of how frequently
maintenance interrupts real turns.

| When the controller committed | Schedules | Answer calls A → B | Result on both |
| --- | ---: | ---: | --- |
| Query embedding or strict base count, answerable | 10 | 10 → 0 | Explicit retry required |
| Strict packing or recount, answerable | 9 | 9 → 0 | Explicit retry required |
| Before strict evidence was available | 2 | 0 → 0 | Evidence incomplete |
| During malformed or exhausted final count | 2 | 0 → 0 | Counter or budget error |
| During generation or either store embedding | 6 | 6 → 6 | Explicit retry required |
| No maintenance | 2 | 2 → 2 | Answer and both events saved |
| **Total** | **31** | **27 → 8** | **31 successful explicit calls after reopening** |

The scope being read was erased in **four** of the 19 avoided calls. The other 15
followed a forget in a sibling project, another owner's project or an empty project.
Morgan uses [one generation for the database][erase]. Checking only after recall would
miss the nine cases where maintenance took place later during packing.

The [driver](chat.py.txt) compared ordered prompts by digest. Both arms made 39 query
embeddings, 51 strict counts and ten turn embeddings per panel, excluding explicit retries.
All 51 count prompts and eight retained answer prompts matched. The two successful calls
persisted their original roles, content, scope and attribution. Interrupted calls left
no new events or history rows. Reopening preserved the exact surviving rows. Every fresh
request used new text. A new source was stored first if the selected project had been erased.

**Limit on disclosure.** In the forced trim case, a third count still received previously
selected evidence after the second count crossed an erasure. A marker shared by evidence
and history tracks its presence, without identifying which channel supplied it. The check
only prevents an answer call when it observes the generation change. It cannot retract a
count, stop a request already sent or prevent a concurrent commit just after the read.
[SQLite readers](https://www.sqlite.org/isolation.html) see their own read snapshot. The
[atomic write check][atomic] still decides whether the turn commits.

## Direct recall and retry limits

Retrieval maintainers can use the [separate schedules](reads.md) to evaluate a cap on
repeated embeddings. Both revisions produced identical [development](reads-dev.json) and
[confirmation](reads-confirmation.json) receipts. Keyword-only reads required no embedding.
A concurrent ordinary write required no retry.

| Panel | Scheduled completions | Query embeddings | Committed erasures | Correctly empty | Calls after reopen |
| --- | ---: | ---: | ---: | ---: | ---: |
| Development | 32/32 | 96 | 64 | 6 | 32 |
| Confirmation | 32/32 | 112 | 80 | 6 | 32 |

Each panel had 18 nonempty erasures removing 24 records. All 32 calls after reopening
succeeded with one query embedding each. A cap of one, two or three attempts would complete
only 8, 16 or 24 scheduled requests respectively on either panel. Those **modeled** outcomes
would execute 32, 56 or 72 query embeddings and schedule fewer erasures. Reject a transparent
cap. These finite schedules cannot bound work under continued maintenance.

## Overhead on stable requests

Performance reviewers can inspect [CPU 4](overhead-4.json) and [CPU 9](overhead-9.json).
Per mode and per arm on each CPU, eight process pairs each contributed 64 timed complete
turns, for 512 turns per arm. Timings exclude database setup. The scalar generation reads
went from nine to ten for successful default and strict calls. Model-free conflict replies
used nine on both. All CPU and elapsed observations are in nanoseconds in the receipts.

| CPU and mode | A elapsed p50 / p95 / p99 ms | B elapsed p50 / p95 / p99 ms | Paired p95 median change | Median µs (95% interval) |
| --- | --- | --- | ---: | ---: |
| 4 default | 3.076 / 8.312 / 14.371 | 2.983 / 4.935 / 5.732 | −3.77% | −123 (−1189 to +1050) |
| 4 strict | 4.267 / 15.014 / 17.814 | 4.285 / 6.569 / 7.335 | +2.35% | +106 (−12403 to +1112) |
| 9 default | 3.262 / 10.845 / 14.588 | 3.150 / 14.311 / 17.319 | −5.07% | −225 (−1192 to +209) |
| 9 strict | 4.363 / 15.433 / 18.450 | 4.415 / 13.982 / 17.856 | −6.40% | −366 (−1662 to +2067) |

Pooled percentiles and the median of paired changes answer different questions. The
pooled default p95 and p99 on CPU 9 got worse. The [paired rule](protocol.md) did not
veto either mode. All intervals cross zero. Both operators used the same machine.
Do not infer a speedup, a guaranteed overhead limit or a billing reduction.

## Reproduction

Independent reviewers can compare every retained prompt, result and control below.
The [first driver][original] had the final workload hashes. Initial fixture setup
needed to create memory before history and to trigger erasure only once per query.
The first complete run mixed logs into stdout. The [measured driver][frozen] separates
them and asserts one recall log for the initial call and another for the explicit retry.
The complete development payloads matched after excluding the driver digest. Confirmation
stayed closed until development passed.

Use separate LF checkouts for this report, main A and [candidate B][head]. Use the
[development dependencies](../../../CONTRIBUTING.md) on Ubuntu WSL2 with CPython 3.12.3,
SQLite 3.45.1, sqlite-vec 0.1.9 and Pydantic 2.14.4. Set `A` and `B` to absolute paths.
Start at the report root with assertions enabled. The fake templates and embeddings
use no network. The [lifecycle checks](lifecycle.md) have a separate replay command.

```bash
set -euo pipefail
d=$PWD/docs/measurements/2027-01-01-turn-dispatch
test "$(git -C "$A" rev-parse HEAD)" = d046439ec52519357627ae08ec51989b933b0056
sha=99379cd888eda75444fed9f87db521afe7dd44bd
test "$(git -C "$B" rev-parse HEAD)" = "$sha"
out=$(mktemp -d)
export HOME="$out" TMPDIR="$out" XDG_CONFIG_HOME="$out" MORGAN_DATA_DIR="$out/data"
export PYTHONHASHSEED=0 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$A"
export PYTHONPATH=$PWD
python -B -P "$d/chat.py.txt" --manifest | cmp - "$d/chat-inputs.json"
python -B -P "$d/reads.py.txt" --manifest | cmp - "$d/reads-manifest.json"
python -B -P "$d/overhead.py.txt" --manifest | cmp - "$d/overhead-inputs.json"
for p in dev confirmation; do
  for arm in A B B A A B; do
    cd "${!arm}"
    export PYTHONPATH=$PWD
    python -B -P "$d/chat.py.txt" "$p" "$arm" | cmp - "$d/chat-$arm-$p.json"
  done
  for arm in A B; do
    cd "${!arm}"
    export PYTHONPATH=$PWD
    python -B -P "$d/reads.py.txt" "$p" | cmp - "$d/reads-$p.json"
  done
done
cd "$A"
export PYTHONPATH=$PWD
for cpu in 4 9; do
  python -B -P "$d/overhead.py.txt" score "$d/overhead-$cpu.json"
done
```

Each operator ran three independent process pairs per panel. The second operator reversed
the arm order. Each per-arm functional receipt was identical across those six runs. The
[paired workload](protocol.md) has 31 schedules in each panel, not six times as many.
To verify that each missing prompt corresponds to exactly one targeted request, run this
in the same shell. It also checks all other fields in each case.

```bash
python -B -I - "$d" <<'PY'
import json, sys
from pathlib import Path

for panel in ("dev", "confirmation"):
    a, b = [
        json.loads((Path(sys.argv[1]) / f"chat-{arm}-{panel}.json").read_bytes())
        for arm in "AB"
    ]
    assert a["manifest"] == b["manifest"] and len(a["cases"]) == 31
    skipped = []
    for x, y in zip(a["cases"], b["cases"], strict=True):
        if x["target"]:
            assert x["calls"].pop("answers") == 1 and x["prompts"].pop()[0] == "answer"
            skipped.append(x["plan"])
        assert x == y and y["reopened"]
    assert len(skipped) == 19 and sum(row[2] == "selected" for row in skipped) == 4
    assert (a["totals"]["answers"], b["totals"]["answers"]) == (27, 8)
PY
```

For fresh timing in the same environment, run the following once for each available CPU
(4 and 9 on the measured host). The scorer checks the recorded processor, Python, SQLite
and sqlite-vec. Verify Pydantic 2.14.4 and the full candidate revision above against
`raw.machine` and `raw.heads.B` separately. Preserve JSON object order when rescoring.

```bash
for cpu in 4 9; do
  file="$out/overhead-$cpu.json"
  python -B -P "$d/overhead.py.txt" run "$A" "$B" "$sha" "$cpu" > "$file"
  python -B -P "$d/overhead.py.txt" score "$file"
done
```

[proposal]: https://github.com/lazarevtill/Morgan/pull/237
[main]: https://github.com/lazarevtill/Morgan/tree/d046439ec52519357627ae08ec51989b933b0056
[head]: https://github.com/lazarevtill/Morgan/tree/99379cd888eda75444fed9f87db521afe7dd44bd
[original]: https://github.com/lazarevtill/Morgan/commit/c692b9e68320453e2bee807f966f4a8ab09ee930
[frozen]: https://github.com/lazarevtill/Morgan/commit/e13c8ed6be469d29f7fc4f8290e559c22af9b401
[erase]: ../../decisions/0010-prepared-store-erasure-generation.md
[atomic]: ../../decisions/atomic-chat-turns.md
