# Strict history allocation protocol

Reviewers use this frozen synthetic comparison to decide whether rejecting history known to
exceed the request byte ceiling saves meaningful Python memory across a full strict turn.

## Scope and arms

Maintainers can isolate work done before the first evidence count. This comparison leaves
token counting, evidence trimming and all subsequent validation intact.

A is `d046439ec52519357627ae08ec51989b933b0056`. B uses the sum of UTF-8 content lengths as
a lower bound. C uses the simpler code point sum. Both must keep exact serialization for
undecided cases. JSON quoting and the request envelope can only increase valid text size.
Predeclare B and C revisions before collecting data. C tests whether encoding is justified.

## Fixtures

Reproducers can rebuild each input in [the driver](bench.py.txt) without models or files.
Development uses seed 61141, ten near-equal lengths and Cyrillic. Confirmation uses 92363,
different English text, quadratic split positions and Chinese. Seeds label fixed scopes and
queries. No random sampling or estimates of actual workload frequency are involved.

Each turn starts with fresh in-memory SQLite, keyword recall through MemoryGate, one scoped
Tea source unless absent, fixed UTC time and an exact synthetic test template from
`tests/unit/app/test_strict_context.py`. Strict limits are 262144 bytes and 8192 tokens,
including 256 output and 32 safety tokens. Earlier expired history and other owners,
projects and sessions test scope and ordering. The two allocation cases each have ten rows.

| Case | Raw input | Expected history |
| --- | --- | --- |
| ascii | 327680 ASCII bytes | dropped |
| multibyte | 393216 UTF-8 bytes, fewer than 262144 characters | dropped |
| empty | zero scoped rows | absent |
| ordinary | ten rows totaling 960 ASCII bytes | kept |
| minus, equal, plus | ordinary, cap at exact request size −1, +0, +1 | dropped, kept, kept |
| escaped | 40000 NUL characters | dropped after escaping |
| emoji | 70000 toolbox symbols | dropped |
| trim | 10000 ASCII bytes | counted then dropped for tokens |
| missing | ascii without evidence | refuse before generation |

## Execution

Operators run one pinned process at a time on the same WSL Ubuntu host. Set private HOME,
XDG_CONFIG_HOME, TMPDIR and MORGAN_DATA_DIR, one thread, no network and an external absolute
driver directory `d`. From each clean checkout use its own root as the import path.

```sh
PYTHONHASHSEED=0 PYTHONPATH="$PWD" taskset -c 4 python -B -P "$d/bench.py.txt" dev A
```

Run all six paired blocks ABC ACB BAC BCA CAB CBA on CPU 4. The independent operator uses
CPU 9 and reverses the flattened sequence. Capture each stdout line in order. Budget
256 MiB RAM, 40 MiB scratch and 12 minutes per operator and panel. Freeze Python 3.12.3,
SQLite 3.45.1, sqlite-vec 0.1.9 and Pydantic 2.14.4. Open `confirmation` only after both
development passes. The separate `smoke` argument runs one untimed ordinary A fixture.

## Measurement and decision

Reviewers apply every threshold separately per operator and panel so pooled gains cannot
hide a regression. Assertions, revisions, driver, versions, corpus hash and all deterministic
checks must agree as applicable. Any failure halts acceptance. Preserve every sample.

Measure only the full `Chat.ask_evidence` call including persistence. For empty and ordinary
run one reference, three warmups and 32 fresh turns each, using CLOCK_MONOTONIC_RAW in ns.
For each allocation case collect garbage, start tracemalloc with one frame, reset peak,
measure peak minus starting traced bytes and stop. Trace one turn per process per case.
Tracing excludes fixture creation, native SQLite allocations and preexisting objects.
Report peak RSS separately. These synthetic results cannot establish provider costs.

* For each allocation case require median paired saving `1 − B/A` at least 20% and median
  paired reduction `A − B` at least 262144 bytes, one complete request budget. Require at
  least 20% median paired saving over C for multibyte history too. Report all six paired
  savings or their range to show run variation.
* Compare process means and nearest-rank p95 (31st smallest) separately per latency case.
  Veto B if median paired `B/A − 1` exceeds 10% and median paired `B − A` exceeds 100000 ns
  for either statistic. Both relative and absolute limits guard against timer noise.
* Compare ordered count fingerprints, history, answer, budget, persisted event and transcript
  digests excluding generated IDs. Expect two counts and one generation except three counts
  for trim and one base count without generation for missing. No change to refusal reasons,
  provenance, scope or ordering is acceptable. Verify malformed inputs separately in tests.
