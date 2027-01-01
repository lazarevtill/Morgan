# Does a bounded read reduce the peak of a team roster reload?

This preregistration lets maintainers test one change to `team_config.read_config`.
Morgan currently asks for the 16 MiB limit plus one byte in one read. Smaller bounded
reads may reduce temporary Python allocations for ordinary rosters while preserving
the limit. Compare A `d046439ec52519357627ae08ec51989b933b0056` to a clean B that
changes only this product path. Record B's full revision before development comparison.
The separate handbook experiment motivated the hypothesis. Its candidate and data are
excluded from these gates.

## Frozen workload

Reviewers can reproduce each grant change with [bench.py.txt](bench.py.txt), LF SHA-256
`1696f3becd2d8bb4471fcda3db495d3a2cfbb8a1054898ae3e3b9e6229fc013f`.
All rosters are synthetic. Development uses seed 27191 with 24 then 960 agents.
Confirmation uses 70429 with 40 then 1,280. Keep confirmation sealed until both
development comparisons pass. The expanded rosters exceed 65,536 bytes without padding.

Each process starts with a fresh private directory. Each agent reads one of four seeded
projects. At rotation r, agent i also has write access when i modulo 7 equals r and
inherits read access to a fifth space through the on-duty team when i modulo 3 equals r.
Only the two boundary controls add trailing spaces to otherwise valid JSON.

| Operation | Roster | Rotation | Expected result |
| --- | --- | ---: | --- |
| startup | Small | 0 | Start app at generation 1 |
| small | Small | 1 | Replace grants |
| expand | Expanded | 0 | Admit new agents |
| large | Expanded | 1 | Replace grants |
| cap | Expanded, exactly 16 MiB | 2 | Replace grants at generation 5 |
| over | Expanded, 16 MiB plus one byte | 0 | Refuse and retain generation 5 |

Each step checks all principals and effective grants, space identities, service replacement
or retention, and eight authenticated plus one anonymous in-process HTTP response.
Input hashes normalize only the 80-byte temporary data path. Fresh synthetic tokens stay
in process. No handbooks, models, external services or real user data enter the workload.

## Decision gates

Operators measure each complete startup or reload to determine whether the change matters
outside a read microbenchmark. After collection, trace one frame from immediately before
`build_team_app(TeamMemory.from_file(...))` or `await app.state.reload(...)` to its return.
Exclude fixture generation and verification. Incremental peak traced bytes exclude objects
already live and native memory. Report process peak RSS separately for budget enforcement.

In **every** paired trial, both **small** and **large** must save at least 50% and 4 MiB.
Removing the fixed request should plausibly halve the peak even after grant expansion.
The absolute threshold requires at least a quarter of the 16 MiB request in savings.
For each control reject median growth exceeding both 10% and 1 MiB, guarding especially
against a second full copy at the cap. Require identical behavior and fixture digests
between revisions and operators. A failed gate stops advancement. Preserve failures
and require separate boundary and integrity review before acceptance.

Pair three fresh processes per arm by ordinal. Report all values, range and median.
These repetitions measure repeatability on one host. They support no claim about latency,
typical deployment memory, general workload distributions or retrieval quality.

## Reproduction

Engineers should use clean Linux checkouts and the same environment for both revisions.
Reference hardware is an AMD Ryzen AI Max+ 395 under WSL with CPython 3.12.3 and the
package versions asserted in the driver. Use one CPU, 550 MiB RSS, 65 MiB temporary space
and 90 seconds per three runs. Set `driver` to an absolute LF copy and `out` to a fresh
private ASCII path short enough that its temporary subdirectory fits in 78 bytes.
Set `cpu` to a single CPU, `A` and `B` to full revisions and `panel` to dev or confirm.
Primary runs AAA then BBB per panel on CPU 11. Independent validation reverses that order.

```bash
set -eu
export HOME="$out" TMPDIR="$out/tmp" XDG_CONFIG_HOME="$out/conf" MORGAN_DATA_DIR="$out/data"
mkdir -p "$TMPDIR" "$XDG_CONFIG_HOME" "$MORGAN_DATA_DIR"
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
# Run the loop from each checkout with rev=$A or rev=$B.
export PYTHONPATH="$PWD"
for trial in 1 2 3
do
  taskset -c "$cpu" timeout 30 python -B -P "$driver" "$panel" "$rev" >> "$out/$panel-$rev.jsonl"
done
# Compare once per panel after both arms complete.
python -B -P "$driver" score "$panel" "$out/$panel-$A.jsonl" "$out/$panel-$B.jsonl" "$B"
```
