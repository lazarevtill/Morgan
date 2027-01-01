# Keep consolidation candidates inside SQLite

Storage maintainers can test whether avoiding a round trip through Python lowers the
allocation peak of picking sources. Baseline `cc91292269b1dabc168dab2a748d94d210746565`
reads eligible IDs into a list, serializes it and sends the JSON back to SQLite.
The candidate should reuse the bound eligibility query directly, as the existing
[FTS store](../../../morgan_brain/memory/store/fts.py) does. Change no ordering,
filtering, transaction or limit. Keep the final cap after conflict checks.

## Measurement design

Benchmark engineers should measure source selection alone and the complete local sequence
of reading the erasure generation, selecting IDs and capturing the prompt basis through
`MemoryGate`. The second operation includes the first. Neither includes generation, a
provider, an embedding, an update or a model. The existing [basis measurements][prior]
did not include source selection.

[prior]: ../consolidation-basis-resource-v1.md

- Use Python 3.12.3, SQLite 3.45.1 and sqlite-vec 0.1.9 on Ubuntu WSL2, Ryzen AI Max+ 395.
  Pin the first run to CPU 4 and replication to CPU 9. Set Python hash seed 0 and numerical
  library threads to one. Use a fixed UTC instant and no private or model input.
- Build each split once through the baseline gate into temporary SQLite. Reopen the
  same snapshot in both arms. Development uses seed 4523 and 4,096 records per large
  project. Confirmation uses 9187 and 8,192. Use distinct deterministic 32-character
  source IDs and recorded times, a second owner and an empty scope. Include a small
  64-source project. Keep identifiers, fields, times and commands frozen in the runner.
- In the dense project all events are eligible user or tool observations. In sparse,
  keep 64 eligible events among agent inferences. Cite the newest 24 eligible events
  in active and closed facts. Require the sparse output to contain 40 uncited then
  ten cited in the proper order. Check every selected ID against an oracle, and match
  full ordered sources, current facts, generation and preparation fingerprints across arms.
- Use eight fresh process pairs alternating AB and BA. Warm each cell twice. Run eight
  untraced calls and record process high-water RSS before tracing. Collect three separate
  Python peak measurements per cell after collection with reset traces, retaining the
  result until reading the peak. Validate outside the measurements. Record each value and
  use the median of the three peaks and the total elapsed time per cell per process.
  Record p50, p95 and p99 of untraced calls as descriptive observations.

## Decision

Reviewers should reject even a fast change if any result, storage or recovery behavior
changes. Require independent controls for tied times, offsets, legacy null timestamps,
Unicode IDs, procedural exclusions, future and superseded events, conflicts near and
beyond the 50-record cap, quarantined records, closed citations and missing scopes.
Check malformed stored metadata with no admissible outer row, including failure behavior.

Require each large cell in both runs to save at least 20% and 192 KiB in median paired
peak differences, with at least seven wins in eight and a positive lower bound for
relative savings. The absolute gate rules out tiny allocation shifts. The relative gate
tests the material cost of a redundant representation even in the full preparation path.
Compute a paired percentile interval by resampling eight whole pairs 10,000 times with
seed 301 and taking sorted indices 249 and 9749. Use exact arithmetic at the thresholds.

Cap median paired untraced time growth at 10% per cell, including the small controls.
Reject median process RSS growth exceeding both 10% and 8 MiB. Tracing excludes native
SQLite allocations. Decline to claim a process saving from Python peaks. Run confirmation
only after both development runs pass. Stop at five minutes per split per run, one timed
process at a time, 512 MiB RAM and 120 MiB temporary disk. This study cannot fix backlog
starvation, establish model quality or demonstrate a reduction in total provider latency.
