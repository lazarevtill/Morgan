# Reusing the same handbook during a grant change

**Reject for peak allocation.** Service maintainers can use this negative result
to separate avoided work from lower memory use. [B][b] skipped both redundant
lexical builds and 2,048 tokenizations during a change in access. The whole
operation needed 512 more bytes at its peak in all six development pairs.
The [decision rule](protocol.md) required at least 20% and 2 MiB saved per pair.
Confirmation stayed sealed.

## Results

Performance reviewers can check the complete process outputs below. Each row
gives the incremental Python peak in bytes. All six measurements per cell
were identical across fresh processes on CPUs 11 and 8. These are controlled
repetitions on one host. They say nothing about latency or native memory.

| Operation | [Main][a] | [B][b] | B minus main | Gate |
| --- | ---: | ---: | ---: | --- |
| Startup | 16,782,478 | 16,782,478 | 0 | Pass |
| Grants only | 16,820,189 | 16,820,701 | +512 | Fail |
| One changed space | 16,787,250 | 16,787,714 | +464 | Pass |
| New pins, same text | 16,787,226 | 16,787,690 | +464 | Pass |
| Changed model | 16,787,202 | 16,787,666 | +464 | Pass |

| Operator | Order | A | B | Scores |
| --- | --- | --- | --- | --- |
| Primary | AAA BBB | [Main](primary-dev-a.jsonl) | [Candidate](primary-dev-b.jsonl) | [Failed](primary-dev-score.json) |
| Independent | BBB AAA | [Main](replica-dev-a.jsonl) | [Candidate](replica-dev-b.jsonl) | [Failed](replica-dev-score.json) |

Both operators produced the same digest after excluding the two work counters.
The grant change still made 16 file reads, 16 directory listings, four revision
checks and 16 checks each for metadata and credential admission.
The [configuration reader][read] requests the entire 16 MiB allowance plus
one byte before processing a handbook. Test this separately before considering
another index change.

## Independent lifecycle checks

Service reviewers can replay [18 separate cases](controls.py.txt) for [A](controls-main.json),
[B](controls-candidate.json) and the [previous 53-head check][combined]
([receipt](controls-combined.json)). Results match apart from revision. A null means
the service refused the reload and kept its generation. An empty list means both indexes
were replaced. Other lists name the spaces that kept their index.

Ten changes succeeded and eight were refused per checkout. The controls include
revocation, bad decisions, a missing checkout, a new pin with identical text, changed
model settings, in-flight simulated embedding batches of 16 and three, and a cold restart.
B would remove the internal `TeamMemory.keep_indexes_of` method. Direct external users
of that helper would have to adapt. The test uses simulated vectors and local HTTP.

## Repeat the failure

Independent engineers can use the [frozen protocol][design] with
`B=b4af3df76d9f25a58c9e9d4b25efed3780bec1c2` and `panel=dev`.
The scorer prints JSON and exits 1 by design when a gate fails. Look for
`operations.access.passed` equal to false. An assertion or setup error is a different
outcome. For the lifecycle checks, keep the same environment in each checkout.
Set `driver` to the absolute path of `controls.py.txt` and use a fresh output directory.

```bash
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 PYTHONPATH="$PWD"
rev=$(git rev-parse HEAD)
taskset -c 6 timeout 40 python -B -P "$driver" "$rev" > "$out/$rev.json"
```

[a]: https://github.com/lazarevtill/Morgan/commit/d046439ec52519357627ae08ec51989b933b0056
[b]: https://github.com/lazarevtill/Morgan/commit/b4af3df76d9f25a58c9e9d4b25efed3780bec1c2
[combined]: https://github.com/lazarevtill/Morgan/commit/7314f82dc54b59d0a924f1fffd6fb2dbe26cb17f
[design]: https://github.com/lazarevtill/Morgan/blob/16e979b01e4b865b94bba320ee0939aaa00eeb4a/docs/measurements/2027-01-02-handbook-reload/protocol.md
[read]: https://github.com/lazarevtill/Morgan/blob/d046439ec52519357627ae08ec51989b933b0056/morgan_brain/surfaces/team_config.py#L145-L151
