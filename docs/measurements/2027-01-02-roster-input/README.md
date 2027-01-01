# Reading a team roster in bounded blocks

**Accept for review.** Team service maintainers can reduce the peak of temporary Python
allocations when reloading ordinary rosters. In confirmation, a 40-agent grant change
used about 130 KB at its peak, down from 16.82 MB. With 1,280 agents, the peak fell
from 16.79 MB to 2.21 MB. Both operators observed the same grant decisions.

[Main][a] asks for the 16 MiB file limit plus one byte in a single read. Even a small
file can trigger that allocation. [The candidate][b] reads into `io.BytesIO` in blocks
of at most `io.DEFAULT_BUFFER_SIZE` (8 KiB here). It still checks for a byte beyond
the limit and passes the complete accepted input to the same decoder and validator.

## Paired results

Reviewers can compare both sizes and the four controls against the [frozen gates][freeze].
The table gives median incremental peak bytes traced by Python across six runs per cell.
Parentheses give the range when values varied. Changes are median paired percentages
except where the difference was exactly 80 bytes. Each run includes the full service
startup or reload. Fixture construction and result verification happen outside tracing.

| Panel | Operation | Agents | Input bytes | A peak bytes | B peak bytes | Change |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Development | Small reload | 24 | 2,474 | 16,820,309 (16,820,309–16,820,321) | 102,712.5 (102,633–102,736) | −99.39% |
| Development | Large reload | 960 | 89,034 | 16,787,226 | 1,634,898 (1,634,794–1,634,898) | −90.26% |
| Development | Startup | 24 | 2,474 | 16,782,478 | 72,552 (72,469–72,636) | −99.57% |
| Development | Expansion | 960 | 89,042 | 16,787,250 | 1,634,954 | −90.26% |
| Development | At limit | 960 | 16,777,216 | 34,289,591 | 34,289,671 | +80 bytes |
| Development | Over limit | 960 | 16,777,217 | 16,788,762 (16,788,602–16,788,922) | 17,315,745 | +3.14% |
| Confirmation | Small reload | 40 | 3,937 | 16,820,309 (16,820,264–16,820,321) | 130,229 (129,110–130,255) | −99.23% |
| Confirmation | Large reload | 1,280 | 118,565 | 16,787,226 | 2,211,416 | −86.83% |
| Confirmation | Startup | 40 | 3,950 | 16,782,478 | 100,492.5 (100,385–100,542) | −99.40% |
| Confirmation | Expansion | 1,280 | 118,565 | 16,787,250 | 2,211,440 (2,210,888–2,211,440) | −86.83% |
| Confirmation | At limit | 1,280 | 16,777,216 | 34,513,340 | 34,513,420 | +80 bytes |
| Confirmation | Over limit | 1,280 | 16,777,217 | 16,788,602 | 17,315,745 | +3.14% |

Every small and large pair cleared both requirements of 50% and 4 MiB saved.
Rejecting oversized input cost up to 527,143 additional traced bytes. No control
exceeded both 10% and 1 MiB median growth. The two largest files use trailing
spaces to exercise the byte limit. Their agent counts stay fixed.

## Safety and limits

Operators can check whether those savings preserve access and failure behavior.
Each run verified all principals, direct and inherited grants, the space catalog
and authenticated and anonymous HTTP responses. Every oversized reload retained
the prior service at generation five. All input and behavior digests matched
between arms and operators within each panel.

The separate [controls](controls.py.txt) matched on [A](controls-main.json) and
[B](controls-candidate.json) apart from revision. The 21 file cases cover segmented
reads, late I/O errors, UTF-8 boundaries, invalid suffixes, duplicate fields, byte
limits and legacy grant expansion at 65,536 bytes. Four in-process reloads cover
refusal, independent revocation, denial after a withdrawn revocation and a valid
grant change. The reload receipts hash templates before temporary path substitution.
The candidate passed 396 local tests and 10 subtests, Ruff checks and formatting,
mypy and Bandit.

- In the [address-space diagnostic](address.md), B loaded both development rosters
  with 8 and 12 MiB extra headroom. A raised `MemoryError` at those settings.
- [Resident memory](rss.md) varied with fixture generation and run order.
  No consistent reduction in whole-process peak RSS was established.
- The separate [handbook diagnostic](handbooks.md) retained both lexical rebuilds
  and reduced median peak traced allocation by 55.70% on the exposed access change.

These are repeatability checks on synthetic inputs on one host. They cannot
estimate production frequency, latency, retrieval quality or long-term memory use.
The benchmark used no model or external service.

## Reproduction

Independent engineers can follow the [protocol](protocol.md) with LF files,
CPython 3.12.3 and the dependency versions checked by [the driver](bench.py.txt).
Use clean Linux checkouts, isolated output directories and one CPU per operator.
CPU 11 ran AAA then BBB and CPU 8 ran BBB then AAA. Each process handled one
panel. Pair by ordinal within operator and panel. Both development comparisons
passed before confirmation.

| Panel | Primary CPU 11 | Independent CPU 8 |
| --- | --- | --- |
| Development | [A](primary-dev-a.jsonl), [B](primary-dev-b.jsonl), [scores](primary-dev-score.json) | [A](replica-dev-a.jsonl), [B](replica-dev-b.jsonl), [scores](replica-dev-score.json) |
| Confirmation | [A](primary-confirm-a.jsonl), [B](primary-confirm-b.jsonl), [scores](primary-confirm-score.json) | [A](replica-confirm-a.jsonl), [B](replica-confirm-b.jsonl), [scores](replica-confirm-score.json) |

To rescore all four receipt sets, set `study` to this directory's absolute path.
Run the following Bash commands from each product checkout in the protocol
environment. Use a fresh private `out` directory. The last comparison checks the
separate control receipt for that revision.

```bash
set -euo pipefail
A=d046439ec52519357627ae08ec51989b933b0056
B=0fcbd6e09d02cb52093bf54fc177c31406c75149
export PYTHONPATH="$PWD"
rev=$(git rev-parse HEAD)
case "$rev" in
  "$A") arm=main ;;
  "$B") arm=candidate ;;
  *) exit 1 ;;
esac
for operator in primary replica; do
  for panel in dev confirm; do
    prefix="$study/$operator-$panel"
    python -B -P "$study/bench.py.txt" score "$panel" "$prefix-a.jsonl" "$prefix-b.jsonl" "$B" \
      | cmp - "$prefix-score.json"
  done
done
taskset -c 6 python -B -P "$study/controls.py.txt" "$rev" > "$out/$rev.json"
cmp "$out/$rev.json" "$study/controls-$arm.json"
```

[a]: https://github.com/lazarevtill/Morgan/commit/d046439ec52519357627ae08ec51989b933b0056
[b]: https://github.com/lazarevtill/Morgan/commit/0fcbd6e09d02cb52093bf54fc177c31406c75149
[freeze]: https://github.com/lazarevtill/Morgan/blob/69af3a0ec76021bcf5b60d3035b9051be84dab73/docs/measurements/2027-01-02-roster-input/protocol.md
