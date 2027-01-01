# Date contrast decision log

Research leads can use this ledger to see what was eligible for selection,
which simple controls beat the candidate and which questions remain open.
The [development run](README.md) used the memory package from `d046439e`.

| Hypothesis | Owner | Baseline | Candidate | Dataset | Quality delta | Cost delta | Security | Independent reproduction | Decision | Evidence | Next step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Query terms near a year identify the correct period | Retrieval engineer | Strongest rival, year count then source order | Hybrid top 20, year count then proximity | TimeQA train, 191 pairs on 37 pages | −8.35 points on page means, five more wrong firsts | −2,180 tokens versus the registered year plus SQLite control | Public text, offline, no service | Same ordered output and all gates on CPU 9 | REJECT | [Comparison](run-9.json) | Keep official test closed |
| A simpler year tie rule transfers to Morgan | Research lead | Date-aware conventional retrieval | Literal year count on Morgan's shortlist | Same development panel | 675 complete versus 667 for year plus SQLite, 66 pairs each | 210,763 versus 210,888 tokens | Same limits | Identical exploratory counts | DEFER | [Scores](run-4.json) | Require an independent task and preregistration |

## Experimental boundaries

Maintainers can check the graph to distinguish the existing ranking API
from the proposed client-side ordering and scoring steps. All new code lives
under this report. No dependency, metadata, permission or configuration was
added to Morgan.

```mermaid
flowchart LR
    Input[One known page and question] --> Lex[SQLite and handbook lexical]
    Input --> Dense[Local MiniLM]
    Lex --> Orders[Base and fusion orders]
    Dense --> Orders
    Orders --> Year[Year count on top 20]
    Input --> Whole[Whole page year count]
    Year --> Proximity[Distance on ties]
    Whole --> Pack[Two whole passages within 2400 bytes]
    Orders --> Pack
    Year --> Pack
    Proximity --> Pack
    Pack --> Check[Pair and full-panel scores]
    Gold[Reference offsets] --> Check
    Check --> Stop[Development veto]
```

## Ranked follow-up

Benchmark designers should retain the strongest simple control when setting
the next budget. Each option below addresses a different transfer risk.

1. Check evidence recovery with native handbook chunks on an unrelated
   document collection. This tests a source boundary the present study bypassed.
2. If evaluating historical retrieval again, compare incoming year tokens
   with independently supplied dates. Preserve reviewed decision validity
   and exact identifiers before ordering eligible passages.
3. Defer learned date extraction, graph changes and model downloads.
   The extra proximity calculation lost even on an identical candidate pool.
   No portable advantage or reliable abstention benefit was demonstrated.

Only a public page and its question were in scope. Authorization, source
corrections, deletion, restart, export and restore remain subject to Morgan's
existing controls. No result here exercises those deployment guarantees.
