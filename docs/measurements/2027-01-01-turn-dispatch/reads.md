# Direct recall during maintenance

For retrieval maintainers, this control asks how much embedding work preserves a complete
read while another connection erases records. It also tests whether a chat guard changes
direct reads. Freeze both panels and their manifest hashes before running any case. Use
main `d046439ec52519357627ae08ec51989b933b0056` and an isolated, offline Python 3.12
environment. This is a diagnostic, with no change to the public retry policy.

## Workload and boundaries

Reproduction engineers use a two-connection schedule to avoid dependence on scheduler timing.
Create a fresh temporary SQLite database for each case through `open_db`. Give each connection a
gate. Use a fixed UTC clock, a recording 16-wide fake embedder and overlapping query words in
records for the selected project, a sibling project and another owner. Vary IDs, word choices
and insertion order with the seed. Use no owner data, provider or external model.

| Panel | Seed | Erasure counts N | Query languages | Erased scopes | Cases |
| --- | ---: | --- | --- | --- | ---: |
| Development | 44291 | 0, 1, 2, 5 | English, Russian | selected, sibling, other owner, empty | 32 |
| Confirmation | 81217 | 0, 1, 2, 7 | English, Russian | selected, sibling, other owner, empty | 32 |

Reset counts after seeding. On each of the first N query embeddings, compute a vector, check
that the reader holds no transaction, then commit exactly one controller erasure through its
gate before returning the vector. Capture the controller's data version before a verified
temporary snapshot for each forget. Pass it as `unchanged_since`. No direct generation edits.
Stop the hook after N. Reopen and issue a fresh request with the hook disabled.

## Acceptance and alternatives

Reviewers should reject a change to direct recall for any difference in completion, current
scope, returned order, reason, committed operations or logical embedding calls. Expect all
requests to complete on main, with N+1 embeddings on the scheduled request and one more
on the explicit read. Expect empty only after committed erasure of the selected project.
Require one final recall log per completed request, no query text in it and no open transaction
after the request. Report actual successful erasures separately. Check keyword-only recall
without an embedding and a concurrent unrelated ordinary write without a retry. Exercise
rollback, cancellation, provider errors and embedding swaps in the regression suite.

Model caps of one, two and three attempts arithmetically. For a cap C, a request completes
if N is less than C. Count min(N+1, C) query embeddings and min(N, C) committed callbacks.
A lost completion disqualifies a transparent cap. The application already requires one
same-width swap to recover in [the reembedding tests](../../../tests/integration/test_reembed.py).
Do not credit unscheduled callbacks, changes in completion rate or fewer logical calls as
measured provider savings. These finite schedules say nothing about field frequency.

Use at most one core, 512 MiB RAM, 32 MiB temporary fixtures at a time and five minutes per
panel. One run at each revision and one independent replay suffice for deterministic counts.
Any missed operation, stale result or wrong scope stops the comparison.
