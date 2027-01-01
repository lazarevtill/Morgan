# Can one verified generation read cover the extra identity check?

Import and storage reviewers can use this registration to decide whether a
narrower change can meet the [original gates](protocol.md). [C](revision.md)
met all development correctness checks. At 128 messages it failed mean CPU
on CPU 4 (+41.47%, +107.98 microseconds per message). It passed on CPU 9
(+32.81%, +94.41 microseconds). Both 384-call controls passed. The first
384-call attempt on CPU 9 [aborted](C-operator-9.json) before any score.
It hit an error starting a thread under a 512 MiB virtual address limit.
The complete rerun used RSS monitoring and peaked at 53,100 KiB for one
process. The cause is unconfirmed. Keep C rejected.

## Isolated change

Storage maintainers should examine [preparation][prepare]. A caller that
supplies an expected generation gets two consecutive reads of the singleton
in the same [SQLite snapshot][snapshot]. One obtains the generation used
after embedding and the next checks it against the caller's expectation.
Nothing runs between them. Have the check return the database value and use
that value in both places. Preserve the read when there is no expectation.

D combines B's one continuation lookup with this narrower read path. Leave
C's refactor out. Keep the caller's input validation, failure priority,
transactions, post-embedding and write-time checks, import completion check
and both validations of parent identities. No generation or event can be
cached across calls. Compare main with D, including [B alone](B-cost-4.json)
as the prior ablation. Count actual reads on a disposable connection outside
timing. Against main require no extra SQL on one-piece exact imported turns,
one fewer generation query per preparation with an expectation, and unchanged
checking on unguarded calls. The atomic pair must still check before preparing
either event and inside the write transaction. Verify stale-generation
failure before embedding and rollback after an intervening forget.

## Promotion rule

Reproducers must retain **every** gate in [C's registration](revision.md).
Compare D with unchanged main on both CPUs at both lengths without modifying
the cost drivers. The two logical CPUs belong to a single host. Verify both
operating systems on development. Do not run confirmation until both sets
of gates pass. Only on success require an independent confirmation of the
new and old behavior on seed 86143. Include full import, erasure, turn, fact,
revision and index tests. Check the prior preview change in combination.
At most one worker, 512 MiB RAM per run, 100 MiB scratch, 15 minutes per run.
A pass would support detecting omitted source evidence within these limits.
It would establish no speedup.

[prepare]: https://github.com/lazarevtill/Morgan/blob/d046439ec52519357627ae08ec51989b933b0056/morgan_brain/memory/module.py#L244-L249
[snapshot]: https://github.com/lazarevtill/Morgan/blob/d046439ec52519357627ae08ec51989b933b0056/morgan_brain/memory/store/transactions.py#L11-L26
