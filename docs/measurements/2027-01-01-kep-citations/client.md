# Can an existing client follow a cited section more reliably?

Client maintainers can use this follow-up to test a navigation rule without
adding a service feature. [The first screen](protocol.md) stopped the
proposal to rerank literal hits. It exposed a different problem. For all
52 labelled development questions the numeric request retrieved a passage
with the right heading in the right file within 20 results. Sorting by
relevance still led to the wrong paragraph 14 times. These inspected
failures motivate this test. They cannot provide independent confirmation.

## One bounded read

Implementers should keep the existing `N #fragment` query and limit 20.
Select one unmodified returned section. Use only the authorized response
and the caller's expected source, commit, number and heading. Require the
exact source, commit and numeric proposal directory. Trim and case-fold
the heading. Abstain if no matched path exists or several do. Choose the
smallest first line among matching sections, breaking ties by original
rank. This is the earliest observed passage. A partial response cannot
prove that it contains the opening or that the whole tree is unambiguous.

Compare the [four earlier clients](score.py.txt) on the identical response
budgets, the same selector on the original `KEP-N` query and a simpler
opening detector. The latter takes the first matching numeric-query hit
whose first line is a Markdown ATX heading for the fragment. Also compare
SQLite sorting the same filtered response by line and rank, SQLite FTS5
BM25 with the numeric terms over the same searchable fields and the line
selector, and an indexed lookup by number and heading over all chunks.
Keep the last two local controls separate. They require the corpus.
Check the indexed lookup against the pinned-file first-section control.

## Freeze and measure

Evaluators should reuse the original unmodified labeler, chunking, lexical
ranking, scoring, corpus order, no-model settings and access boundary.
Report Hit@1 for one complete labelled paragraph, abstentions, false
selections, first-20 membership, compact response bytes including discarded
hits, and SQLite index build cost and bytes. Charge one request per client.
Retain every split paragraph as a miss. Test an absent proposal and absent
heading per target, plus synthetic wrong source, wrong pin, ambiguous path,
an absent opening and duplicate-heading controls. Never infer access to
another source. Test the selected citation against the actual snapshot.

Use [the original manifest](manifest.json) on development. Freeze the new
script and synthetic checks before ranking. Open the 87 reserved paths
only if development passes. Use one fixed space per SIG, storage and CLI.
In each one use the previous path-hash order and admission checks. Remove
overlaps by numeric ID or Markdown blob as recorded before reading the text.
Retain admitted unlabelled proposals as distractors. Freeze all exclusions
and labels before any scoring. Stop if either space exceeds 4,096 chunks
or if fewer than 30 distinct confirmation labels survive. Weight each
proposal once across the two spaces and report each space separately.

## Acceptance

Reviewers should advance this as a client example only if, on development
and again on confirmation, it meets every requirement below.

1. Gain at least five percentage points against the strongest earlier
   client, with a positive paired 95% lower endpoint. Re-select the
   strongest whole client in each of 10,000 proposal bootstrap draws,
   seed 3022, using the previous nearest-rank method. Five points means
   one more complete reference in 20 requests.
2. Retain every correct numeric first-match citation. Recover at least
   as many targets as the opening detector. Prefer the simpler option
   on a tie. Use no more bytes or requests than numeric first-match.
3. Match the response-only SQL ordering exactly, with zero wrong-pin,
   wrong-file or wrong-heading returns and zero false returns on absent
   controls. Wrong paragraphs in the right section count as quality misses.

Stop on a development failure. Do not use the held data to tune a rule.
One CPU, 384 MiB RAM, 32 MiB scratch and ten minutes per panel. Report
limits for readers without local access and for readers who can use
direct lookup. No server modification, model or general QA claim follows.
