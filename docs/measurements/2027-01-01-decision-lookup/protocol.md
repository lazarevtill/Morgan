# Does a decision ID retrieve the document that declares it?

Handbook users can use this test to check the [named decision contract][contract].
A superseded document should still be findable by its own ID. Listing the right
document and returning the text of its decision are separate outcomes.

## Competing explanations

Retrieval maintainers should compare these methods on identical pinned documents.

1. A, [unmodified Morgan][base]. It rewards an exact incident-style key in
   a path, heading or body. Mentions can compete with the declaration.
2. A client inspects up to 20 returned sections for an exact declaring
   document and moves the first such section to the front. This is the
   largest supported service read. It cannot recover an omitted document.
3. A direct per-space map from reviewed decision ID to file. This is a
   perfect document reference on the generated data. It needs access to all
   declarations. It is a control for identity, not for general search.
4. C, Morgan with one change after ranking. Promote the first existing
   literal hit from the declaring document. If reranking cut it off,
   recover that document's best literal hit before reranking. Do not
   invent a section or change which texts go to models.

Use only trimmed, bare ASCII keys that satisfy Morgan's existing
`IDENTIFIER` pattern. Require exactly one case-insensitive declaration
in the space. Treat a collision as ambiguous even if one spelling matches.
With no `as_of`, a declaration takes priority over an incidental reference
to the same key. Leave descriptive queries, bare incident keys without
declarations, multiple keys, unknown IDs and all dated requests unchanged.

## Fixtures and scoring

Benchmark engineers and the independent fixture author should freeze separate
synthetic panels before product work. Development uses seed 43711. Confirmation
uses 58963, different ID ranges, text and layouts. No public ADR corpus with
independent labels is assumed. Each panel has 48 old, superseded decisions
in independent families. Cross each of six conditions with eight families.

- The successor names its predecessor only in `supersedes`.
- An unrelated passage mentions the ID repeatedly.
- A competing heading names the decision.
- A competing filename contains the ID.
- An original document now lives at a different path.
- At least 21 other sections contain the ID, beyond one reranker window.

For half of each group the owner contains the ID only in front matter.
In the other half a titled passage also includes the ID. Supply the literal
old ID as the query with balanced case and whitespace variants. Vary filenames,
text length and document order. Never infer the owner from a filename.
Use real Markdown parsing, approved metadata and Git citations or deterministic
exact stand-ins for the pin during ranking. Recheck actual pins at service level.
Reserve the second panel until A and C pass the development comparison.
Record hashes of inputs and full ordered responses. Recheck reversed file order.

Use lexical-only ranking, deterministic hybrid with a constant nonzero
embedding and hybrid with a fixed reverse reranker. These exercise call paths
without measuring a model. Run limits 1, 3, 8 and 20. Require each shorter
list to match the corresponding prefix. Record document Hit@1, Hit@3,
Hit@8, MRR@20 and the number unseen at 20. For substantive coverage use only
titled owner sections with content, excluding front matter. Report Hit@1,
Hit@3 and MRR@20 separately. Count each family once per mode and order.
Use a paired percentile bootstrap over the 48 families, 10,000 samples
with seed 301, sorted ranks 250 and 9,750 for the change in document Hit@1.

## Acceptance and stopping

Reviewers should stop before product work if A already meets the ownership
contract or if no recoverable error exists. C must get 48/48 declarations
first in every mode, order and panel. Require at least five percentage points
above A with a strictly positive lower bound per mode and order. Parity with
direct lookup establishes correct identity only. A client workaround that
always ties C must be reported. Reject a loss above two points on substantive
Hit@1, Hit@3 or MRR. Require a separate five-point gain on both panels for
any claim of improved passage access.

Require identical response fields and original order apart from the one
promoted hit and the item displaced at a limit. Preserve all literal-only
results and citation bytes. Check unchanged behavior on unlisted and
ambiguous decisions, absent keys, incidents, prose, mixed IDs and historical
boundaries just before and at replacement. Check stale pins, scoped spaces
with overlapping IDs, denied reads and reloads. Any integrity failure stops
the change. No model calls beyond local doubles, no new dependency, cache,
persistent state, schema, client, route or configuration.

Use CPython 3.12.3, hash seed zero, one thread and offline temporary
workspaces. Cap each arm at four minutes, 512 MiB and 64 MiB scratch.
Replicate on a separate checkout on the same host. Keep data and execution
orders visible. This study makes no latency, production-frequency or general
question-answering claim.

[contract]: https://github.com/lazarevtill/Morgan/blob/9226100f5596468749b3f58f12690eca59c704ae/docs/TEAM_MEMORY.md#decisions-in-the-handbook
[base]: https://github.com/lazarevtill/Morgan/blob/9226100f5596468749b3f58f12690eca59c704ae/morgan_brain/team_handbook.py#L393-L484
