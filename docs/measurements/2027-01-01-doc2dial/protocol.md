# Can the first heading help a reader find all the evidence for a reply?

Handbook maintainers can use this test to decide whether to investigate
grouping retrieved passages before delivery. The question is about finding
explicit source evidence for one reply inside one known document. The rule
uses the heading and the positions Morgan already returns. It needs no
adaptation of the source during retrieval and no saved dialogue state.

## Task and licenses

Reproducers should read Feng et al.'s [Doc2Dial paper][paper] and
[shared-task description][challenge]. Use the [authors' v1.0.1 archive][zip],
commit `30fa02bacefca711cc4503f118cc50365225e9b9`. IBM's [dataset card][card]
lists [CC BY 3.0][license]. Give credit to Song Feng, Hui Wan, Chulaka
Gunasekara, Siva Patel, Sachindra Joshi and Luis Lastras. The experiment
converts formatting and evaluates retrieval. Redistribute no dialogue,
source text or government pages. Run no code from the archive.

| Static input | Bytes | SHA-256 |
| --- | --- | --- |
| ZIP | 6221970 | `94499fa5259f69018d2458cb948552e7a05f424711a95a562bb9e816a515dc23` |
| `doc2dial_doc.json` | 46216432 | `547ed8ee5bfd7babdadfb6246b1b3fc5fa107a4abdef972bc63c9b717000f56f` |
| `doc2dial_dial_validation.json` | 5746065 | `9b4118e345af47451c84e8e27c1dba2844fcaafeacb059380b4ac8fbb9b62a16` |

Use validation only. The official splits share documents. Aggregate preflight
compared their identifiers and examined the record shape, span boundaries,
headings and counts. Of 4,256 agent turns, 284 follow another agent. Retain
the remaining 3,972 user-to-agent transitions in 661 dialogues. Query with
only that user utterance. No dialogue act, prior reply, reference ID, span
text, next turn or answer enters a query. The labels are the explicit set
of referenced spans for the **next agent turn**. Include preconditions,
clarifications and multipart answers. Never fill gaps between span IDs.
There is no unanswerable task here.

## Independent formatting and split

Benchmark maintainers should group all 273 validation pages before ranking.
Normalize by Python case folding and collapsing whitespace. Join pages
sharing a normalized nonempty title or full normalized `doc_text`, with
transitive closure. Key each component by the least `(domain, doc_id)`
pair. Hash UTF-8 `40129\0{domain}\0{doc_id}` with SHA-256. Use the hex
digest as group ID, the even final bit for development and the odd bit for
confirmation. Within each group use lexical page key order, then original
dialogue and turn order. Publish hashes and aggregate counts only. Score
no confirmation queries unless development justifies it.

Read page text and heading names solely from `doc_text` and `doc_html_raw`.
Use Python's HTMLParser to gather nested text of h1 through h6. Promote a
nonempty normalized LF-delimited line to a Markdown heading only when
that name occurs exactly once as a heading and once as a line. Prepend
the corresponding number of hashes and a space, preserving the original line.
The markup preflight matched 2,086 of 2,237 nonempty headings. It ignored
ambiguous matches and absent lines. Do not consult `doc_html_ts`, annotated
tags, source spans or dialogue fields during chunking. Hard-wrap body lines
every 1,200 Unicode characters, left to right, without trimming. Use Morgan's
[`_chunks`][code] on the result. Check file and chunk limits. Preserve a map
of line numbers to original character offsets. Use `doc2dial` as the source,
the 40-character release revision as commit and `page.md` for every page.
These are synthetic citation fixtures for in-memory text. No Git checkout of
the source or network service is needed.

## Rankings and budget

Retrieval engineers should use one authorized page at a time. The known page
is an input, so results say nothing about finding the right page among many.
Freeze code at `d046439ec52519357627ae08ec51989b933b0056`. Use the 20 hits
from `HandbookIndex.search(query, 20, seconds=0)` without embeddings,
decision metadata or reranking. Require equality with the local lexical rank
including identifier priority. All rerankings use only hits from their
own pool. Retain the first hit and sort the rest stably within equal exact
identifier counts. A bare identifier keeps the native order unchanged.

The candidate promotes chunks whose nonempty heading equals the first
hit's heading in the same source, commit and path. Preserve Morgan's literal
160-character heading field. Repeated names and clipping can conflate
distinct sections. Count clipped headings and repeated displayed titles.
Make no changes to Morgan.

| Arm | Input and order |
| --- | --- |
| Empty | No stored evidence |
| Source | First 20 chunks in page order |
| SQL | In-memory FTS5 `unicode61` on `Chunk.searchable`, quoted OR of distinct sorted casefolded Morgan `WORDS`, BM25 then source index |
| SQL group | Same-heading promotion after first SQL hit, retaining original order within groups |
| Morgan | Unchanged lexical hits |
| Near | Remaining Morgan hits by absolute distance between first line numbers and the first hit's start |
| Overlap | Remaining Morgan hits by descending unique query-word overlap with heading, using casefolded `WORDS` |
| Group | Proposed promotion on Morgan hits |
| Blind | Morgan lexical rank with the separate heading field blank during indexing only |
| Blind group | Promotion after first blind hit using the original displayed heading |

SQL has no identifier boost. Keep native identifier rules on all Morgan
arms. Use the original payload on every arm. Admit up to three whole chunks
per reply. Encode a compact UTF-8 JSON array of `Chunk.payload()` objects
with `ensure_ascii=False` and no extra spaces. Count brackets, separators,
metadata, escapes and text within **3,600 bytes**. Skip each overflowing
chunk and continue down that arm's list. Assert all single hits fit. Track
fetched bytes for the full top 20 before packing and delivered bytes,
words (whitespace-separated) and [WordPiece][tok] tokens of the full array
without special tokens, truncation or padding. The tokenizer is from
[MiniLM-L3-v2][model], Apache-2.0, 466,248 bytes, SHA-256
`a9576e4dadfe7f78f071a1c00ba6902cc83ec6ed7e9b590ee974950bd4d54393`.
Token counts describe this serialization and vocabulary alone.

## Scoring and stopping rules

Evaluators can map labels after freezing the source mapping. Each required
span needs every non-whitespace character of its original half-open interval
in delivered source lines. Validate offsets against `text_sp`. Score
unmappable requirements as failures and count them. Metadata and repeated
heading text confer no credit. A span crossing a chunk boundary needs both
chunks. Include every question and report a separate primary stratum where
requirements occupy at least two distinct source chunks. Only those questions
can need more than the retained first hit. Count cases exceeding the budget.

Use paired all-required recall at three, mean across qualifying replies
per component, then equal mean across those components. Also report pooled
success, single- and multi-chunk counts, mean fraction of complete spans,
MRR and binary nDCG@3 on chunks containing any required source character.
The ideal ranking uses the first three relevant chunks irrespective of byte
fit. The oracle covers a reply if the first Morgan hit and all other required
chunks in the pool fit together. Ignore ordering restrictions for that bound.
Never use an oracle ranking to retrieve.

Compare Group with the strongest of **all other arms** on the primary
metric. Require at least 25 contributing components, five percentage points
of gain and a positive 95% paired lower bound. A structural reorder must help
at least one extra reply per twenty on this target task to warrant dense
evaluation. Resample whole contributing components with replacement 10,000
times using Python `random.Random(301).choices` on sorted group IDs. Reselect
the strongest rival per draw. Report sorted positions 250 and 9,750 counted
from one. Also require overall pooled success within two points of Morgan
and at most 10% more total delivered tokens. Stop if any gate fails, even
when the oracle succeeds. Any source mismatch stops the trial.

Only a passing development result warrants a new registration for offline
dense, fusion and confirmation. Keep the official test partition out.
No answer model, provider, GPU, downloaded weights, private memory or
external service. Use one CPU at a time, 512 MiB RAM and 40 MiB new scratch
per execution, ten minutes per run. Freeze the code and hashes before the
first development score. Repeat the decision independently.

[paper]: https://aclanthology.org/2020.emnlp-main.652/
[challenge]: https://aclanthology.org/2021.dialdoc-1.1/
[zip]: https://raw.githubusercontent.com/doc2dial/doc2dial.github.io/30fa02bacefca711cc4503f118cc50365225e9b9/file/doc2dial_v1.0.1.zip
[card]: https://huggingface.co/datasets/IBM/doc2dial/blob/fc8ede49f0d67fcb21dbcbc1bde387a6ef7a126b/README.md
[license]: https://creativecommons.org/licenses/by/3.0/
[code]: https://github.com/lazarevtill/Morgan/blob/d046439ec52519357627ae08ec51989b933b0056/morgan_brain/team_handbook.py
[tok]: https://huggingface.co/sentence-transformers/paraphrase-MiniLM-L3-v2/resolve/4ca70771034acceecb2e72475f72050fcdde4ddc/tokenizer.json
[model]: https://huggingface.co/sentence-transformers/paraphrase-MiniLM-L3-v2/tree/4ca70771034acceecb2e72475f72050fcdde4ddc
