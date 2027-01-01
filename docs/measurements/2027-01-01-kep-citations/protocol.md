# Can reordering find a cited handbook paragraph?

Handbook maintainers can use this screening experiment to decide whether
ranking alone can put the referenced paragraph first. An agent knows an ID
and a table-of-contents link, for example `KEP-3022 #motivation`.
A hit on the file, front matter, heading or TOC alone cannot answer that
request. The [prior AIP study][aip] found no substantive evidence for bare
keys. A [literal incident][rule] must keep priority. No change to Morgan
is authorized by a successful screen.

## Freeze the source before scoring

Reproducers should use the [Kubernetes enhancement proposals][source] at
`fd4dc6c74202fecb24a11a4121566b2b0e2123f9`, Git tree
`555a7633692be9e68c03fa39eab28771e18f9626`, [Apache 2.0][license].
Use only regular Git files with a path of the form
`keps/sig-GROUP/NUMBER-slug/README.md`, a decimal proposal number
and adjacent `kep.yaml`. Match a plain numeric `kep-number` in that
file to the directory. Check both blob IDs. Keep the files intact, with
original case, paths, lines and no synthetic metadata or status. Record
hashes and offsets only. Do not execute any source from the corpus.

The tree inventory contains 55 candidate paths for apps and scheduling.
Exclude 3022, the [examined example][example], before selection. Use all
others for development. Reserve storage and CLI, 87 paths, for a later
study. Freeze their names and blob IDs only. Remove any duplicate number
or mirrored body across splits from confirmation. Do not load confirmation
text in this study. Sort files by SHA-256 of the UTF-8 path. There is no
model, prompt, randomness in selection or generated answer.

Apply actual handbook limits including 64 KiB, path, encoding, admission,
1,200-character lines and splitting. Count and explain every failure.
Do not trim inputs to fit. Stop above 4,096 indexed chunks or below 20
distinct admitted proposals with labelled targets. Count every admitted
file in the retrieval corpus, even those without a target.

## Identify gold passages independently

Labelers should give each proposal at most one vote. In order, try the
[standard headings][template] Motivation, Summary, Goals. Choose the
first with an exact Markdown TOC link `[Title](#lowercase)` and exactly
one matching ATX heading, ignoring case and outer whitespace. Require
the link before the heading. Skip examples inside fenced code and HTML
comments. Treat repeated targets as ambiguous and record them. Use the
first blank-line-delimited prose paragraph below that heading and before
the next heading. Skip comment, code, table, HTML, quote and list blocks,
template placeholders and paragraphs with fewer than eight words.
Do not skip ahead to easier labels after selecting a valid paragraph.

Record inclusive one-based lines, raw paragraph SHA-256 and fragment.
Retain a labelled target even when no single indexed passage covers it.
Separately report missing targets, unavailable files and split paragraphs.
Freeze the full label manifest before ranking. Check a deterministic
sample manually against the public source.

## Compare on the same questions

Evaluation engineers should score a single returned section per question
on Morgan `d046439ec52519357627ae08ec51989b933b0056`,
using unprepared lexical handbook search and the same indexed snapshot.
A hit must match the pinned commit, path, section text and cover every
gold line. For each label send `KEP-N #fragment`. Compare unchanged rank
one, the same request with `KEP-` removed, and a client on each result
list picking the first matching numeric directory and exact heading in
the first 20, abstaining if absent. Give an empty-context reader zero
evidence. Report a direct pinned file and heading lookup separately for
callers that already have the tree. Count bytes of compact UTF-8 JSON
handbook responses including all discarded matches and distinguish those
from raw file bytes read. One call per strategy and no combined lookups.

Measure optimistic Hit@1 ceilings with perfect relevance labels for
the raw first 20, their maximum exact-identifier-count tier and the
maximum tier over the entire ranked list. Use tier zero when there are
no literal matches. The tier within 20 bounds a reranker respecting
today's ordering contract. Also report raw MRR@20 and top-20 recall.
For a single relevant target nDCG@20 uses reciprocal log2(rank + 1).
A passage spanning chunks receives zero credit for all one-chunk methods.

## Stop before a ranking change

Reviewers should reject reordering if even the first-20 literal tier
cannot beat the strongest existing service client by five percentage
points on the paired questions. Five points is one extra recovery per
20 referenced sections. Estimate the 95% paired percentile interval
over 10,000 proposal draws with replacement using seed 3022. Require
a positive lower endpoint too. A positive screen only warrants a new
protocol with absent, ambiguous, wrong-version and access controls,
a real candidate and independent held-out validation. Direct Git access
may make a service change unnecessary. Preserve that comparison.

Use CPython 3.12, one CPU per run, 384 MiB RAM, 32 MiB scratch and ten
minutes per run. Use only pinned public data and offline ranking. No
assessment of intent, broader QA, generated answers or model quality.

[source]: https://github.com/kubernetes/enhancements/tree/fd4dc6c74202fecb24a11a4121566b2b0e2123f9/keps
[license]: https://github.com/kubernetes/enhancements/blob/fd4dc6c74202fecb24a11a4121566b2b0e2123f9/LICENSE
[template]: https://github.com/kubernetes/enhancements/blob/fd4dc6c74202fecb24a11a4121566b2b0e2123f9/keps/NNNN-kep-template/README.md
[example]: https://github.com/kubernetes/enhancements/blob/fd4dc6c74202fecb24a11a4121566b2b0e2123f9/keps/sig-scheduling/3022-min-domains-in-pod-topology-spread/README.md
[aip]: https://github.com/lazarevtill/Morgan/blob/e5cd07c99b98d2e7ded923f7514e774add37228f/docs/measurements/2027-01-01-decision-lookup/README.md
[rule]: https://github.com/lazarevtill/Morgan/blob/d046439ec52519357627ae08ec51989b933b0056/docs/TEAM_MEMORY.md#decisions-in-the-handbook
