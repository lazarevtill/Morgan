# Can a second keyword query find missing sources?

Retrieval maintainers can test a client strategy on new questions that need evidence
from multiple pages. First establish whether we have enough independent projects.
This is a new study. Leave the [failed MuSiQue split][prior] and all earlier confirmation
panels unchanged. Use Morgan `d046439ec52519357627ae08ec51989b933b0056` throughout.

## Inputs and rights

Benchmark engineers should use the [2WikiMultihopQA development file][file] from
[Xanh Ho's dataset card][card], marked Apache-2.0. The [paper][paper] by Xanh Ho,
Anh-Khoa Duong Nguyen, Saku Sugawara and Akiko Aizawa describes the generation process,
four question types and distractors chosen with bigram retrieval and entity type.
Use the [authors' labels][schema] for supporting titles and zero-based sentence indices.
The license declaration does not resolve all rights to underlying Wikipedia passages.
Keep the public text local. Publish hashes, counts, identifiers and numeric outcomes only.
Read the file as data. Never load a dataset script, execute text or send it to a provider.

The pinned Parquet file has 30,056,098 bytes and 12,576 questions, SHA-256
`c0d8b60b9026b728fb07ad74c5252a0f188f6942e8ba5c02df4dfa369502ea8d`. Read only `_id`,
`type`, `question`, `context` and `supporting_facts`. Use PyArrow 24.0.0 in batches of 64
with one thread. Do not load answers or reasoning chains. Treat a malformed file, repeated
ID, unknown type or invalid structural field as an input error. Map hyphens and spaces in
type names to underscores. Keep comparison, inference, compositional and bridge_comparison.

## Protect earlier tasks

Reviewers should compare normalized whole questions with the five earlier workloads below.
Use all available questions for each listed file, including both panels. Use only for
exclusion. Include MuSiQue's component questions and all Doc2Dial validation user utterances.
Use the exact file hashes, attribution and licenses linked below. No prior labels enter
the reader. Other studies, aliases, paraphrases and pretraining contamination are not
controlled. Disclose these limits.

- [SQuAD and MuSiQue][prior] use `squad-dev.json` and `musique_ans_v1.0_dev.jsonl`.
- [HotpotQA][hot] uses `hotpot-256.json`, the pinned 256-question cohort.
- [QuAC][quac] uses `quac-v02.json`, validation v0.2.
- [Doc2Dial][dial] uses `doc2dial_v1.0.1.zip`, the validation dialogue JSON only.

Use [the title screen][screen] for NFKC, case folding and runs of Unicode alphanumerics as
tokens. Nonempty normalized keys are token tuples. Hash compact JSON arrays encoded as UTF-8
without ASCII escaping, using SHA-256 and ascending hex order. Admit questions and each
`title + "\n" + body` with the same lexical and credential screen. The body is the supplied
sentences joined with one space after stripping each sentence. Do not rewrite the title.

## Freeze independent projects

Study designers should build a balanced test with disjoint sources. This is a transfer
sample, not an estimate for the original benchmark distribution. Keep exactly ten supplied
contexts per retained question, including distractors. Reject the entire question if any
input is inadmissible, normalized title, question or body is empty, a support pair does
not resolve to one title and nonempty sentence in range, the number of distinct supporting
paragraphs differs from two (four for bridge_comparison), or the normalized question is
protected. Record reasons by type and disclose counts that overlap.

Use seed 51719 and project numbers 0 through 95. Development uses numbers divisible by
three, confirmation all others. Each project has 16 slots. Fill the first four rounds in
the order inference, bridge_comparison, comparison, compositional. This reserves at least
one example per type in every project. Fill the last 12 rounds from all remaining types.
In each round visit projects by digest of `[51719,"project",round,number]`, zero-based.
Visit eligible rows by digest of `[51719,"row",_id]` within each type. In open rounds visit
the remainder in that same hash order across types. Never reuse or reconsider a consumed row.

For each slot, take the next eligible row. Discard it and keep looking if its normalized
question was selected before, or if any normalized title or body including distractors
already belongs to another project. Keep separate key spaces for questions, titles and
bodies. On acceptance bind all keys to this project. Within each project retain each
distinct (title, body) once. Bind each gold source to the exact text in its own supplied
pool. Recheck all splits for shared keys at the end.

Report all 12,576 rows by disposition, type mix, sizes, duplicate counts and ordered
membership and source digests. Require all 32 development and 64 confirmation projects
to fill, each with at least 80 distinct records, and no shared question, title or body
keys across projects. Stop without ranking on any failure. No replacement seed.

## Cost and deliverables

Reproducers should use Windows x64, Python 3.12.10 and a single thread per process.
Limit each screen to 1 GiB RAM, 100 MiB extra data, ten minutes and two independent
operators on the same machine. Use local copies of already pinned inputs. No changes to
a database, network services, downloads of models or GPU runs. Freeze the screen code
first. The next design must fix the ranking policies and statistical gates before ranking.
The hypothesis is that a second scoped keyword lookup using adjacent names in the first
three passages can recover missing sources more often than deeper single-call retrieval,
plain feedback, dense retrieval and standard rank fusion. A stand-alone SQLite version
of the same method is required to distinguish the client policy from Morgan's contribution.

[prior]: ../2026-12-31-title-links/protocol.md
[file]: https://huggingface.co/datasets/xanhho/2WikiMultihopQA/blob/612bc5039a457880d9e7d84c3b0a4cf154b70e4f/dev.parquet
[card]: https://huggingface.co/datasets/xanhho/2WikiMultihopQA
[paper]: https://aclanthology.org/2020.coling-main.580/
[schema]: https://github.com/Alab-NII/2wikimultihop
[hot]: ../2026-12-30-relay-hotpot-retrieval.md
[quac]: https://github.com/lazarevtill/Morgan/blob/7bbd8baeba981bba29a6e83131974484177e0fb1/docs/measurements/2027-01-01-quac/protocol.md
[dial]: https://github.com/lazarevtill/Morgan/blob/1f0ad614ad9d85967f1da1a2838e4be46debc92c/docs/measurements/2027-01-01-doc2dial/protocol.md
[screen]: ../../../tests/benchmarks/title_cohort.py
