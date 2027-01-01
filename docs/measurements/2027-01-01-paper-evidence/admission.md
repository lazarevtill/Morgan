# Can a question about one paper identify all its evidence?

Retrieval maintainers can use this screen to decide whether a known document can support
a fair test of query wording. In [QASPER][paper], the writers saw a title and abstract
before asking for information in the paper. Emphasizing words missing from that context
might locate the answer, or suppress essential subject terms. The hypothesis concerns
selection of cited text inside one known source, with no model-generated answer.

## Scope and data

For benchmark operators, use only the [author release][release] at
`3065362e337ded696bbb0171b073c73e513c9410`. Verify the [file metadata][metadata]
before parsing. The [dataset card][card] lists CC BY 4.0. Dasigi et al. (NAACL 2021)
describe CC BY family licenses for the underlying papers in *Ethical Considerations*. Keep
all text, annotator fields, model inputs and outputs local. Publish only counts and digests.
No training data, remote code, private memory or external inference is used.

| File under qasper/ | Bytes | SHA-256 | Papers | Questions |
| --- | ---: | --- | ---: | ---: |
| qasper-validation.parquet | 4,749,127 | `089781b91c337d348dd9e8b57cc8adc100ed2d9cab84a6127402bcccf1559222` | 281 | 1,005 |
| qasper-test.parquet | 7,074,873 | `206d05a86672dc330a47de4ff95eb0042d5ce0c74a84885bc3d15c36ae67b86e` | 416 | 1,451 |

Use validation as development. Keep test unopened until development passes every ranking
gate. Use the published document split without redraw. An unseen paper can still contain
a generic question seen elsewhere. No claim of disjoint model pretraining is possible.

## Admission and reference mapping

Reproducers should account for every paper, question and annotation before ranking. Read
only IDs, title, abstract, section names and paragraphs, questions and their answers.
Ignore annotator identities and all survey and search fields. Use PyArrow 24.0.0 on
Windows with Python 3.12.10, one CPU, at most 1 GiB RAM and ten minutes per panel.
Verify the bytes before reading any rows. Use the exact [baseline][main].

1. Require aligned arrays within sections, questions and annotations. Preserve file,
   section and paragraph order. Number the nonblank paragraphs from zero within a
   paper. Keep original text. Index only the full text paragraphs. Keep headings for a
   separate control. Map a missing heading, title or abstract to the empty string.
   Exclude a paper with no paragraphs or a nonblank ranking input in the document that
   fails the existing [admission filter][admit]. Exclude blank or inadmissible questions
   separately. Do not remove individual hard passages, shrink oversized paragraphs,
   replace words or select papers by their retrieval score.
2. Classify annotations before applying document and question filters. An explicit
   unanswerable flag takes precedence. Treat an answer with no evidence separately,
   including a negative yes/no answer with no citation. For evidence, first match each
   original string to a unique original paragraph. If absent, replace LF with a space
   and strip ends on both sides as in the [reference reader][reader]. Ambiguous matches,
   unmatched entries and blanks invalidate that entire reference. A selection containing
   `FLOAT SELECTED` invalidates the reference. Separate figures alone from mixed cases.
   Count repeated paragraph selections and collapse them within one reference.
3. Keep each nonempty, fully mapped answerable reference intact. Use `answer.evidence`,
   never sentence highlights. Preserve negative yes/no references with evidence.
   Report disagreements where another annotation says unanswerable. Rank every admitted
   input without using its answer type. For positive retrieval use only those with at
   least one valid reference. Keep infeasible references in the denominator. Do not
   combine annotators. These paragraph-ID metrics differ from the [answer evaluator][eval].
4. Stop on repeated paper or question IDs, repeated nonempty normalized paper bodies or
   identical full inputs across papers. Normalize by case folding and splitting and
   joining whitespace with one space. Compare the ordered paragraph bodies together,
   and separately the triple of title, abstract and question. Count generic repeats
   across different documents. On confirmation compare against development too. Report
   a sensitivity analysis excluding generic repeats if confirmation opens.

Require at least 100 distinct contributing papers and 300 eligible questions in each
panel. Below this minimum a five-point gain would correspond to fewer than 15 extra
complete evidence sets or rely on too few independent sources for paper-level
uncertainty.
Reconcile the dispositions and ordered input and label hashes independently before
scoring. No reallocation or tuning on confirmation.

## Digests for the two readers

For independent verification, hash compact UTF-8 JSON with no ASCII escaping or optional
spaces. Use one ordered array for admitted documents with at least one admitted question.
Each entry is `[paper_id,title,abstract,[[heading,body],...],[[question_id,question],...]]`.
For labels, hash a second flat array of `[paper_id,question_id,references]` entries for every
admitted question, including empty lists. Each reference is an ascending list of distinct
paragraph numbers. Retain reference order and repeated annotations. Keep the identifiers
and the contents of both arrays local.

[main]: https://github.com/lazarevtill/Morgan/tree/d046439ec52519357627ae08ec51989b933b0056
[paper]: https://aclanthology.org/2021.naacl-main.365.pdf
[release]: https://huggingface.co/datasets/allenai/qasper/tree/3065362e337ded696bbb0171b073c73e513c9410/qasper
[card]: https://huggingface.co/datasets/allenai/qasper
[metadata]: https://huggingface.co/api/datasets/allenai/qasper/tree/3065362e337ded696bbb0171b073c73e513c9410/qasper
[admit]: ../../../tests/benchmarks/title_cohort.py
[reader]: https://github.com/allenai/qasper-led-baseline/blob/afd0fb96bf78ce8cd8157639c6f6a6995e4f9089/qasper_baselines/dataset_reader.py#L358-L417
[eval]: https://github.com/allenai/qasper-led-baseline/blob/afd0fb96bf78ce8cd8157639c6f6a6995e4f9089/scripts/evaluator.py#L50-L126
