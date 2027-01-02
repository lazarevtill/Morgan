# How many original positives can the published lists reach?

Engineers choosing a first-stage retriever can use this independent diagnostic
to check whether missing evidence affects other supplied lists. The [conditional
MTEB decision](holdout.json) was locked at `926ceb211de0` before inspecting
these runs. No result here changes that decision. These are archived lists,
not reruns of retrieval models by Morgan.

## Material

Use [Zhang et al.'s MIRACL][paper] Russian development topics and the
[original judgments][labels] at the revision in [the first protocol](protocol.md).
Use only the BM25, mDPR and hybrid Russian runs from the [Apache-2.0 archive][runs].
Keep the uncompressed rows and all text outside Git. No remote loader or model runs.

| Local file | SHA-256 |
| --- | --- |
| official.tsv | `f877b43c7f53b76aab25e406e5a607ef1c5adba4ffaa11e1b252a4326735a19b` |
| bm25.gz | `fbc55cd520cd8cae834498aee8ba5a7b20aa445c168ea0a4fac0822c8c8db3c6` |
| mdpr.gz | `6d985d4bb7248f2d104b3bb0dd5f12b3d4e4021d4fa5d5075f4e18792dae9bf8` |
| hybrid.gz | `710bd6f5294812ee48aaefee27aff40a9407f2c703c0936bfc905128dbee6094` |

## Coverage calculation

Reviewers should retain all 1,252 original topics. Identify the 1,247 shared
questions by exact text only. Report the other five separately. Apply the same
SQLite operand exposure predicate as the [conditional study](conditional.md).
Only original query and passage IDs connect run rows to judgments. Never
match MTEB passage IDs by position, content, relevance labels or similarity.

Use the [historical reader's rule][loader], taking up to 100 distinct
passages per original query in descending numeric score with file order
breaking ties. Report missing or short lists and duplicate keys. Treat an
absent list as empty. Stop on malformed input, unexpected run queries,
duplicate ranked passage IDs, conflicting judgments or ambiguous topic joins.
Count unjudged passages separately from explicit zeros. Do not refill lists.
Report queries with no original positives separately, excluding them from
positive-fraction denominators only.

For each run report questions with any judged positive in the list, macro mean
fraction of known positives available, and judged and unjudged counts. Break
out exposure, shared questions and extra questions. Count paired disagreements
in any-positive availability. Report the complete panel without significance
claims, merging lists or tuning. These figures reflect the published pools
and incomplete judgments. They cannot identify MTEB passage provenance,
isolate a tokenizer effect, or establish a general advantage for any system.

Use the same Windows environment as the conditional study, one CPU per replay,
five minutes, 512 MiB RAM and 50 MiB additional disk. Reproduce independently
on CPU 9 after CPU 4. Publish only aggregate statistics and hashes.

[paper]: https://aclanthology.org/2023.tacl-1.63/
[labels]: https://huggingface.co/datasets/miracl/miracl/resolve/5be20db9509754dadad47689368639fcec739c00/miracl-v1.0-ru/qrels/qrels.miracl-v1.0-ru-dev.tsv
[runs]: https://huggingface.co/datasets/miracl/mmteb-miracl-reranking/tree/6d1962c527217f8927fca80f890f14f36b2802af/data
[loader]: https://huggingface.co/datasets/miracl/mmteb-miracl-reranking/blob/6d1962c527217f8927fca80f890f14f36b2802af/mmteb-miracl-reranking.py#L75-L92
