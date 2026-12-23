# SciFact: offline keyword evidence-document retrieval

Measured on Morgan main at `f80e96321026933ad29696d715edd7d97434b6fd`
using the authors' [SciFact release](https://github.com/allenai/scifact).
SciFact claims and evidence annotations are CC BY 4.0; corpus abstracts are
Semantic Scholar S2ORC under ODC-By 1.0 per the [authors' license](https://github.com/allenai/scifact/blob/master/LICENSE.md).
The benchmark uses scientific claim/evidence pairs from the published release,
not agent trajectories, human conversation logs, or generated labels. The target
is an annotated abstract's ID, not sentence rationale recall or entailment.

## Reproduce

Run at the measured revision with the script in this report's branch, using the
repository's Python dependencies. Nothing calls a model or an external service
after the public archive is downloaded. Raw data should remain outside Git.

```sh
curl -fL https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz -o /tmp/scifact-data.tar.gz
sha256sum /tmp/scifact-data.tar.gz
mkdir -p /tmp/scifact-eval
for f in corpus claims_dev; do
  tar -xOzf /tmp/scifact-data.tar.gz "data/$f.jsonl" > "/tmp/scifact-eval/$f.jsonl"
done
PYTHONPATH=. uv run python examples/scifact_recall.py /tmp/scifact-eval
```

Archive SHA-256: `11c621288d41ac144d29b13b0f8503b3820b7d6e8b1f6ff24dff335c196d76be`.
The script applies a fixed, conservative sensitive-topic token filter to titles,
abstracts and claims; it is not a guarantee of complete screening. Keep a dev claim
only if it has nonempty annotations and every annotated document remains in the
corpus. No training or tuning. Corpus 4,401/5,183 abstracts; 158/300 official dev
claims remained, from 188 with annotated evidence. Ten retained queries have
multiple annotated evidence documents. Selected IDs SHA-256:
`9c8b461d4efe31a3c69471503b9a4e05437395cfd99617c79fd274c01adf1cde`.

Both arms see identical title-plus-abstract text and queries. Standalone
baseline uses SQLite FTS5 unicode61, OR of de-duplicated query tokens with a
documented small stoplist, BM25 and ID tie-break. Morgan uses MemoryGate
keyword_only recall with one project, no embedder, vectors or chat, top_k=20,
a fixed effective clock and no fact/revision history. Indexing and retrieval
are sequential and in memory. Timings are one cloud run, not a hardware
comparison or percentiles across multiple runs.

| Metric | FTS5 BM25 | Morgan keyword only |
| --- | ---: | ---: |
| Mean recall@1 | .7083 | .7083 |
| Mean recall@5 | .8581 | .8581 |
| Mean recall@10 | .9288 | .9288 |
| Mean recall@20 | .9380 | .9380 |
| Hit@10 | .9430 | .9430 |
| All gold docs in top 10 (multi only) | 4/10 | 4/10 |
| nDCG@10 | .82215 | .82349 |
| MRR@20 | .79499 | .79651 |
| Query p50 / p95 (ms) | 3.04 / 5.73 | 18.61 / 27.72 |
| Local ingest (seconds) | .138 | 6.657 |

No demonstrated recall advantage over straightforward FTS5 on this subset;
the rank differences are small and untested for significance. Four of ten
multi-document queries retrieved all labeled evidence in the top 10 or top 20,
which shows why hit metrics alone do not show evidence completeness. This does
not verify claim truth, retrieval on an unfiltered corpus, vector search,
memory updates or multi-hop answers. AMA-Bench was considered but its official
release publishes answer labels rather than confirmed per-turn evidence IDs;
it was not used as an evidence-retrieval dataset here.
