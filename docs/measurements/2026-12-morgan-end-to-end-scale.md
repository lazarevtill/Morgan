# Morgan scale checks through HTTP, MCP and CLI

**Service revision:** [`5ad6d6cf656bb1df88c7d2adf759f1642c50849a`](https://github.com/lazarevtill/Morgan/commit/5ad6d6cf656bb1df88c7d2adf759f1642c50849a).
**Environment:** Linux on AMD EPYC 9V45, Python 3.12.16, disposable local state,
no workplace Slack or owner data. Other offline benchmarks shared the machine;
timings describe this run, not a deployment SLO.

## Team HTTP, Git and ONNX at the configured limit

The fixture creates 32 pinned Git Markdown files with 512 sections made from
public ArguAna passages. Exact keys and notes are synthetic; this measures
service behavior, not relevance. A separate boundary test admits 512 sections
and rejects 513 without sending an embedding request.

- Cold recall returned a correct lexical result at 4.01 s while embeddings
  were still building. After the retry cooldown, the next call completed the
  index and returned hybrid at 2.51 s. Neither response lost the citation.
- With eight client workers, 1,024 writes and 64 interleaved recalls completed.
  All 64 returned the correct Git commit, path and line range. Recall p95
  was 187.41 ms and write p95 was 61.23 ms. Only 7/64 recalls used embeddings:
  while the model was busy the remaining 57 used lexical instead of waiting.
  A repeat with the updated fixture credentials/executable handling yielded the
  same 7/64 mode split, 129.04 ms recall p95 and 45.31 ms write p95. This is an
  explicit availability tradeoff, not full hybrid throughput.
- A separate team's reads and writes were both denied with 403. A control
  note made the count 1,025; its replay returned the same receipt and the note
  was readable after restarting the HTTP service. Scratch storage was 10.24 MB.

To reproduce, use the ArguAna archive and the pinned multilingual ONNX server
from the [public ranking report](2026-12-team-handbook-public-arguana.md):

```sh
PYTHONPATH=. python examples/team-memory/scale.py /path/to/arguana.zip \
  --endpoint "http://127.0.0.1:$PORT/v1" --model paraphrase-multilingual-MiniLM-L12-v2
```

## Memory core, MCP stdio and CLI

The separate, model-free test seeded 10,000 synthetic notes through the SDK,
then wrote one more through a real MCP stdio subprocess. Thirty evidence calls
were checked for correct project filtering (3.18 ms median); a separate owner
could not see the sampled notes. CLI forget removed 8,001 notes in the target
project and left 2,000 in the other project. Restoring the scratch snapshot
returned the count to 10,001, with the sampled notes and MCP handoff readable.
This verifies logical deletion and restore, not secure erasure.

```sh
PYTHONPATH="$PWD" python examples/core_scale.py
```

[Machine-readable results](2026-12-morgan-end-to-end-scale.json).
Neither runner writes into a configured personal data directory.
