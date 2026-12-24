# One peer demo: personal memory, team notes and Git handbook

This is a runnable integration and retrieval diagnostic, not a product-readiness
or general semantic-quality benchmark. Implementation basis: [integration
PR #151](https://github.com/lazarevtill/Morgan/pull/151) at
`e11c95a5c885e7339e7db21131e5f8749289d239` (tree
`e530f692c3aa4cef7bc0a98dcf8256871c7db463`). It includes the merged Git handbook and
hybrid retrieval work in [#132](https://github.com/lazarevtill/Morgan/pull/132)
and [#133](https://github.com/lazarevtill/Morgan/pull/133).
The demonstration adds tests and documentation only.

## What is real, and what is synthetic?

Two published Morgan handbook documents, `docs/MEMORY_GUARANTEES.md` and
`docs/READER_CAPABILITY.md`, are read from exact public commit
[`f47bb73`](https://github.com/lazarevtill/Morgan/tree/f47bb73b2281cdc2e5527f89d4f9427a12d9c1fe).
They are covered by the repository Apache-2.0 license and NOTICE; the test copies
the unmodified files and attribution into a disposable Git repository. There are
15 actual document chunks, not generated prose. The later marker amendment,
three personal notes, four team artifacts, three agent accounts and their grants
are explicitly synthetic. No company data, Slack connection, API credentials,
chat completion or external service are used. The actual Morgan personal CLI,
team CLI service (TCP loopback HTTP), SQLite, Git reads, retrieval and selective
context preview code all execute; identities are randomized ephemeral fixtures.
Git child processes use a controlled environment for fixture writes and exact
source reads, not inherited repository paths or index overrides. A regression
confirms a separate disposable caller repository's HEAD, index, config and
sentinel remain unchanged and the fixture copies the intended pinned bytes.

| Exercise | Observed result in both modes |
| --- | --- |
| Personal CLI project recall | Only requested project; explicit include-personal adds personal, not third project |
| Shared vs personal | Shared note found via team HTTP; private phrase absent from team results, shared phrase absent from personal results |
| Identity and scope | 3/3 forbidden operations return 403: reader write, other-group recall, other-group exact evidence |
| Correction | Prior ID inactive, corrected ID active; current note retrieved and superseded note excluded |
| Selective context preview | 2/3 graph nodes included (root + selected); appendix text absent; original-response integrity verifies; transfer not authorized |
| Git update | Working-tree edit invisible; unpinned commit invisible; reload with explicit new revision reveals marker with exact revision; other space receives no handbook |

The preview digest and namespace are captured from the fresh service response; verification
here demonstrates consistency with that response, not an independently authenticated
external anchor, current permission or provenance proof. A copied preview with modified
selected text and recomputed hashes must fail against the separately retained original digest.

The selectively withheld source is visible to a full authorized reader; the
preview controls projection, not item-level access. This verifies neither
withdrawal of previously exported copies nor import, cross-space sharing,
delegation, a merged team-plus-personal identity, or execution authority.

## Historical retrieval comparison (24 December, cloud CPU, Python 3.12)

Eight frozen, manually written English queries and target evidence substrings
over the same 15 chunks are specified directly in the test. Unique word-overlap
baseline counts distinct query terms in the exact same chunk searchable text
(path, heading, body), sorts descending, preserves source order on ties and
does not return zero-overlap chunks. Hits mean at least one returned chunk
contains the target substring; no answer generation or entailment scoring.

| Mode | Target hit@1 | Target hit@3 | Median HTTP recall | Max HTTP recall |
| --- | ---: | ---: | ---: | ---: |
| Plain unique-term overlap baseline | 7/8 | 8/8 | not timed | not timed |
| Actual Morgan lexical fallback | 7/8 | 8/8 | 3.08 ms | 427.49 ms |
| Actual Morgan hybrid (MiniLM-L3) | 7/8 | 8/8 | 17.01 ms | 137.74 ms |

This table records the original measured implementation basis above, not the
later peer-demo revision. Each mode passed the complete scenario (one pytest
test at that time; 3.43 s lexical and 3.25 s hybrid). An independent raw
stdout file for those historical timings is not attached here. The HTTP
measurements are eight sequential full requests, including team note recall
and cold handbook preparation/provider attempt,
not pure embedding latency, p95, sustained throughput or a model-quality
claim. Lexical-only handbook fallback currently needs a configured loopback
embedding endpoint; the default test binds a socket without listening to
ensure deliberate unavailability, not a fake model. The larger first failure
in the lexical run is included, so the two maxima are not comparable as warm
performance. The optional hybrid run also verifies team note recall reports
`hybrid` after actual writes and separately verifies handbook mode for all
eight queries. Personal memory uses the no-model backend in both modes.

The lexical queries overlap the source wording and are not independently
blinded; the hybrid lane shows **working real semantic-provider integration,
not improved ranking** on this tiny panel. Team hash vectors are storage/test
vectors, not a semantic model or a useful ranking baseline: without a configured
note model, the team reader uses words instead. For larger measured retrieval,
see [handbook tuning](2026-12-22-handbook-retrieval-tuning.md) and
[bilingual team notes](2026-12-23-team-notes-bilingual.md).
No claim is made that the independent reader/citation/answer quality gates pass.

## Later exact-revision verification and receipt

Following the fixture-isolation and canonical endpoint corrections, both
lanes were rerun on the local candidate before publication as
[`9d63ab8`](https://github.com/lazarevtill/Morgan/tree/9d63ab8cada2a57d516e5d74cabfd1adccedab09)
with matching complete tree `e6bb9b80a373e645188f3454b10fabd00e47c743`
and test blob `9c81d37a46cae63f6b811346b1eec9dcf30d5bbb`. Each run passed
**20 tests: 19 defensive guard cases and one actual integrated scenario**.
The commands below were used with `PYTHONPATH=.` and `--tb=short` added
to pytest. The hybrid lane reused the exact cached model and tokenizer
identified below; no additional model was downloaded. This later
documentation-only receipt does not claim to have executed its own tree.
The related six functional suites also passed 77/77 (65.63 s) on the
immediately preceding code-identical tree
`0f46e634d4cdd0482d6db2f724a800988bcd1356`; only a Markdown line wrap changed
before the final 20/20 reruns.

Both modes again found the target at rank 1 for 7/8 queries and within the
first three for 8/8. The historical timing table remains unchanged;
observed later HTTP median/max were 3.42/430.08 ms (lexical) and
20.99/228.86 ms (hybrid), illustrating variation rather than a speed claim.

The compact receipt below preserves the actual JSON and pytest summary
stdout lines including the progress prefix; exit and revision metadata
are labeled separately. Full local stdout/stderr were retained for this
run, not committed; filesystem paths and unrelated diagnostics are
excluded. Its SHA-256 (UTF-8, including final newline) is
`30abfb16efdfee66e83fd9e219cb27d5ec60d0bfeccb47de835715531df57a5b`.

```text
measured_published_head=9d63ab8cada2a57d516e5d74cabfd1adccedab09
measured_tree=e6bb9b80a373e645188f3454b10fabd00e47c743
test_blob=9c81d37a46cae63f6b811346b1eec9dcf30d5bbb
lexical_exit=0
...................{"handbook_mode": "lexical_only", "handbook_chunks": 15, "queries": 8, "morgan_target_hit_at_3": 8, "plain_overlap_hit_at_3": 8, "morgan_cases": [true, true, true, true, true, true, true, true], "plain_overlap_cases": [true, true, true, true, true, true, true, true], "morgan_target_hit_at_1": 7, "plain_overlap_hit_at_1": 7, "http_recall_median_ms": 3.42, "http_recall_max_ms": 430.08}
20 passed in 3.82s
hybrid_exit=0
...................{"handbook_mode": "hybrid", "handbook_chunks": 15, "queries": 8, "morgan_target_hit_at_3": 8, "plain_overlap_hit_at_3": 8, "morgan_cases": [true, true, true, true, true, true, true, true], "plain_overlap_cases": [true, true, true, true, true, true, true, true], "morgan_target_hit_at_1": 7, "plain_overlap_hit_at_1": 7, "http_recall_median_ms": 20.99, "http_recall_max_ms": 228.86}
20 passed in 3.48s
```

## Reproduce without a model

Use a full Git checkout with the source commit above (shallow clone users
must fetch the pinned commit explicitly), development dependencies as in
[CONTRIBUTING](../../CONTRIBUTING.md), and run from repository root:

```sh
python -m pytest -q -s tests/benchmarks/peer_memory_demo.py
```

This is opt-in rather than default shallow-clone CI collection: missing source
history fails explicitly. The command creates disposable directories, does not
fetch, and stops its service. It requires local Git and loopback TCP access.
It prints the complete query hit flags, denominator and timing summary.

## Optional real embedding model

The measured lane reused already available, reviewed files of the Apache-2.0
[sentence-transformers/paraphrase-MiniLM-L3-v2 model](https://huggingface.co/sentence-transformers/paraphrase-MiniLM-L3-v2)
(pinned revision `4ca70771034acceecb2e72475f72050fcdde4ddc`;
see [previous artifact provenance](2026-12-22-handbook-retrieval-tuning.md)).
No download, install, paid API, or model files committed. It uses
`onnx/model_quint8_avx2.onnx` (17 MiB, copied as `model.onnx`) and
`tokenizer.json`, 384 dimensions, 128 tokens, attention-mask mean pooling,
two CPU threads, onnxruntime 1.23.2/tokenizers 0.22.1/NumPy 2.5.5.
Verified SHA-256:

```text
7b411e18f5974428b388be5667cf76d57c2a52968e1d6b0153a30a8ccfb34204  model.onnx
a9576e4dadfe7f78f071a1c00ba6902cc83ec6ed7e9b590ee974950bd4d54393  tokenizer.json
```

In one terminal, with the optional ONNX dependencies and trusted local model
files already present, start the existing loopback reference server:

```sh
python examples/team-memory/onnx_eval_server.py /path/to/reviewed-model-files \
  --model paraphrase-MiniLM-L3-v2 --max-length 128
```

It prints a local port. In another terminal, replace PORT with that port:

```sh
PEER_DEMO_EMBEDDING_ENDPOINT=http://127.0.0.1:PORT/v1 \
PEER_DEMO_EMBEDDING_MODEL=paraphrase-MiniLM-L3-v2 \
python -m pytest -q -s tests/benchmarks/peer_memory_demo.py
```

Stop the reference server when done. The test requires genuine hybrid results
in this explicit lane; falling back is a test failure, not silently counted as
semantic success. Other approved 384-dimensional OpenAI-compatible loopback
embedding models may run the same test, but their metrics are different runs.
The demo rejects non-literal/non-loopback endpoints before starting its service.
Only `http://127.0.0.1:PORT/v1` or `http://[::1]:PORT/v1` with a canonical
decimal port (1–65535, no leading zeroes) are accepted (no credentials, query or
fragment). Choose a trusted local embedding process: this URL check does not
establish the process's identity or govern its own network behavior.
The reference server is a benchmark adapter, not a production deployment.

On the same exact integrated source tree, the following existing functional
regression suites also passed: **61 tests in 53.07 s**. For reproduction use
`tests/integration/test_team_handbook.py`, `test_team_note_embeddings.py`,
`test_include_personal.py` and `test_team_portability_revocation.py`.
