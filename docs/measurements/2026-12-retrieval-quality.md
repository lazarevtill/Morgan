# Retrieval quality — 2026-12-23

Which changes to recall and consolidation make Morgan return better memories? Compared against
`main` at `15792c9`. Public and synthetic data only; no owner's database was read.

## Conclusions

| Question | Result | Decision |
| --- | --- | --- |
| Is the built-in embedding model good enough? | `mxbai-embed-large` misses this suite's recall@8 bar of 0.80 (0.67). On Russian it finds no more than keyword search alone. | `.env.example` names `qwen3-embedding:0.6b`. The default in code is unchanged, because a database that relies on it would be refused. |
| Should a question carry the model's documented instruction? | Qwen3-Embedding-0.6B: held-out English recall@8 0.695 → 0.724, Russian unharmed, bundled probes level. `mxbai-embed-large`: no gain. | On for Qwen3-Embedding-0.6B when no floor is configured. Larger sizes are unmeasured and unchanged. |
| What did consolidation read? | The 50 memories nearest an empty string, the same ones on each run while the project did not change. | It reads the newest memories no fact cites first. |
| Should fusion weigh vectors above keywords? | No reliable gain; questions naming a rare term got worse. | Not adopted. |
| Should newer memories rank first among near-duplicates? | Similarity does not separate updates from unrelated memories. | Not adopted. |

PRs #129 and #130, the latest merged work, did not change ranking: `main` reproduces the
[historical](historical-retrieval-summary.md) 0.6B results.

## Method

- **Bundled probes.** `pytest tests/memory_quality --live`: 86 memories, 60 probes, about half
  Russian, `probes.json@510b5f20fe94`, k=8, floor off. 46 probes are answerable, so one probe
  moves recall@8 by 0.02.
- **English.** [LoCoMo](https://github.com/snap-research/locomo) (CC BY-NC 4.0, used locally and
  not redistributed; SHA-256 of `locomo10.json` begins `79fa87e90f04`). Every turn is a memory.
  Conversations 26 and 30 were for choosing (230 questions). Conversations 49 and 50 were held
  out (308 questions, 1,077 turns). Adversarial questions are left out. "Lookups" are generated
  questions, each naming a term that at most three turns contain.
- **Russian.** [RuBQ retrieval](https://huggingface.co/datasets/ai-forever/rubq-retrieval)
  (CC BY-SA 4.0): 200 questions, all 333 passages that answer them and 800 others, all chosen by
  hash, each cut to 400 characters. Scores are close to the ceiling, so this set shows harm
  better than gain.
- The public sets were ranked offline with Morgan's own FTS index and the same fusion (rank
  constant 60, 16 candidates from each search). They test ranking, not the whole recall path.
- A hit means at least one supporting memory in the first eight. p-values are two-sided exact
  sign tests over the questions that changed.
- Ollama library builds of the three models, served by Ollama's bundled `llama-server`
  (`6c01da627`) on an Apple M1. Model blobs begin `06507c7b4268` (Qwen3 0.6B), `819c2adf5ce6`
  (mxbai) and `daec91ffb5dd` (bge-m3).

## Embedding models

All three are 1,024 wide. Qwen3 carries its instruction on the public sets, and no other model
carries one.

| recall@8 | qwen3-embedding:0.6b | bge-m3 | mxbai-embed-large |
| --- | --- | --- | --- |
| Bundled probes, on `main` | 0.85 | 0.87 | **0.67** (fails the 0.80 bar) |
| Russian, 200 questions | 0.985 | 0.985 | **0.845** |
| Held-out English, 308 questions | 0.724 | 0.646 | 0.688 |
| Held-out lookups, 37 questions | 0.865 | 0.838 | 0.703 |

- On Russian, Qwen3 found 28 answers that `mxbai-embed-large` missed and missed none it found
  (p < 0.0001). Keyword search alone also scores 0.845. The model's
  [card](https://huggingface.co/mixedbread-ai/mxbai-embed-large-v1) lists English only.
- On held-out English, Qwen3 against bge-m3 is 38 gained and 14 lost (p = 0.001). Against
  `mxbai-embed-large` it is 31 and 20, which chance could explain (p = 0.16).
- `qwen3-embedding:8b` was not re-run: the server that holds it could not be reached. Its
  [November result](2026-11-reliability-recheck.md#end-to-end-evidence) stands.

## The query instruction

[Qwen3-Embedding](https://github.com/QwenLM/Qwen3-Embedding) documents
`Instruct: {task}\nQuery:{query}` for questions and nothing for documents. Morgan sent bare
questions. Stored vectors and the fingerprint strings are still sent bare, so no database needs
re-embedding.

| Qwen3-Embedding-0.6B | without | with | gained / lost |
| --- | --- | --- | --- |
| Held-out English, recall@8 | 0.695 | 0.724 | 12 / 3 (p = 0.035) |
| Held-out English, MRR | 0.448 | 0.479 | |
| Held-out lookups, recall@8 | 0.811 | 0.865 | 2 / 0 (p = 0.5) |
| Russian, recall@8 | 0.980 | 0.985 | 1 / 0 (p = 1) |
| Russian, MRR | 0.851 | 0.862 | |
| Bundled probes, recall@8 | 0.85 | 0.85 | |
| Bundled probes, MRR | 0.48 | 0.48 | |
| Bundled probes, stale answer first | 0.50 | **0.70** | |

The last row got worse: on two more of the ten update probes, the outdated memory ranks above
the current one. Both are still returned. Ten probes cannot settle whether that is real, so it
stays under observation.

The larger Qwen3-Embedding models document the same instruction. None was measured with it, so
none gets it unless `MORGAN_EMBEDDING_QUERY_PREFIX` is set.

`mxbai-embed-large` documents a prefix too. With it, recall@8 lost one of 92
English questions and gained none, and the bundled probes gave 0.65 against 0.67. It is not
applied.

**The floor.** The instruction raises the margins `MORGAN_RECALL_FLOOR_MARGIN` judges. On the
fit half of the probes, a floor of 0.11 kept 0.75 of the answers and silenced 0.67 of the
unanswerable questions without the instruction, and 0.79 and 0.56 with it. The recorded floors
(0.08 for 8b, 0.11 for 0.6B) were fitted without it, so a configured floor turns the built-in
instruction off. To use both, set `MORGAN_EMBEDDING_QUERY_PREFIX`, run the sweep and set the
floor it supports.

## What consolidation reads

`consolidate` said it read recent memories, but it asked recall for the 50 nearest an empty
string. In a larger project the rest were never read. Facts took up to half of the 50 places,
a configured floor could leave nothing to read, and the run needed the embedding server.

It now selects by time, with no embedding: the newest eligible memories no fact cites, then the
newest cited ones. `tests/unit/memory/knowledge/test_consolidation_selection.py` covers a
70-memory project across two runs. This was not measured with a live chat model, so it says
which memories are read and nothing about the quality of the facts drawn from them.

## Tried and not adopted

- **Weighted fusion.** [Bruch et al.](https://arxiv.org/abs/2210.11934) and
  [The Fusion Tax](https://arxiv.org/abs/2610.30612) favour weighting the stronger search.
  Weighted rank fusion and convex score fusion gave no reliable gain on LoCoMo, and weights that
  favoured vectors hurt lookups. On Russian, vectors alone do put the answer first more often
  (0.905 against 0.790), while recall@8 is level (0.980 against 0.985).
- **Newer first among similar memories.** True update pairs in the probes have cosines of
  0.37–0.79 and unrelated pairs reach 0.76, so 1,038 of 3,645 unrelated pairs are at least as
  close as the weakest true pair. A threshold would reorder unrelated memories.
  An explicit revision remains the way to replace a memory.
- **A second search for multi-hop questions.** Not built or measured here. A published
  [LoCoMo study](https://papers.hanzo.ai/pdfs/hanzo-multi-hop-retrieval.pdf) found that four
  policies without a model did not fix multi-hop, and some hurt single-hop questions.

## Not established

- Answer quality. Everything here measures which memories come back.
- Any effect of the instruction on `qwen3-embedding:8b`, whose recall is therefore unchanged, or
  on an owner's own archive.
- The harness for the public sets is not in this repository, so those tables cannot be re-run
  from a checkout. The bundled-probe rows can.

## Verification

macOS arm64, Python 3.12.13, on the working tree this report was written with (not yet a commit).

- Full suite: 2,239 passed, 4 skipped. 2,172 ran inside a command sandbox; the 67 in files that
  need helper processes, PyPI over TLS or an unreachable address ran outside it.
- `pytest tests/memory_quality --live` with `qwen3-embedding:0.6b`: 3 passed, 1 skipped (the
  owner's hold-out sweep). With `mxbai-embed-large`: 1 failed, 2 passed, both on `main` and in
  the trial with its prefix. The final code sends it the same bare questions as `main`.
- Ruff, format, `mypy --strict`, Bandit and `git diff --check`: no findings.
