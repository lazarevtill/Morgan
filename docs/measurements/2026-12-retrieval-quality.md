# Retrieval quality — 2026-12-23

Which changes to recall and consolidation make Morgan return better memories? The public sets
were ranked against `main` at `15792c9`. The bundled probes were run again after merging `main`
at `f80e963` (PRs #131 to #134), on `cc6727a`, with every model served by a local Ollama.
Public and synthetic data only; no owner's database was read.

## Conclusions

| Question | Result | Decision |
| --- | --- | --- |
| Was the default embedding model good enough? | `mxbai-embed-large` misses this suite's recall@8 bar of 0.80 (0.67). On Russian it finds no more than keyword search alone. | The default is `qwen3-embedding:0.6b`. A database written with the old default is refused until its owner names the old model or runs `morgan reembed`. |
| Should a question carry the model's documented instruction? | Qwen3-Embedding-0.6B: held-out English recall@8 0.695 → 0.724, Russian unharmed, bundled probes level. 8B: 0.656 → 0.688, Russian unharmed, bundled probes 0.89 → 0.96. `mxbai-embed-large`: no gain. | On for Qwen3-Embedding 0.6B and 8B when no floor is configured. The 4B is unmeasured and unchanged. |
| What does consolidation read? | `main` reads the 50 newest sources, the same ones on each run while no memory is added. | The newest memories no fact cites come first. |
| Does consolidation work with the default chat model? | Every run after the first was refused, on `main` too. | The schema requires the field the model left out. Half of the later runs still fail. |
| Should fusion weigh vectors above keywords? | No reliable gain; questions naming a rare term got worse. | Not adopted. |
| Should newer memories rank first among near-duplicates? | Similarity does not separate updates from unrelated memories. | Not adopted. |

PRs #129 to #134 did not change how the default configuration ranks: the merged tree
reproduces the [historical](historical-retrieval-summary.md) 0.6B recall.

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
- Ollama library builds on an Apple M1. The small models ran on the public sets in Ollama's
  bundled `llama-server` (`6c01da627`); the 8B, and every model on the bundled probes, through
  Ollama 0.40.25. Model blobs begin `06507c7b4268` (Qwen3 0.6B), `3fcd3febec8b` (Qwen3 8B,
  Q4_K_M), `819c2adf5ce6` (mxbai) and `daec91ffb5dd` (bge-m3).

## Embedding models

All three are 1,024 wide. Qwen3 carries its instruction, and no other model carries one. The 8B
is in the [next section](#the-query-instruction).

| recall@8 | qwen3-embedding:0.6b | bge-m3 | mxbai-embed-large |
| --- | --- | --- | --- |
| Bundled probes | 0.85 | 0.87 | **0.67** (fails the 0.80 bar) |
| Russian, 200 questions | 0.985 | 0.985 | **0.845** |
| Held-out English, 308 questions | 0.724 | 0.646 | 0.688 |
| Held-out lookups, 37 questions | 0.865 | 0.838 | 0.703 |

- On Russian, Qwen3 found 28 answers that `mxbai-embed-large` missed and missed none it found
  (p < 0.0001). Keyword search alone also scores 0.845. The model's
  [card](https://huggingface.co/mixedbread-ai/mxbai-embed-large-v1) lists English only.
- On held-out English, Qwen3 against bge-m3 is 38 gained and 14 lost (p = 0.001). Against
  `mxbai-embed-large` it is 31 and 20, which chance could explain (p = 0.16).
- bge-m3 clears the overall bar and misses the temporal one of 0.90: it finds 7 of 8.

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

| Qwen3-Embedding-8B | without | with | gained / lost |
| --- | --- | --- | --- |
| Held-out English, recall@8 | 0.656 | 0.688 | 20 / 10 (p = 0.10) |
| Held-out English, MRR | 0.409 | 0.456 | |
| Held-out lookups, recall@8 | 0.649 | 0.865 | 8 / 0 (p = 0.008) |
| Russian, recall@8 | 0.990 | 0.995 | 1 / 0 (p = 1) |
| Russian, MRR | 0.873 | 0.874 | |
| Bundled probes, recall@8 | 0.89 | 0.96 | |
| Bundled probes, MRR | 0.50 | 0.53 | |
| Bundled probes, stale answer first | 0.70 | 0.50 | |

The 8B finds no more than the 0.6B on the public sets: 14 gained and 25 lost on held-out English
(p = 0.11), 3 and 1 on Russian (p = 0.63). It leads on the bundled probes. Its vectors are four
times as wide.

The 4B documents the same instruction and was not measured, so it gets none unless
`MORGAN_EMBEDDING_QUERY_PREFIX` is set.

`mxbai-embed-large` documents a prefix too. With it, recall@8 lost one of 92
English questions and gained none, and the bundled probes gave 0.65 against 0.67. It is not
applied.

**The floor.** The instruction raises the margins `MORGAN_RECALL_FLOOR_MARGIN` judges. On the
fit half of the probes, a floor of 0.11 kept 0.75 of the answers and silenced 0.67 of the
unanswerable questions without the instruction, and 0.79 and 0.56 with it, at 0.6B. At 8B, the
recorded 0.08 kept 0.89 and silenced 0.67 without it, and a floor of 0.10 kept all 28 answers and
silenced 0.67 with it. The recorded floors
(0.08 for 8b, 0.11 for 0.6B) were fitted without it, so a configured floor turns the built-in
instruction off. To use both, set `MORGAN_EMBEDDING_QUERY_PREFIX`, run the sweep and set the
floor it supports.

## What consolidation reads

PR #134 replaced a recall for an empty string with the 50 newest eligible sources, cited by a
fact or not, so older ones were never read while no memory was added. The sources no fact cites
now come first, newest first. As before, the model is shown at most 30 of the 50: explicit
revisions, then those that say most beyond the current facts.
`tests/unit/memory/knowledge/test_consolidation_selection.py` covers a 70-memory project across
two runs.

## With a live chat model

40 synthetic notes in one project, `qwen2.5:7b` (the default) and `qwen3-embedding:0.6b`, both in
Ollama. 40 notes fit in one read of 50, so this does not exercise the source order above.

- **`ask`:** all four answerable questions, two of them Russian, were answered from the right
  note. The fifth had no answer in the notes, and the reply said so.
- **First `consolidate`:** 23 facts from 20 notes. An attempt before it hit a 600-second timeout at
  about 4 tokens a second, on a machine busy with other work. The default timeout is 120 seconds.
- **Later runs:** refused 6 times out of 6, once on unmodified `main`. With facts to look at, the
  model left out `support_event_ids`, which the JSON schema marked optional, and an operation
  without supports refuses the whole batch
  ([decision 0012](../decisions/0012-consolidation-preparation-basis.md)). The schema now requires
  the field, and 2 of 4 runs were accepted. The other 2 cited an ID that was not in the prompt.
- One of the five operations of an accepted run named the wrong note as its source. The links stay
  the model's own claim.
- No fact came from the two Russian notes or the one about the office Wi-Fi.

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

- Answer quality, beyond five questions to one model. The tables measure which memories come back.
- Any effect of the instruction on `qwen3-embedding:4b` or on an owner's own archive.
- Which facts a larger chat model would draw. One small model was tried on 40 notes.
- The harness for the public sets is not in this repository, so those tables cannot be re-run
  from a checkout. The bundled-probe rows can.

## Verification

macOS arm64, Python 3.12.13, and GitHub's Linux runner with Python 3.12.16.

- The whole suite, Ruff, `mypy --strict`, Bandit and the dependency audit passed in GitHub CI on
  `e530e31`. Later commits have their results on PR #137.
- The same suite on the Mac had 2,427 passes and 38 failures, at a load average of 160 to 300 from
  other work. Those rerun failed mostly on 15-second limits for a helper process. Four of them,
  tried twice on unmodified `main` in the same hour, all failed and then all passed.
- `pytest tests/memory_quality/test_retrieval_quality.py --live` passes with `qwen3-embedding` at
  0.6B and at 8B, with and without the instruction at 8B. It fails with `mxbai-embed-large` on the
  overall bar and with bge-m3 on the temporal one.
- A database written with `mxbai-embed-large` and opened with the new default was refused, stored
  nothing, and found its Russian note first after `morgan reembed`.
- So was one from before `morgan migrate` recorded a database's model, holding three
  `mxbai-embed-large` vectors. Until review of this change, `recall` searched such a database with
  whatever model was configured. It now compares a sample of the stored rows first: the default was
  refused (cosine -0.01), `mxbai-embed-large` answered, and `migrate` then `reembed` moved it over.
