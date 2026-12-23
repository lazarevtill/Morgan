# Russian and English team notes through HTTP (23 December 2026)

**Implementation basis:** Morgan `3fb0b2e`, which holds the frozen notes, plus
`examples/team-memory/bilingual_eval.py` and the `--max-length` option of
`onnx_eval_server.py`, which change no service code. The notes were committed before the
first run and were not changed after it. This measures retrieval only: no answer is
generated. The set is small and synthetic, so it finds gross failures; it does not rank
models, and nothing in Morgan's ranking was tuned on it.

## Main results

- **Without a model, a note in the other language is not found.** Keywords alone return
  0 of 24 cross-language answers in the first five. With Bekko it is 19 of 24 at 128
  tokens and 18 of 24 at 256 and 512.
- **No cross-language answer comes first.** The model alone ranks 17 of the 24 first. The
  fused result ranks 0 first, at every length: in all 24 the first note is one in the
  language of the question.
- **The 128-token limit loses the end of long notes, and 512 tokens repairs that in the
  same language.** Same-language questions about the end find 6 of 8 at 128, 7 of 8 at 256
  and 8 of 8, all first, at 512. Across languages it is 3, 2 and 5 of 8.
- **A longer limit costs little on these notes.** Median recall is 16–18 ms at each length;
  storing a note takes 27 ms on average at 128 tokens and 34 ms at 512.
- **A superseded note was never returned,** in 304 recalls. The current one is in the first
  five for 7 of 8 questions with the model and 4 of 8 without.
- **An unanswerable question always returns notes,** in every configuration. The caller has
  to judge them.
- **No note of the other space was returned,** although that space held copies of every
  note, and its agent got 403 for this one.

- **A reranker puts the right note first more often, for a second of waiting.** It is first
  for 43 of the 68 answerable questions instead of 27, and in the first five for 59 instead of
  57. Median recall goes from 14 ms to 1.0 s. See [With a reranker](#with-a-reranker).

**Recommendation:** Bekko with an embedding server that reads 512 tokens of a note.
Set it before the first note; see [Changing the limit](#changing-the-limit).

## Data

[`bilingual_notes.json`](../../examples/team-memory/bilingual_notes.json) holds 40 invented
notes, 20 of them in English and 20 in Russian, and 76 questions:

| Kind | Questions | What it asks |
| --- | ---: | --- |
| `ru_to_en`, `en_to_ru` | 12 + 12 | a question in one language about a short note in the other |
| `en_to_en`, `ru_to_ru` | 6 + 6 | the same language, mostly in other words |
| `mixed` | 8 | Russian with English terms inside |
| `late_same`, `late_cross` | 8 + 8 | the last sentence of a long note, in its language and in the other |
| `correction` | 8 | a fact that a second note corrects, asked in both languages |
| `unanswerable` | 8 | nothing in the notes answers it |

The eight long notes have 153–432 tokens in Bekko's tokenizer, and the answer starts at
token 127–405. In four of them it starts after token 256. None is longer than 512 tokens,
so what a longer limit gives beyond that is not measured.

## Method

`bilingual_eval.py` starts `morgan-team` with a new data directory for each configuration
and calls it over loopback HTTP with `TeamMemoryClient`: authentication, page budget,
revisions and the 4 s deadline are all in the path. It stores every note in two spaces, each
with its own agent, and asks every question of one space with `limit=5`, one at a time.

- **Model:** `hotchpotch/bekko-embedding-v1-a8m` at `c721113d`, `onnx/model.onnx`, 384 wide,
  mean pooling, no prefixes, served by `onnx_eval_server.py` with two ONNX threads. File
  hashes are in the [JSON](2026-12-23-team-notes-bilingual.json).
- **Machine:** Intel Core Ultra 7 255H under WSL2, Python 3.12, CPU only. The one-minute
  load average was 1.6 before and 2.1 after. A second run returned the same notes in the
  same order for every question; its medians were up to 5 ms higher.

## Results

Answers in first place / in the first five:

| Kind | n | Keywords | 128 tokens | 256 tokens | 512 tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| `ru_to_en` | 12 | 0 / 0 | 0 / 10 | 0 / 10 | 0 / 10 |
| `en_to_ru` | 12 | 0 / 0 | 0 / 9 | 0 / 8 | 0 / 8 |
| `en_to_en` | 6 | 3 / 4 | 5 / 5 | 5 / 5 | 5 / 5 |
| `ru_to_ru` | 6 | 3 / 4 | 3 / 6 | 3 / 6 | 3 / 6 |
| `mixed` | 8 | 5 / 6 | 6 / 8 | 6 / 8 | 6 / 8 |
| `late_same` | 8 | 5 / 8 | 5 / 6 | 6 / 7 | 8 / 8 |
| `late_cross` | 8 | 0 / 0 | 0 / 3 | 1 / 2 | 1 / 5 |
| `correction` | 8 | 4 / 4 | 4 / 7 | 4 / 7 | 4 / 7 |
| `unanswerable`, returned something | 8 | 8 | 8 | 8 | 8 |
| Recall, median / p95 ms | | 6 / 7 | 16 / 19 | 17 / 21 | 17 / 20 |
| Storing a note, mean ms | | 13 | 27 | 30 | 34 |

At 128 tokens the model is worse than keywords alone for `late_same`: keywords find all
eight, and fusion drops two of them.

**The model's ranking alone.** A separate diagnostic ordered the current notes by cosine
similarity, outside Morgan. Superseded notes were left out.

| Kind | n | 128 tokens | 512 tokens |
| --- | ---: | ---: | ---: |
| `ru_to_en` | 12 | 9 / 11 | 9 / 11 |
| `en_to_ru` | 12 | 8 / 11 | 8 / 11 |
| `late_same` | 8 | 3 / 5 | 5 / 7 |
| `late_cross` | 8 | 1 / 4 | 2 / 7 |

## With a reranker

A later run, with `note_reranker` set to
`SugoLabs/mmarco-mMiniLMv2-L12-H384-v1` on two threads, reading 512 tokens of each pair
(`bilingual_eval.py --max-length 512 --reranker DIR`,
[JSON](2026-12-23-team-notes-rerank.json)). First place / first five:

| Kind | n | 512 tokens | with the reranker |
| --- | ---: | ---: | ---: |
| `ru_to_en` | 12 | 0 / 10 | 7 / 11 |
| `en_to_ru` | 12 | 0 / 8 | 0 / 8 |
| `en_to_en` | 6 | 5 / 5 | 5 / 5 |
| `ru_to_ru` | 6 | 3 / 6 | 6 / 6 |
| `mixed` | 8 | 6 / 8 | 7 / 7 |
| `late_same` | 8 | 8 / 8 | 7 / 8 |
| `late_cross` | 8 | 1 / 5 | 4 / 6 |
| `correction` | 8 | 4 / 7 | 7 / 8 |
| Recall, median / p95 ms | | 14 / 17 | 1028 / 1083 |

It reads the 15 best notes of the fused order. English questions about Russian notes gain
nothing, because words shared with English notes fill much of that list.
The choice of 15 notes and of fusing both orders was compared on these questions, so this
table is not a held-out result.

## Changing the limit

Morgan identifies a model by the vectors of five fixed texts of 16–102 tokens. Bekko gives
the same vectors for them at 128 and at 512 tokens (cosine 1.0), so the fingerprint cannot
show that the limit changed. Notes stored before the change keep the vector of their first
128 tokens. The limit therefore belongs to a data directory, like the model.

## Limits

- Eight or twelve questions per kind: one question is 8–13 points.
- One author wrote both the notes and the questions. Real notes are less tidy.
- The space holds 36 current notes. More notes in the question's language would push a
  cross-language answer further down.
- Handbook search was not measured at another length than 128.
