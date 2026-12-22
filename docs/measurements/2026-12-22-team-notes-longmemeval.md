# Team-note recall on LongMemEval-S: hash, keywords and local embeddings (22 December 2026)

**Implementation basis:** Morgan `8b118808c2a9438c545020a4db8989166eed2e69` for hash, L12
and e5, installed non-editable from `git archive` of that commit. Keyword-only and Bekko ran
on a snapshot of the working tree taken at about 16:52: `8b11880` plus uncommitted team-note
changes. This measures retrieval only: no answer is generated or graded.

At `8b11880`, team notes are stored with `embedding_backend="hash"`
(`morgan_brain/surfaces/team_memory.py::_store_settings`). The hash backend is
`FakeEmbedder`, a SHA-256 of the note text repeated to the vector width; it carries no
meaning. Recall still fuses that vector ranking with FTS5 by reciprocal rank (`k=60`). Each
list is `2 × top_k` long, the vector list wins ties, and the fused list is cut to `top_k`.

The working tree replaces that for a team with no model. It recalls with keywords only
(`MemoryQuery(keyword_only=True)`), and it adds an opt-in `note_embedding` model. This run
compares hash, keyword-only and three local embedding models through the same
`MemoryGate.store`/`recall` path.

The numbers come from core recall through `MemoryGate`. That is the recall the team HTTP
service calls, but the service itself (HTTP, authentication, page budget) was not exercised.

## Main results

- **Hash does worse than keyword search alone.** Its vector list is in content-hash order,
  and fusion gives it about half the slots. Note recall@5 is 75.3% with hash and 84.3% with
  keywords only. Paired over the same questions, keywords alone gain 44 and lose 2.
- **A local embedding model adds recall, not ranking.** Note recall@5 is 90.0% with L12, 91.7%
  with e5 and 90.9% with Bekko. Over keywords alone that is 33 / 6, 37 / 2 and 32 / 1 questions
  gained / lost. MRR stays close to keywords alone: 0.703–0.733, against 0.695.
- **The three models cannot be told apart on this data.** Paired differences are at most 1.7
  points and every 95% interval includes zero. Only Bekko's session-level gain over keywords
  is significant: 16 / 3 questions, +2.8 points [1.1, 4.7].
- **The measured int8 L12 file is refused after a restart.** A new process reopening a stored
  space gets `EmbeddingSpaceMismatch` on every try: fingerprint cosine 0.988–0.990, below the
  default tolerance of 0.995. The fp32 L12 file and Bekko's file pass. See
  [Restart check](#restart-check).
- **Recommendation: Bekko for teams that opt in to a model, keywords only for teams that do
  not.** Bekko's retrieval equals L12 here, and it survives a restart. e5 is not a candidate
  today: it needs query and passage prefixes, which Morgan cannot be configured to send. See
  [Recommendation](#recommendation).
- **English only.** LongMemEval is English, so this says nothing about Russian or
  cross-language team notes.

## Data

- [LongMemEval](https://github.com/xiaowu0162/LongMemEval) (Wu et al., ICLR 2025), GitHub
  `main` at `9e0b455f4ef0e2ab8f2e582289761153549043fc`, MIT licence. Since 2025-09 its README
  names the cleaned Hugging Face release as the official data:
  [`xiaowu0162/longmemeval-cleaned`](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned)
  at revision `98d7416c24c778c2fee6e6f3006e7a073259d48f`, dataset card licence MIT, language
  `en`. The file used is `longmemeval_s_cleaned.json`: 277,383,467 bytes, SHA-256
  `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442`, equal to the Hub's LFS
  object id. The paper's original `longmemeval_s`
  ([`xiaowu0162/longmemeval`](https://huggingface.co/datasets/xiaowu0162/longmemeval) at
  `2ec2a557f339b6c0369619b1ed5793734cc87533`) was not used, so these numbers are not
  comparable to the paper's tables. Filler sessions come from ShareGPT and UltraChat.
- The dataset has 500 questions. The 30 abstention questions (`_abs`: 12 multi-session, and
  6 each of single-session-user, temporal-reasoning and knowledge-update) were not run,
  because they have no evidence to retrieve. All 470 other questions were run, the same set
  for every configuration; there is no subsample.
- Each question has its own haystack of 38–62 sessions, stored as one team space per question.
  - One note per user turn together with the assistant turn that follows it
    (`user text + "\n\n" + assistant text`). A turn without that partner is its own note
    (1,947 haystack sessions across the 500 questions do not alternate strictly). That gives
    116,736 notes, about 248 per space.
  - Why pairs rather than single turns: a team note is one agent-written paragraph, and a
    pair keeps a question and its answer together the way an agent would record them.
  - Why pairs rather than sessions: a session averages about 2,400 tokens (the README's
    ~115k tokens per haystack over a measured mean of 47.7 sessions), far past the 128-token
    embedding window. Pairs also keep the turn-level `has_answer` labels scorable.
  - No session date goes into the note. Team notes carry no date in their text and
    `remember` adds none. The date matters for answering temporal questions, not for this
    retrieval.
- Notes the team service would refuse are not stored. These are blank notes (2), notes over
  the service's 16,000-character limit (23), and notes rejected by `CredentialRefused` (3).
  None of them holds evidence.

## Method

`examples/benchmarks/longmemeval_team_notes.py run` does the following for each question:

- **Database.** Builds a fresh scratch database with the team service's settings
  (`owner_user_id="team"`, `db_busy_timeout_ms=100`). Only the embedding fields differ
  between configurations.
- **Store.** Stores every note through `MemoryGate.store` with the fields
  `TeamMemory.remember` uses: `user_id="team"`, `project` set to the space, `author_id` and
  `client` set to the agent, `OriginKind.REMEMBER`, `Scope.SHARED`, `instruction_like`, and a
  fresh hex id.
- **Recall.** Recalls the question with
  `MemoryQuery(user_id="team", project=space, text=question, top_k=k)`, opening a new context
  per request as the service does. The keyword-only configuration adds `keyword_only=True`.
  `top_k=5` (the service default) and `top_k=10` are separate calls, because `top_k` also
  sets the length of both candidate lists.
- **Not applied.** The space page budget. `MORGAN_RECALL_FLOOR_MARGIN` is unset, so no floor
  applies; the runner refuses to start if any `MORGAN_*` variable is set.
- **Checks.** Each run confirms that the database holds one FTS row per stored note, and that
  a recall with the exact text of a stored evidence note returns that note first.

| Configuration | Embedding | Server | Code |
| --- | --- | --- | --- |
| hash | `FakeEmbedder`, 1,024 wide (the team setting at `8b11880`) | none | `8b11880` |
| keyword-only | none at recall; the write path still stores the hash vector | none | working tree |
| L12 | [`paraphrase-multilingual-MiniLM-L12-v2`](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/tree/e8f8c211226b894fcb81acc59f3b34ba3efd5f42) `e8f8c211`, `onnx/model_quint8_avx2.onnx` (int8), Apache-2.0, 384 wide | `examples/team-memory/onnx_eval_server.py` | `8b11880` |
| e5 | [`multilingual-e5-small`](https://huggingface.co/intfloat/multilingual-e5-small/tree/614241f622f53c4eeff9890bdc4f31cfecc418b3) `614241f6`, `onnx/model_qint8_avx512_vnni.onnx` (int8), MIT, 384 wide, `query:`/`passage:` prefixes, each followed by a space | `examples/benchmarks/longmemeval_onnx_server.py` | `8b11880` |
| Bekko | [`bekko-embedding-v1-a8m`](https://huggingface.co/hotchpotch/bekko-embedding-v1-a8m/tree/c721113d59a1d91b447450324f51c4b3332c924a) `c721113d`, `onnx/model.onnx`, MIT, 384 wide, no prefixes | `examples/team-memory/onnx_eval_server.py` | working tree |

- **Common settings.** All three models use attention-mask mean pooling, a 128-token window
  and two ONNX threads per server. L12's own `max_seq_length` is 128. e5 supports 512 and
  Bekko 8,192 tokens, but both were run at 128 so every model sees the same text.
- **Bekko's file.** Per its card, `onnx/model.onnx` stores only the token-embedding table as
  int8; the transformer layers stay fp32. Bekko was added after the other runs. It was chosen
  on handbook data before this run, not on LongMemEval.
- **e5 prefixes.** The e5 card says inputs need the prefixes, or quality degrades. Morgan has
  no prefix setting: `embedding_spaces` has `query_prefix`/`document_prefix` columns, but
  nothing writes or applies them. The benchmark server therefore adds `query:` and a space to inputs
  that are exactly a LongMemEval question, and `passage:` and a space to everything else, including
  the fingerprint strings. The e5 row is **measured through a prefix server that Morgan
  cannot be configured to use today**.
- **Keyword-only check.** The keyword-only run returns the same top-5 and top-10 notes, in
  the same order, on all 470 questions as `FtsIndex.search` read from the `8b11880` hash
  databases. That diagnostic is what the paired keyword rows were first computed from.
- **File hashes.** Model and tokenizer SHA-256 values are in the
  [JSON](2026-12-22-team-notes-longmemeval.json). The L12 files match the handbook pins in
  [the handbook measurement](2026-12-team-handbook-retrieval.md).

Metrics come from `answer_session_ids` and the turn-level `has_answer` labels:

- **Session Recall@k (any / all):** some / every evidence session has a note in the top `k`.
- **Note Recall@k (any / all):** some / every note holding a `has_answer` turn is in the top
  `k`. **Note MRR@k** is the reciprocal rank of the first such note.
- **Paired comparison.** For each pair of configurations:
  - the questions only one of the two retrieves;
  - an exact two-sided sign test (McNemar) on those discordant questions;
  - the difference in recall with a 95% paired bootstrap interval (10,000 resamples of the
    470 questions, seed `20261222`).
- **Window split:** whether every `has_answer` turn ends within the first 128 tokens of its
  note. With the XLM-R tokenizer that L12 and e5 share, it holds for 398 questions and fails
  for 72; 49 of the 72 are single-session-assistant questions, whose answer sits in the
  assistant half of the note. With Bekko's own tokenizer, the split is 409 / 61.

## Results (470 questions)

| `top_k=5` | Session any | Session all | Note any | Note all | Note MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| hash (`8b11880`) | 90.9% | 57.2% | 75.3% | 39.4% | 0.338 |
| keyword-only | 94.5% | 76.2% | 84.3% | 64.3% | 0.695 |
| L12 | 96.2% | 80.0% | 90.0% | 65.5% | 0.703 |
| e5 (prefix server) | 96.2% | 80.9% | 91.7% | 69.4% | 0.730 |
| Bekko | 97.2% | 81.3% | 90.9% | 69.4% | 0.733 |

| `top_k=10` | Session any | Session all | Note any | Note all | Note MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| hash (`8b11880`) | 96.0% | 78.1% | 86.2% | 63.2% | 0.328 |
| keyword-only | 97.2% | 84.3% | 91.1% | 74.5% | 0.704 |
| L12 | 98.5% | 89.8% | 95.7% | 79.8% | 0.707 |
| e5 (prefix server) | 98.3% | 90.0% | 95.5% | 81.5% | 0.736 |
| Bekko | 98.7% | 90.9% | 95.3% | 82.8% | 0.740 |

Paired, at `top_k=5`. Each cell shows the questions only the first / only the second
configuration retrieves, the difference in points with its 95% bootstrap interval, and the
sign-test p:

| Comparison | Session any@5 | Note any@5 |
| --- | --- | --- |
| hash vs. keyword-only | 4 / 21, +3.6 [1.7, 5.7], p=9.1e-4 | 2 / 44, +8.9 [6.2, 11.7], p=3.1e-11 |
| hash vs. L12 | 4 / 29, +5.3 [3.2, 7.9], p=1.1e-5 | 4 / 73, +14.7 [11.5, 18.3], p=1.9e-17 |
| hash vs. e5 | 4 / 29, +5.3 [3.2, 7.9], p=1.1e-5 | 2 / 79, +16.4 [13.0, 20.0], p=2.7e-21 |
| hash vs. Bekko | 1 / 31, +6.4 [4.3, 8.7], p=1.5e-8 | 2 / 75, +15.5 [12.1, 19.1], p=4.0e-20 |
| keyword-only vs. L12 | 5 / 13, +1.7 [0.0, 3.4], p=0.10 | 6 / 33, +5.7 [3.2, 8.3], p=1.4e-5 |
| keyword-only vs. e5 | 6 / 14, +1.7 [0.0, 3.6], p=0.12 | 2 / 37, +7.4 [4.9, 10.0], p=2.8e-9 |
| keyword-only vs. Bekko | 3 / 16, +2.8 [1.1, 4.7], p=0.004 | 1 / 32, +6.6 [4.3, 8.9], p=7.9e-9 |
| L12 vs. e5 | 6 / 6, 0.0 [−1.5, 1.5], p=1.0 | 10 / 18, +1.7 [−0.4, 4.0], p=0.18 |
| L12 vs. Bekko | 2 / 7, +1.1 [−0.2, 2.3], p=0.18 | 7 / 11, +0.9 [−0.9, 2.6], p=0.48 |
| e5 vs. Bekko | 3 / 8, +1.1 [−0.2, 2.6], p=0.23 | 11 / 7, −0.9 [−2.6, 0.9], p=0.48 |

The same at `top_k=10`:

| Comparison | Session any@10 | Note any@10 |
| --- | --- | --- |
| hash vs. keyword-only | 5 / 11, +1.3 [−0.4, 3.0], p=0.21 | 6 / 29, +4.9 [2.6, 7.4], p=1.2e-4 |
| hash vs. L12 | 1 / 13, +2.6 [1.1, 4.3], p=0.002 | 4 / 49, +9.6 [6.8, 12.6], p=7.1e-11 |
| hash vs. e5 | 2 / 13, +2.3 [0.9, 4.0], p=0.007 | 2 / 46, +9.4 [6.6, 12.1], p=8.4e-12 |
| hash vs. Bekko | 2 / 15, +2.8 [1.1, 4.5], p=0.002 | 2 / 45, +9.1 [6.4, 11.9], p=1.6e-11 |
| keyword-only vs. L12 | 2 / 8, +1.3 [0.0, 2.6], p=0.11 | 5 / 27, +4.7 [2.3, 7.0], p=1.1e-4 |
| keyword-only vs. e5 | 2 / 7, +1.1 [−0.2, 2.3], p=0.18 | 4 / 25, +4.5 [2.3, 6.8], p=1.0e-4 |
| keyword-only vs. Bekko | 1 / 8, +1.5 [0.2, 2.8], p=0.039 | 2 / 22, +4.3 [2.3, 6.4], p=3.6e-5 |
| L12 vs. e5 | 3 / 2, −0.2 [−1.3, 0.6], p=1.0 | 7 / 6, −0.2 [−1.7, 1.3], p=1.0 |
| L12 vs. Bekko | 2 / 3, +0.2 [−0.6, 1.1], p=1.0 | 7 / 5, −0.4 [−1.9, 1.1], p=0.77 |
| e5 vs. Bekko | 2 / 4, +0.4 [−0.6, 1.5], p=0.69 | 6 / 5, −0.2 [−1.7, 1.1], p=1.0 |

By question type, `top_k=5`, each cell shown as hash / keyword-only / L12 / e5 / Bekko:

| Type | n | Note any (%) | Note all (%) | Note MRR | Session all (%) |
| --- | ---: | --- | --- | --- | --- |
| knowledge-update | 72 | 86.1 / 95.8 / 97.2 / 98.6 / 98.6 | 26.4 / 81.9 / 80.6 / 81.9 / 83.3 | .361 / .775 / .750 / .750 / .770 | 58.3 / 94.4 / 94.4 / 93.1 / 90.3 |
| multi-session | 121 | 65.3 / 78.5 / 90.1 / 92.6 / 90.1 | 11.6 / 33.1 / 37.2 / 40.5 / 43.0 | .284 / .592 / .662 / .698 / .672 | 31.4 / 51.2 / 60.3 / 60.3 / 62.8 |
| single-session-assistant | 56 | 89.3 / 96.4 / 98.2 / 98.2 / 96.4 | 89.3 / 96.4 / 98.2 / 98.2 / 96.4 | .410 / .861 / .847 / .845 / .851 | 100 / 100 / 100 / 100 / 100 |
| single-session-preference | 30 | 40.0 / 53.3 / 76.7 / 66.7 / 70.0 | 23.3 / 36.7 / 66.7 / 50.0 / 53.3 | .179 / .372 / .524 / .458 / .529 | 50.0 / 73.3 / 86.7 / 86.7 / 93.3 |
| single-session-user | 64 | 89.1 / 92.2 / 96.9 / 98.4 / 96.9 | 89.1 / 92.2 / 96.9 / 98.4 / 96.9 | .428 / .839 / .824 / .839 / .846 | 96.9 / 98.4 / 100 / 98.4 / 98.4 |
| temporal-reasoning | 127 | 74.0 / 81.1 / 81.9 / 86.6 / 86.6 | 29.9 / 62.2 / 53.5 / 66.9 / 64.6 | .336 / .678 / .632 / .707 / .710 | 44.1 / 68.5 / 70.1 / 74.8 / 74.0 |

- **Hash wastes about half its slots.** Only 1,088 of the 2,350 hash top-5 notes (46.3%) were
  keyword candidates at all. Rank 1 was a keyword candidate in 161 of 470 questions. The rest
  of the slots are filled in content-hash order.
- **Most of the gain over hash comes from dropping the hash list.** Overall note recall@5
  rises 9.0 points from hash to keywords only, then another 5.7 points with L12, 7.4 with e5
  and 6.6 with Bekko.
- **The models add "find at least one evidence note", not better ranking.**
  - Against keywords only, note recall@5 rises most on multi-session questions (+11.6 to
    +14.1 points) and preference questions (+13.4 to +23.4, n=30). L12 and e5 are ahead on
    every type; Bekko ties on single-session-assistant (96.4%).
  - Overall MRR@5 is 0.703–0.733, against 0.695 for keywords only.
  - L12 trails keywords only on temporal-reasoning (MRR 0.632 vs. 0.678, note-all 53.5% vs.
    62.2%). e5 and Bekko do not: 0.707 / 0.710 MRR and 66.9% / 64.6% note-all.
  - All three models trail keywords only slightly on knowledge-update and
    single-session-assistant MRR.
- **The models are not distinguishable here.** On note recall@5, L12 vs. e5 is 10 / 18
  questions (p=0.18), L12 vs. Bekko 7 / 11 (p=0.48) and e5 vs. Bekko 11 / 7 (p=0.48); every
  interval includes zero.
  Preference questions (n=30) rank the three differently.
- **The 128-token window does not explain the gap.** Where the evidence fits in the window,
  note recall@5 over keywords only gains:
  - L12 +6.3 and e5 +8.3 points (n=398, XLM-R split);
  - Bekko +7.6 points (n=409, its own split).

  Where it does not fit, the gain is 2.8 points for L12 and e5 (n=72) and 0 for Bekko (n=61).
  That stratum is near its ceiling already: keywords only reach 94.4% and 95.1% there.

## Restart check

The runs above never reopened a database from a second process: each question's database
was fresh and used by one process. `examples/benchmarks/longmemeval_fingerprint_restart.py`
does that. It stores 3 notes, then recalls from a new process whose first request carries
Morgan's 5 fingerprint strings batched with a query of 20, 400 or 3,000 characters.

| Model file | Result, 3 new processes |
| --- | --- |
| L12 `onnx/model_quint8_avx2.onnx` (the file measured above) | refused 3 / 3, `EmbeddingSpaceMismatch`, fingerprint cosine 0.9886 / 0.9902 / 0.9880 < 0.995 |
| L12 `onnx/model.onnx` (fp32, SHA-256 `10f7a088420252b26caf819236ca2c9d2987afd0fc06fec7553b542a5655a05a`) | passed 3 / 3 |
| Bekko `onnx/model.onnx` (the file measured above) | passed 3 / 3, here and in a separate check by the team lead |
| e5 `onnx/model_qint8_avx512_vnni.onnx` (prefix server) | passed 3 / 3 |

- **The exact error.** The first refusal read: `EmbeddingSpaceMismatch: embedding space 1
  (paraphrase-multilingual-MiniLM-L12-v2, 384 dims) does not match the model at
  MORGAN_EMBEDDING_ENDPOINT: fingerprint cosine 0.9886 < 0.995 on 2 of 5 strings; …`. All
  three messages are in the JSON in full.
- **Likely cause.** The fp32 L12 file passes, which points to int8 dynamic quantization. It
  scales activations over the whole padded batch, so a vector depends on what it is batched
  with. Bekko's file quantizes only its token-embedding table, with no activation
  quantization.
- **e5's pass is not a safety margin.** Against the same text embedded alone, two batched
  embeddings from the e5 int8 file measured cosine 0.9972 and 0.9979, only 0.002–0.003 above
  the threshold.
- **The refusal persists.** A refused check is not cached as proven, so every later call is
  checked again (`checked_embedder.py`).
- **The handbook path never checks.** It builds its embedder without the database
  (`team_memory.py:246` at `8b11880`), so the same int8 file is never fingerprint-checked
  there. A test with a fresh database in a single process cannot catch this.
- **fp32 vs. int8 L12 rankings, on 30 questions only.** The latency sample (5 per type) was
  run with the fp32 file and compared with the int8 full-run records for those questions.
  Rankings do not depend on load.
  - Session-any and note-any at 5 and 10 match on every question.
  - Top-5 overlap averages 92.7% (minimum 60%); 15 of 30 top-5 lists are in the same order.
  - Note-all@5 is 76.7% for fp32 against 83.3% for int8, a difference of 2 questions.
  - Its timings overlapped other jobs and were discarded. fp32 over all 470 questions was
    not measured.

## Recommendation

- **Teams that opt in to a model: Bekko.** That is `bekko-embedding-v1-a8m`, `onnx/model.onnx`
  at `c721113d`, served as measured here.
  - Its retrieval equals L12 on these 470 questions: paired differences within ±1.1 points,
    and every interval includes zero.
  - It survives a restart, which the measured L12 file does not.
  - It needs no prefixes, and its licence is MIT.
  - It is the only model whose session-level gain over keywords only is significant
    (+2.8 points [1.1, 4.7]).
- **Teams without a model: keywords only, not hash.** That wins 44 / 2 questions at note
  level and costs nothing at recall.
- **e5 needs a Morgan change before it can be considered.** Its numbers are at least as good,
  but they depend on query/passage prefixes that Morgan cannot send today.
- **What this does not establish.**
  - Bekko was the one late candidate; it was not picked from a model search on this data.
  - The data is English only, and the window was 128 tokens.
  - Bekko's card recommends OpenVINO rather than ONNX Runtime on CPU (about 5.5× faster on
    its authors' Ryzen 9 7950X); that backend was not measured here.

## Cost and failures

Clean serial pass: 30 questions (5 per type, seed `20261222`, ids in the JSON) and 7,418
store calls per configuration. One configuration at a time, one worker, and one server with
two ONNX threads, with no other benchmark or test running. Code: a snapshot of the working
tree taken at 17:21. Recall times include opening the database context. With n=30, the
recall p95 is the second-highest value.

| Configuration | Load before → after | Store per note, p50 / p95 | Recall `top_k=5`, p50 / p95 | Recall `top_k=10`, p50 / p95 |
| --- | --- | --- | --- | --- |
| keyword-only | 1.58 → 1.38 | 3.4 / 6.7 ms | 5.8 / 10.4 ms | 5.7 / 10.5 ms |
| L12 (int8) | 1.38 → 2.11 | 29.5 / 50.2 ms | 19.3 / 26.3 ms | 19.1 / 25.3 ms |
| Bekko | 2.11 → 2.14 | 28.8 / 49.2 ms | 19.0 / 30.9 ms | 19.2 / 30.5 ms |

Load is the 1-minute load average on 16 logical CPUs. A model adds about 25 ms to the median
note write and about 13 ms to the median recall.

The full runs shared the host with other jobs (load average 9–26). Their times are loaded
throughput, not speed:

| Configuration | Workers | Wall time | Store time per note | Median recall, `top_k` 5 / 10 |
| --- | ---: | ---: | ---: | --- |
| hash | 4 | 1,126 s | 36 ms | 38 / 39 ms |
| L12 | 3 | 6,091 s | 153 ms | 87 / 82 ms |
| e5 | 3 | 7,742 s | 196 ms | 106 / 102 ms |

The team lead ran the keyword-only and Bekko runs, in 2 and 5 shards. Their timings are not
used.

- **Three transient write failures.** One L12 question and one e5 question in the full
  runs, and one question in the 30-question fp32 pass, failed with `ProviderUnreachable`
  (`ConnectTimeout` after 6.6, 10.3 and 5.8 s) while storing notes, each while other jobs
  loaded the host. Each was rerun once and succeeded; the failed attempts are recorded
  verbatim in the JSON. These runs do not separate Morgan's client from the single-threaded
  reference server (`http.server`).
  - These ran with Morgan's default embedding budgets: 5 s for an unreachable host, 60 s of
    retries, 50 s per attempt. The handbook path's tighter budgets (0.5 s unreachable, 2 s
    retry, 1.25 s per attempt) were not tested on note writes.
  - This is the operational cost of opting in: with a model backend, every note write
    depends on the embedding server answering within its budget. Keyword-only never does.
- **One run lost to the harness.** The first e5 attempt died at startup because its shell
  script was edited while it ran. It completed no question and was restarted from scratch.
- **Discarded timings.** Earlier serial passes overlapped other jobs on the host and were
  discarded.

## Limits

- **Retrieval only.** Nothing was answered. A retrieved note may still not be enough to
  answer, and knowledge-update questions do not check whether the current fact outranks the
  superseded one.
- **English only.** The dataset is English, so this says nothing about Russian or
  cross-language notes, which are the reason to prefer a multilingual model.
- **The notes are chat transcripts, not agent-written notes.** They are synthetic and public
  user–assistant chat pairs, about 248 per space. Real team spaces differ in size, style and
  vocabulary overlap with the questions.
- **128-token window.** Only the first 128 tokens of each note were embedded; FTS5 indexes
  all of it. A 512-token e5 run was skipped: per-note inference measured about 3× slower
  (126 vs. 42 ms), roughly 2.5 hours for a 230-question subsample on the shared host.
- **Two code bases.** Keyword-only and Bekko ran on the working tree, the others on
  `8b11880`. Keyword-only ranks identically to the `8b11880` FTS5 ranking on all 470
  questions. A source diff shows no change to vector search, fusion or the stores between
  the two; the L12 run was not repeated on the working tree.
- **The measured L12 file does not survive a restart under the default fingerprint
  tolerance** ([Restart check](#restart-check)). Its fp32 sibling does, but was compared on
  30 questions only, and its cost is not measured.
- **e5 is not a deployable Morgan configuration today.** Its result depends on prefixes
  that Morgan cannot set.
- **Single runs.** One run per configuration. Hash is deterministic; a rerun of one question
  reproduced its rankings exactly. The models embed one note per request, except the first
  request per database, which carries the fingerprint strings.
- **Not exercised.** The HTTP layer, authentication, the space page budget, the relevance
  floor and abstention.
- **Different host.** This CPU is an Intel Core Ultra 7 255H in WSL2, not the EPYC host of
  the handbook measurements.

## Reproduce

The three benchmark scripts are new in this change and do not exist at `8b11880`. The runs
used wrapper scripts that started one server per shard and ran the shards in parallel. The
commands below give the same arguments without the wrapper.

Environment:

- Windows 11 Enterprise 10.0.26300, WSL 3.0.5.0, Ubuntu 24.04.5, 16 logical CPUs, 15 GB RAM.
- Python 3.12.12 (uv 0.9.5 offers no newer 3.12; CI uses 3.12.16), SQLite 3.50.4.
- `onnxruntime==1.23.2`, `tokenizers==0.22.1`, `numpy==2.5.5`, `sqlite-vec==0.1.9`,
  `httpx==0.29.0`, `pydantic==2.14.4`, `pydantic-settings==2.16.4`.

The servers need onnxruntime, tokenizers and NumPy; `report --tokenizer` needs tokenizers.
Every process ran with `OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
NO_PROXY=127.0.0.1,localhost`.

```sh
uv venv -p 3.12.12 .venv && uv pip install --python .venv \
  . onnxruntime==1.23.2 tokenizers==0.22.1 numpy==2.5.5
. .venv/bin/activate && mkdir -p /tmp/lme
curl -fLO https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/98d7416c24c778c2fee6e6f3006e7a073259d48f/longmemeval_s_cleaned.json
B=examples/benchmarks/longmemeval_team_notes.py
DATA=longmemeval_s_cleaned.json

# hash (8b11880): shards 0/4 .. 3/4 in parallel
python -I $B run $DATA hash.shard0.jsonl --scratch /tmp/lme --shard 0/4 --fts-diagnostic

# keyword-only (working tree; the runner refuses --keyword-only on 8b11880)
python -I $B run $DATA kw.shard0.jsonl --scratch /tmp/lme --shard 0/2 --keyword-only

# L12 or Bekko: one server per shard; the server prints its port
python -I examples/team-memory/onnx_eval_server.py MODEL_DIR --model MODEL
python -I $B run $DATA MODEL.shard0.jsonl --scratch /tmp/lme --shard 0/3 \
  --endpoint http://127.0.0.1:$PORT/v1 --model MODEL --dim 384

# e5: questions.json holds the 500 question strings ([{"question": ...}]); the dataset works too
python -I examples/benchmarks/longmemeval_onnx_server.py E5_DIR --model multilingual-e5-small \
  --threads 2 --max-length 128 --questions questions.json \
  --query-prefix "query: " --passage-prefix "passage: "
python -I $B run $DATA e5.shard0.jsonl --scratch /tmp/lme --shard 0/3 \
  --endpoint http://127.0.0.1:$PORT/v1 --model multilingual-e5-small --dim 384

# report: every configuration is paired against the first one listed
python -I $B report $DATA 'hash.shard*.jsonl' 'kw.shard*.jsonl' 'l12.shard*.jsonl' \
  'e5.shard*.jsonl' 'bekko.shard*.jsonl' --tokenizer L12_DIR/tokenizer.json

# restart check, against a running server
python -I examples/benchmarks/longmemeval_fingerprint_restart.py \
  --endpoint http://127.0.0.1:$PORT/v1 --model MODEL --dim 384
```

- **Model directories.** `MODEL_DIR`, `L12_DIR` and `E5_DIR` each hold the pinned
  `tokenizer.json`, plus the ONNX file named above saved as `model.onnx`.
- **Resuming and failures.** `run` appends one line per question, holding identifiers, ranks
  and timings but no dataset text. On restart it skips finished questions. A failed question
  is written with its error and stays there until its line is removed and the shard is run
  again.
- **Pairings.** `report` pairs every configuration against the first one listed. Each
  comparison above came from a report whose first configuration is the left-hand side.
- **Latency pass.** That pass is `run ... --per-type 5`, with one worker and one server and
  one configuration at a time. Records written since that pass also carry per-call store
  times.
