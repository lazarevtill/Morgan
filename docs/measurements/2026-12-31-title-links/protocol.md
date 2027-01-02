# Can title mentions recover a missing supporting paragraph?

Retrieval engineers can use this offline test to check a narrow transfer hypothesis.
A passage can name a second source without repeating the original question's words.
[TitleBridge](https://arxiv.org/abs/2612.45681v1) tested hybrid seeds and title mentions
on Wikipedia collections. A [related component study](https://arxiv.org/abs/2612.36692v1)
found different results on news. We test a simpler lexical policy inside a supplied
candidate set. This cannot establish open-corpus discovery or general answer quality.

## Data and leakage controls

Use public [MuSiQue-Ans v1.0](https://github.com/StonyBrookNLP/musique#data) by
[Trivedi et al.](https://aclanthology.org/2022.tacl-1.31/), distributed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The
[development mirror][data] has 30,439,728 bytes, SHA-256
`15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b`.
We verified the same bytes against the Git object at a [second mirror][second].
Use only these development records. Keep all text local. Publish aggregate scores,
opaque identifiers, hashes and numerical outcomes. Never execute corpus content.

Of 2,417 answerable questions, 2,401 supply 20 candidates and 16 supply 17 to 19.
Keep those smaller sets unpadded. Score original supporting paragraph indices separately
even for repeated titles. Questions span two, three and four hops. Before ranking, check
the distinct supporting indices against the decomposition. Do not pass decomposition,
answer fields, labels, source question IDs, original positions or passage indices to ranking.

The authors warn of overlap with seed data. Across the [single-hop map][map] and
[Stanford SQuAD 2.0 development][squad], 63 question IDs overlap. The SQuAD
[attribution and file hash](../2026-12-31-handbook-requests/protocol.md) apply here too.
Use question and article identifiers for exclusion only. No prior study's confirmation
queries are ranked. This check cannot detect every paraphrase. Both this corpus and the
inspiration already appear in public research. A new split here measures internal transfer.

[data]: https://huggingface.co/datasets/dgslibisey/MuSiQue/blob/763b65f844118a148e92bb88e7de5cb191b4c5dc/musique_ans_v1.0_dev.jsonl
[second]: https://huggingface.co/datasets/voidful/MuSiQue/tree/a7d9f9adf6191604fc67cde318ee1a86fcf7babc
[map]: https://huggingface.co/datasets/voidful/MuSiQue/blob/a7d9f9adf6191604fc67cde318ee1a86fcf7babc/dev_test_singlehop_questions_v1.0.json
[squad]: https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json

## Freeze the split

Benchmark maintainers should determine cohort hashes before evaluating any policy.
Normalize text by NFKC, case folding and runs of Unicode alphanumeric characters,
treating underscores and punctuation as separators. Hash compact UTF-8 JSON arrays
using SHA-256, no ASCII escaping, with integers interpreted big-endian for partitioning.

1. Exclude a question if its normalized text or a component question matches SQuAD dev,
   or a required title matches a SQuAD dev article. Apply the [prior lexical and credential
   checks](../../../examples/relay_hotpot_retrieval.py) to each query and each paragraph
   including title. Remove inadmissible documents. Exclude a query missing a required
   document. Report all exclusions and counts by hop.
2. Process survivors in ascending hash order of `[7193,"row",qid]`. Connect on equal
   normalized question, shared decomposition ID, shared normalized supporting title or
   shared normalized supporting body. Ignore empty keys. If merging would exceed
   16 questions, quarantine the incoming row without registering it. This cap limits
   dominant groups and favors less connected subjects. Record every quarantined ID.
3. Assign a component to development if the hash of `[7193,"split",sorted_qids]` modulo
   three is zero. Otherwise reserve it for confirmation. Verify disjoint keys, disclose
   shared distractors and check at least 70% retention, 400 and 800 questions and
   40 and 80 components respectively. Defer on failure. Do not redraw.

## Matched inputs and arms

Engineers should compare the benefit of packing separately from Morgan's contribution.
Use base `f2d8857d41928d60f456461b61afdf7f076c91cc`. For each question, sort the
candidate records by hash of `[7193,"order",qid,original_idx]`. Assign fixed-width
local citation IDs 00 to 19 in that order. Store title, newline and body exactly once,
in the same order for each method, in fresh in-memory indexes per question.

- Empty retrieval emits `[]`. Use standalone FTS5 unicode61 with diacritic removal 2,
  once with Morgan's native quoted OR and once with distinct non-stopwords from the
  [SciFact example](../../../examples/scifact_recall.py). Sort equal ranks by local ID.
  Use the actual MemoryGate with a fixed UTC clock, one owner and project, import origin,
  no embeddings, keyword only and k=20. Verify returned scope, content and citations.
- Measure direct and linked packing over actual Gate hits alone. For a separate closed
  pool comparison, append nonhits to each retriever's results in the same frozen local
  order. This grants every method the same candidate access. Appending a nonhit is
  unavailable to ordinary Gate callers. Never transfer that operation into the runtime.
- In each completed list compare direct order, query-title priority, one link at slot
  two and cumulative links. For query priority, put all titles found in the question
  first. For links, prefer the earliest fitting remaining paragraph whose full nonempty
  normalized title occurs as contiguous tokens in any one previously emitted body.
  Use no matching across boundaries. One-link uses only the first body for slot two.
  Cumulative repeats until full. Fall back to the first fitting paragraph. Preserve
  duplicate and one-token titles, lexical order within priority groups and all nonhits.
- Serialize an array of `[local_id,title,body]` arrays as compact UTF-8 JSON with no ASCII
  escaping. Count citations, escaping and delimiters. At most five whole paragraphs and
  4,096 bytes, no repeats. Never link from a skipped item. Keep each package hash and
  ordered choices for verification. Freeze a second order seed 2081 to check sensitivity
  on a successful development comparison before using confirmation.

## Decisions

Reviewers should use the fraction of questions containing **every** supporting paragraph
after packing. Compare cumulative links on the completed Gate list to the strongest simpler
arm, including one-link controls. Recompute that rival on each of 10,000 paired resamples
of components with replacement, seed 301. Give each question equal weight. Keep infeasible
sets in the denominator. Report how often all gold can fit, per-hop outcomes, paired wins,
ties and losses, mean recall, precision, MRR, nDCG, bytes and promotions of nonhits.

Require at least five percentage points gained, a positive lower endpoint (250th and
9,750th sorted samples), at most two points lost against the best simpler mean recall
and at most two lost against the best completed direct precision. No hop group of
50 or more may lose over five points in completeness against the completed Gate direct
order. Five points would cover at least 40 additional questions at the minimum
confirmation size. Reapply these gates against the strongest standalone cumulative
control for Morgan-specific credit. Check separately for an improvement over direct
Gate hits with no extra candidate access.

Stop on a failed development gate. Require the same policy gates on the second order
and independent confirmation, exact paired methods and a fresh independent rerun.
Any incorrect citation, scope mismatch or unreported exclusion invalidates the result.
Even a pass authorizes only an offline finding. No reader, model, token cost, graph
deployment or permission change. Use the same Python 3.12.3 Linux environment as the
[service study][host], one thread, 45 minutes per run, 512 MiB RAM and 100 MiB scratch.
Report runtime as a diagnostic. No comparative latency claim.

[host]: https://github.com/lazarevtill/Morgan/pull/184
