# Authenticated handbook requests on short questions

Use this follow-up to decide whether the
[lexical component result](https://github.com/lazarevtill/Morgan/pull/180)
survives request parsing, access checks, empty note lookup, ranking and serialization.
Compare `6293b51420f7e36554d40e276e5dc9274c2d8455` to the integrated head
`51b47c28ef18720845bcb1a67bb17ebd9e489aec`. Their only production difference is the
zero-frequency shortcut in the BM25 loop. No parameters or production changes are under
development here. Negative results limit the service claim.

## Sources and split

Benchmark engineers should use the Stanford [SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/)
[development JSON](https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json),
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), by Rajpurkar and
colleagues ([2016](https://aclanthology.org/D16-1264/), [2018](https://aclanthology.org/P18-2124/)).
The 4,370,528 bytes have SHA-256 `80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8`.
Keep the text and generated Git repository local. Check input, snapshot, query and response
digests. The workers saw Wikipedia passages when writing questions. This is a proxy for
short source-finding queries, without a guarantee about support in other paragraphs.

- Use all 1,204 paragraphs in file order in both splits. Replace CR and LF with single
  spaces character by character. Split at the last whitespace within 1,100 characters,
  with no gaps, overlap or truncation. Preserve source offsets. Prepend the same neutral
  Markdown heading `## ...` to each piece. Pack neutral files in source order within
  60 KiB by UTF-8 bytes. Pin a deterministic Git snapshot. Verify all loaded chunks.
  Include no article names, questions, answers, offsets or labels as added search terms.
- Sort articles on SHA-256 of UTF-8 `morgan-I-article/` followed by the title.
  Use the first ten articles for development and remaining 25 for confirmation. For each
  article pick eight questions, alternating answerable and impossible starting with
  answerable. Take the smallest SHA-256 of `morgan-I-v1/` plus question ID within each
  label whose paragraph is still unused in the article. Order each panel on SHA-256 of
  `morgan-I-order/` plus ID. Submit the question verbatim. Retain every selected record.
  The panels have disjoint source articles and the same distractor corpus.
- Keep k=8 with complete chunks up to 1,200 characters. Keep multiple hits on the same
  paragraph as separate slots. Compare to no retrieval and SQLite FTS5 BM25 over exactly
  the loaded `searchable` text, unicode61 with diacritic removal 2, Morgan's quoted OR
  query, rank then insertion order. Standalone search excludes application overhead.

## Request and integrity checks

Service maintainers should reproduce a warm lexical fallback. Start each arm in a fresh
process with its own temporary spaces and synthetic grants. Use the real Git loader,
`TeamMemory.from_file`, `build_team_app` and in-process HTTPX ASGI transport. Inject an
unavailable embedding adapter, with no model, listener, live token or network request.
Warm up with eight untimed requests. Require one offline failure followed by zero timed
adapter calls during the normal cooldown. Use no notes or reranker.

Time a sequential authenticated POST through the complete body on the same client,
excluding setup, warmup and scoring. Require success, empty note results, lexical mode,
exact authorized citation metadata, ordered payload and body parity. Denied and unrelated
space controls must never receive the target data. Check revocation after measuring.
A difference or missing request stops the comparison. No latency result excuses a failure.

## Scoring and decision

Reviewers should compare eight alternating AB/BA pairs per split. Pin each run to one
Ryzen AI Max+ 395 CPU under Ubuntu 24.04 WSL2, Python 3.12.3, SQLite 3.45.1, hash seed 0
and one thread. Use monotonic nanoseconds, the median of eight within-pair fractional
reductions in block totals and a 95% percentile interval from 10,000 resamples of whole
pairs, seed 301. Report medians of block p50, p95 and p99 by nearest rank and raw timings.

- Require 20% savings to justify a full-request performance claim, at least seven wins,
  a positive lower interval bound and median p95 no more than 110% of control. Stop after
  a failed development gate. Require both panels to pass on independent execution before
  accepting the narrow claim. Allow one timed job at a time, 30 minutes, two GiB RAM,
  200 MiB new temporary disk, zero inference fees and no model downloads.
- For answerable questions report recovery of the annotated paragraph at 1 and 8,
  reciprocal rank and binary nDCG at 8, and coverage of at least one complete annotated
  answer span in a retrieved chunk at 8. Count split spans as misses unless another
  annotation is covered. Report differences against FTS5 with article-cluster resampling
  for paragraph recall at 8. Use the same percentile procedure over articles.
- For impossible questions report nonempty and designated-paragraph counts separately.
  An impossible label applies to the supplied paragraph only. It cannot score corpus-wide
  abstention or hallucination. No measurement covers real network, populated notes,
  semantic retrieval, model answers or production throughput.
