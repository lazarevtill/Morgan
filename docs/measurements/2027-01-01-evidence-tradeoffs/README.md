# Three optimizations that missed their acceptance thresholds

Maintainers can use this ledger to decide which costs still justify investigation after
the [previous wave][prior]. None of these experiments changes [main][main]. The full
drivers, raw measurements, commands and scores are on pinned research revisions.
Every confirmation panel stayed closed. Operators repeated development runs on the
same host, so agreement checks reproducibility without enlarging the sample.

## Decisions

Reviewers can follow each row to the acceptance criteria and all matched alternatives.
Gains use the stated baseline. A comparison with a weaker control can change the conclusion.

| Hypothesis | Owner | Baseline | Candidate | Dataset | Quality delta | Cost delta | Security | Independent reproduction | Decision | Evidence | Next step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Rerank a short list using page history | Retrieval | Hybrid with recent user turns | [Page index][page] | 3,538 Doc2Dial replies in 74 page groups | 2,111 → 2,021 complete, −2.15 points by group | Mean package 658.4 → 648.1 tokens, second index | Public pooled pages, no access claims | Both runs matched all 17 methods | Reject | [Full comparison][pool] | Keep the current interface |
| Skip rendering history that cannot fit | Context | Main | [UTF-8 size check][utf] | 36 processes, 28 scripted controls | Identical checked turns | Peak traced heap −71% to −73%, short turns slower on CPU 4 | Scoped replay matched, [character count][count] missed a malformed tail | CPU 9 reproduced allocation savings and passed timings | Reject | [Both timing panels][history] | Keep validating all history |
| Resume scanning after each embedding batch | Storage | [#239][repair] | [Cursor][cursor] | 8,192 records, eight paired runs per operator | Rebuild and backfill digests matched | Rebuild elapsed −62% and −65%, idle +12% on CPU 9 | Five recovery checks matched | Both saw faster large runs, only CPU 9 vetoed | Reject | [Paired intervals][stage] | Keep existing scan |
| Pay for a cursor only after finding work | Storage | [#239][repair] | [Design only][plan] | 96 identical-code runs, then 65 originals plus 17 writes | Baseline failed the integrity check | No candidate timing | Warning persisted across repeated checks on one reader | Separate operator matched the append diagnostic on both revisions | Defer | [SQLite controls][late] | Leave the integrity check in place |

## Retained receipts

Maintainers can check the original aggregate numbers even if a branch disappears.
The [manifest](manifest.json) pins each copy to its source commit, path, byte count
and SHA-256. These eight files contain the scores already used for the decisions.

| Experiment | CPU 4 | CPU 9 |
| --- | --- | --- |
| Page ranking | [Pooled replies](pooled-4.json) | [Pooled replies](pooled-9.json) |
| Strict history | [Allocation and timing](history-4.json) | [Allocation and timing](history-9.json) |
| Batch cursor | [Rebuild and controls](stage-4.json) | [Rebuild and controls](stage-9.json) |
| Identical code | [No-work screen](idle-4.json) | [No-work screen](idle-9.json) |

From this directory, verify a clean LF checkout without network access.

```sh
python -I -B - <<'PY'
import hashlib, json, pathlib
rows = json.loads(pathlib.Path("manifest.json").read_bytes())
assert len(rows) == len({r["name"] for r in rows}) == 8
for row in rows:
    raw = pathlib.Path(row["name"]).read_bytes()
    assert len(raw) == row["bytes"] and hashlib.sha256(raw).hexdigest() == row["sha256"]
    json.loads(raw)
PY
```

Full replay still requires the linked drivers, raw samples and exact product revisions.
Keep the manifest's source branches and the linked candidate branches reachable until
their commits have another durable reference. A commit ID alone cannot keep a Git object
reachable. The article corpus and individual SQLite diagnostics are outside this archive.

## Why the larger numbers were insufficient

Retrieval and runtime engineers should check these comparisons before reusing the results.

- On [Doc2Dial][data], the page method beat current-turn lexical lookup by 187 complete
  replies. Against history-aware hybrid retrieval it gained 450 and lost 540. The paired
  95% interval was −4.61 to +0.11 points by page group. The target was +5 points.
  With at most three chunks in 3,600 JSON bytes, only 9 of 51 multi-chunk answers had
  all required evidence under the proposed rule. No model generated an answer.
- Peak Python allocation excludes native SQLite memory. Median peak process RSS rose
  on both CPUs. On CPU 4 both mean and p95 exceeded the 10% and 100 µs limits on empty
  and short histories. All six-block ranges crossed zero. The measurements do not
  establish the cause of the timing differences.
- Both clocks improved on every large maintenance pair. With no work, CPU 9 took
  10.93 ms more elapsed and 9.68 ms more process time, above both 10% and 5 ms.
  Both intervals included zero. The predeclared veto applied to each operator separately.

## Boundaries and integrity checks

Engineers integrating adapters should keep the experiments separate from the runtime.
The graph shows the dependency between each proposed change and its stopping condition.

```mermaid
flowchart LR
  Q[User turns and pinned pages] --> H[Handbook ranking]
  H --> P[Extra page index]
  P --> R[Reject on complete evidence]
  G[Scoped gate and history] --> C[Strict request packing]
  C --> U[Early UTF-8 bound]
  U --> T[Reject on short turns]
  S[Snapshot and staged vectors] --> B[Batch cursor]
  B --> I[Reject on idle control]
  I --> A[Identical-code screen]
  A --> L[Late append on baseline]
  L --> D[Defer after integrity warning]
```

| Capability | Status in this comparison | Acceptance boundary |
| --- | --- | --- |
| Keyword and optional vector retrieval | Implemented and exercised | Packages use one public document pool. No multi-user or provider comparison. |
| Strict context packing | Implemented and verified on synthetic turns | Check counts, stored turns, scope and restart. A malformed in-memory value also needs validation. |
| Restart after erasure | Proposed in [#239][repair] | The full reset schedule differs on main. Only the isolated late append diagnostic matched. |
| Stable integrity checks after another writer commits | Unresolved | SQLite reported an FTS5 error on the original reader. A successful later read does not clear it. |
| Additional index, early history bound and cursor | Experimental, rejected | No schema or API change. No deferred cursor was implemented. |
| Identity policy, private capture and execution | Out of scope | No external delivery, personal inputs, task execution or running service. |

The append test found 65 original and 17 new IDs in their expected projects and none
for an unrelated owner, including after reopen. The warning appeared without Morgan
in eight of 24 cases on each of SQLite 3.45.1, 3.49.1 and 3.54.0. The checks used WAL
and DELETE journals. Neither cause nor general integrity follows from those fixtures.

## Next priorities

Reviewers can track the next bounded studies here. Both test an observable result
against a caller workaround without adding a model, schema or background process.

1. [Historical team notes][time]. Compare exact recording times in one response with
   a second batched evidence call. Keep current reads and effective-time selection stable.
2. [Fact matching][forms]. Test canonically equivalent spellings against normalizing just
   the query, SQLite keyword search and exact label lookup. Preserve stored spellings.
3. [Later storage work][late]. Resolve the integrity signal before more cursor timings.
   A faster large rebuild alone cannot reopen either rejected candidate.

[main]: https://github.com/lazarevtill/Morgan/tree/d046439ec52519357627ae08ec51989b933b0056
[prior]: https://github.com/lazarevtill/Morgan/blob/b74deb4287281e05483ebe1662fe4ffe0830b70c/docs/measurements/2027-01-01-restage/wave.md
[page]: https://github.com/lazarevtill/Morgan/blob/5df4272b599b0c3753cb94f238fcf5671ba64079/docs/measurements/2027-01-01-pooled-handbook/rank.py.txt
[pool]: https://github.com/lazarevtill/Morgan/blob/e0ac7fcddbacb1fd6b622e520a61db0a5e2f9ce3/docs/measurements/2027-01-01-pooled-handbook/README.md
[data]: https://github.com/lazarevtill/Morgan/blob/e0ac7fcddbacb1fd6b622e520a61db0a5e2f9ce3/docs/measurements/2027-01-01-pooled-handbook/admission.md
[utf]: https://github.com/lazarevtill/Morgan/tree/de77b5c414b4ca11ab5e97e0304dd1eeb37c5034
[count]: https://github.com/lazarevtill/Morgan/tree/9419d7a7a61638651f58a2950afa085a4683499d
[history]: https://github.com/lazarevtill/Morgan/blob/b3c5068af1c760b0920e88e4aa462058356fbb83/docs/measurements/2027-01-01-history-wire/README.md
[repair]: https://github.com/lazarevtill/Morgan/pull/239
[cursor]: https://github.com/lazarevtill/Morgan/tree/6488b863c40ed1a881beae32a1a03f72cfbbd076
[stage]: https://github.com/lazarevtill/Morgan/blob/6240a63dc7f77ed663a49b2ccc0d9c46be781d74/docs/measurements/2027-01-01-stage-cost/README.md
[plan]: https://github.com/lazarevtill/Morgan/blob/a68eab9f4a8fe9ca1a39fde2aa701c81f1a61aa3/docs/measurements/2027-01-01-stage-restart/readiness.md
[late]: https://github.com/lazarevtill/Morgan/blob/a68eab9f4a8fe9ca1a39fde2aa701c81f1a61aa3/docs/measurements/2027-01-01-stage-restart/README.md
[time]: https://github.com/lazarevtill/Morgan/blob/6ce783d602e568d5d002f94f6243c96f01649841/docs/measurements/2027-01-01-team-time/protocol.md
[forms]: https://github.com/lazarevtill/Morgan/blob/6f0109639226be925bf8c9e7b735ca4d0c1f8dd7/docs/measurements/2027-01-01-fact-forms/protocol.md
