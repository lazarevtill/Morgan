# Recording times, canonical spellings and a 53-PR replay

Maintainers can review two changes against [the same base][a] and check their
interaction with the open branches. Both cleared the gates for review. Neither
requires a model, schema change or new permission. The branches remain separate.

## Decisions

Reviewers can compare the two confirmation panels below. The [manifest](manifest.json)
pins the original paths, commits, lengths and SHA-256 digests for ten local copies.
Use the linked studies for the frozen inputs, commands, per-arm outputs and exclusions.

| Hypothesis | Owner | Baseline | Candidate | Dataset | Quality delta | Cost delta | Security | Independent reproduction | Decision | Evidence | Next step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Expose recording time on every historical note | Team service | [A](time-confirm-a.json) | [#242][time] | 26 synthetic events, 20 queries | Exact timestamps 3 to 66 of 66, late writes 2 to 30 of 30 | +3,052 response bytes vs A, 19 fewer reads vs A plus evidence | Eight denials per arm | AABB and BAAB matched | Accept for review | [B](time-confirm-b.json), [study][t] | Verify readers with old data |
| Normalize both sides before matching facts | Memory core | [A][a] | [#243][form] | CLDR 47, 133 names in both directions | First hits 133 to 264 of 266, +49.25 points | One NFC pass per input | 32 probes per arm and reopen | AB and BA matched | Accept for review | [Scores](form-confirm-score.json), [study][u] | Check mixed facts and episodes |

In development, exact times rose from [4](time-dev-a.json) to [58](time-dev-b.json)
of 58 at an extra 2,429 bytes. First hits rose from [56 to 290](form-dev-score.json)
of 290. On confirmation the 95% paired bootstrap interval for the spelling gain was
40.38 to 58.40 points, resampling 95 territory codes with their forms.
Development and confirmation can share codes. Historical hits repeat across cutoffs.
Independent operators used separate processes on the same host and shared the drivers.

## What changes

Integrators can use this map to locate both changes. Each branch changes one
read path. Dotted links show how the branches enter the verification tree.

```mermaid
flowchart LR
    G[Space grant] --> R[Scoped historical recall]
    R --> T[Include recording time]
    Q[Query and visible facts] --> F[NFC before word matching]
    F --> K[Shared recall budget]
    T -.-> V[Combined tests]
    K -.-> V
    P[Other 51 heads] -.-> V
```

| Capability | Status and boundary |
| --- | --- |
| Historical projection | Verified on [#242][time]. The cutoff selects effective time. A later recording is visible. Omitted and null cutoffs retain current behavior. |
| Fact matching | Verified on [#243][form]. Stored text, evidence, author and distinct subject keys survive. An additional match can displace an episode at one slot. A fragment in a decomposed compound can disappear. |
| Legacy timestamps and MCP | Experimental coverage with a stub gate and a stub SDK. End-to-end legacy upgrades remain unverified. |
| Knowledge-time reconstruction | Proposed separately. A validity cutoff alone cannot reconstruct earlier knowledge. |
| Disclosure decisions and orchestration | Outside both changes. The caller selects what to request and where to send it. |

## Safety and simpler alternatives

Operators can inspect the controls below before relying on these results. Neither study
measures deletion of copies already delivered, family policy, graph search, answer quality
or real traffic. The trials used isolated SQLite stores and no inference.

| Boundary | Evidence | Limit |
| --- | --- | --- |
| Team and project membership | [A](time-controls-a.json) and [B](time-controls-b.json) denied recall and evidence to a revoked reader and an outsider after reload and restart. | In-process HTTP with keyword search. |
| Source lineage and scope | [A](form-controls-a.json) and [B](form-controls-b.json) checked two users and projects, hidden support, wrong-author refusal, competing revisions, resolution, integrity and reopening. | A matching spelling grants no new write authority. |

One extra batched evidence read per nonempty response exposed every timestamp in
39 requests and 65,843 response bytes. B used 20 requests and 23,973 bytes for the
timestamp task. A separate read supplies richer evidence and can see a later snapshot.
Showing only late arrivals would expose 31 of 66 recording times.

A caller composing only the query still missed 66 first hits among the 133 names
stored in decomposed form. Across all 354 eligible confirmation names, B ranked 349
first and recovered all at eight. Both SQLite FTS5 BM25 and a specialist exact lookup
ranked all 354 first. These queries supply the full name. They establish no general
advantage over simpler retrieval.

## Integration results

Release reviewers can inspect [the 53 pinned heads](combined.json) and
[the verification commit][combined]. Ascending and descending orders produced
`f7ef1070ed5ecd2acaa018f97c359d15699776f7` after one conflict each.
[#204][group] and [#243][form] add different imports below `import re`.
Preserve `import unicodedata` followed by `from collections.abc import Callable`.
The [two-branch check][pair] also records two initial local fact-budget failures.
Neither failure recurred across 576 checks. Their cause remains open.

- The [combined suite][run] passed 3,217 tests and 10 subtests with seven skips
  and two warnings. The separate jobs passed [2,930][tj] and [2,931][uj] tests.
- Four local groups passed 986 tests and 10 subtests in 162.39 seconds total.
  Ruff, formatting, mypy and Bandit passed. The groups are listed in `combined.json`.
- Eleven earlier receipts matched byte for byte and two restaging panels matched
  except for the commit. The six new development, confirmation and control outputs
  matched apart from the commit and, for spelling, the changed extractor digest.
  The combined output digests are under `local.additional_outputs`.

## Replay

Independent reviewers can verify the ten files and both merge orders from an LF
checkout containing the full histories. The [script](replay.py.txt) writes Git
objects using a temporary index. It moves no branch. Use a disposable clone with
the verification branch fetched and assertions enabled.

```bash
set -eu
git fetch origin checks/combined-f7ef1070
d=docs/measurements/2027-01-02-recording-and-spelling
python -B -I "$d/replay.py.txt"
```

For the full suite, use a fresh checkout of [the combined revision][combined] with
the [test workflow][test] environment. Run `pytest -q --tb=short`. Local checks used
Python 3.12.3 on WSL, one Ryzen AI Max+ 395 CPU, SQLite 3.45.1 and sqlite-vec 0.1.9.
Follow the [team][t] and [name][u] replay instructions with their frozen drivers,
setting `PYTHONPATH` to that checkout and using its full SHA for B. Use private
scratch space. The name driver verifies the 12 CLDR files and license first.
Compare raw outputs to the six hashes before excluding revision-specific fields.

## Next decisions

Reviewers should prioritize unresolved correctness work over another ranking change.

1. Resolve the [SQLite integrity warning][prior] before adopting any rebuild shortcut.
2. Check legacy service clients and mixed evidence budgets on independent workloads.
3. Revisit general ranking only if it beats a matched keyword control on held-out
   queries that omit the full name.

[a]: https://github.com/lazarevtill/Morgan/commit/d046439ec52519357627ae08ec51989b933b0056
[t]: https://github.com/lazarevtill/Morgan/blob/9f57209ed4667abce996164120d35c98f47e8142/docs/measurements/2027-01-01-team-time/README.md
[u]: https://github.com/lazarevtill/Morgan/blob/9e41bf1ee85874aa67c1fbf46482360c5dc7eb24/docs/measurements/2027-01-01-fact-forms/README.md
[prior]: https://github.com/lazarevtill/Morgan/blob/02025cab7e6cd9ae86e9b74787b6e83e5c1eb25f/docs/measurements/2027-01-01-evidence-tradeoffs/README.md
[pair]: https://github.com/lazarevtill/Morgan/blob/9e41bf1ee85874aa67c1fbf46482360c5dc7eb24/docs/measurements/2027-01-01-fact-forms/compatibility.md
[time]: https://github.com/lazarevtill/Morgan/pull/242
[form]: https://github.com/lazarevtill/Morgan/pull/243
[group]: https://github.com/lazarevtill/Morgan/pull/204
[tj]: https://github.com/lazarevtill/Morgan/actions/runs/53214338449/job/164790188834
[uj]: https://github.com/lazarevtill/Morgan/actions/runs/53215527850/job/164793946367
[combined]: https://github.com/lazarevtill/Morgan/commit/7314f82dc54b59d0a924f1fffd6fb2dbe26cb17f
[run]: https://github.com/lazarevtill/Morgan/actions/runs/53214954743/job/164792158088
[test]: https://github.com/lazarevtill/Morgan/blob/7314f82dc54b59d0a924f1fffd6fb2dbe26cb17f/.github/workflows/test.yml
