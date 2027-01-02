# Team roster costs, correction delivery and dated evidence

Maintainers can use this report to decide which reader to adopt and which shortcuts
to reject. The only runtime change recommended for review is [#245][pr]. It reduces
the temporary Python allocation peak of ordinary roster changes. For known browser
keys the simpler indexed SQL reader recovered every required pair.

## Decisions

Reviewers can inspect the [19 original receipts](manifest.json) in this directory.
Each entry gives a source branch, pinned commit, path, byte length and SHA-256.
The linked studies include the frozen drivers, budgets, controls and exclusions.
All studies used [the same main revision][base]. None used a live model.

| Hypothesis | Owner | Baseline | Candidate | Dataset | Quality delta | Cost delta | Security | Independent reproduction | Decision | Evidence | Next step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Skip unchanged handbook builds | Team service | Build then retain | [Reuse][reuse] | 2,048 sections | Identical rankings | +512 peak bytes despite 2,048 fewer tokenizations | 18 cases matched | Six dev pairs | Reject | [Scores](reuse-primary-dev-score.json), [repeat](reuse-replica-dev-score.json) | Isolate the earlier roster read |
| Bound each roster read | Team service | One 16 MiB request plus a byte | [#245][pr] | 40 and 1,280 agents | Grants and refusals matched | Peak traced bytes down 99.23% and 86.83% | 25 controls matched | Six pairs per panel | Accept for review | [Scores](roster-primary-confirm-score.json), [repeat](roster-replica-confirm-score.json) | Measure resident memory on an authorized deployment |
| Reserve a slot or fall back to a correction | Consolidation | Latest 50 eligible sources, uncited first | Two offline ID rules | 24 synthetic dev cases | Reserve loses ordinary evidence | Fallback needs 51 inputs in ten cases | Budget veto | Two runs each on CPUs 3 and 8 | Reject both | [Receipt](correction-dev.json), [study][correction] | Keep 50 and 30 limits separate |
| Use release titles for two dated lookups | Benchmark | 30 groups per panel | Node.js notices | 79 eligible titles | Only 27 and 26 groups | No ranking | Public files only | Admission digest matched | Defer | [Screen](node-screen.json), [rules][node] | Retain the split |
| Recover both observations from known keys | Retrieval | Indexed SQL | Morgan keyword recall with cutoffs | 799 MDN pairs | 628 versus 799, tied dated FTS | SQL faster on both CPUs | Scope and parent checks passed | All IDs and scores matched | Prefer SQL | [Primary](browser-primary-confirm.json), [repeat](browser-replica-confirm.json) | Test exact event IDs separately |

## What the roster change preserves

Service operators can use the [full allocation study][roster] to check access and
failure behavior. The two experiments change different stages in this path.

```mermaid
flowchart LR
    A[Read bounded file] --> B[Validate roster and grants]
    B --> C[Read and verify handbook sources]
    C --> D[Build indexes]
    D --> E[Retain matching live indexes]
    E --> F[Publish validated service]
    R[Check revocations independently] --> A
```

| Capability | Status and evidence | Limit |
| --- | --- | --- |
| Bounded configuration input | Verified on [#245][pr]. [Main](roster-controls-main.json) and [candidate](roster-controls-candidate.json) matched on 21 file cases and four reloads. | The 16 MiB ceiling is unchanged. Refusing an extra byte cost 3.14% more traced memory. |
| Service access | Verified on synthetic principals, project grants, inherited access, revocation and invalid reloads. | These controls exercise space grants. They do not establish per-note authorization. |
| Index reuse before construction | Experimental and rejected. [18 lifecycle checks](reuse-controls-candidate.json) covered changed pins, invalid decisions and pending simulated embeddings. | No live model or latency measurement. |
| Lookup by imported observation ID | Proposed for a separate study. | The published browser queries omit the filename used to derive the IDs. |
| Choosing whom to share with | Outside Morgan. | The caller remains responsible for disclosure and any copies already delivered. |

With 8 or 12 MiB of additional virtual address space, [main](roster-address-a.json)
could not load either ordinary development roster. The [reader](roster-address-b.json)
loaded both. These are Linux process limits. The [resident memory investigation][rss]
found that the large development difference reversed across operators. The service
has no demonstrated reduction in resident memory. The [handbook replay][diag] kept
all index work and saved 55.70% on grant changes in the exposed development panel.

## Where evidence went missing

Retrieval and consolidation maintainers can use these checks to distinguish
source selection, ranking and delivery. Each comparison has its own budget.

1. The [consolidation study][correction] showed the correction behind 49 newer
   redundant sources and missed it at 50, 51, 96 and 192. The six initial prompts
   cost 19,845 serialized bytes. Repeating the call did not change the selection.
   The two alternatives are offline predictions. Neither went to confirmation.
2. The [Node.js screen][node] stopped before ranking. Its confirmation panel lacked
   unchanged examples. We left it intact. The separate [MDN screen](browser-screen.json)
   admitted 1,552 of 2,535 candidate keys from two CC0 releases.
3. In the [MDN study][browser] the caller knows the interface, member path
   and browser.
   The two cutoffs identify documentation releases. On confirmation Morgan ranked
   the correct pair for 59 of 90 changed and 569 of 658 unchanged keys. Its 275
   wrong-key returns include all 51 required earlier abstentions. Its equally
   weighted score across 76 groups trailed exact SQL by 18.83 percentage points
   (95% paired bootstrap interval −23.59 to −14.29). Undated FTS repeats its
   answer at both cutoffs, so it cannot supply two distinct citations.

These are public records with synthetic queries or entirely synthetic controls.
They do not establish factual answer quality, live inference costs, user traffic
rates or a general advantage over RAG or competing memory systems.

## Verification on 55 open revisions

Release reviewers can check every input in [combined.json](combined.json).
Both merge orders produced tree `f1331f01c3e6b821e491451d02cdf9c7ce4a91a6`.
The same [two imports][conflict] required resolution in either order. The latest
two revisions added the [previous report][prior] and the roster reader. The
[combined commit][combined] is for tests only.

- [GitHub Actions][job] passed 3,218 tests and 10 subtests with seven skips and
  two warnings. The [roster job][rosterjob] passed 2,930 tests and 10 subtests
  with seven skips and two warnings.
- Locally, Ruff, formatting, mypy and Bandit passed. On Python 3.12.3, 426 team
  and fact tests plus 10 subtests passed. The exact selection is in the receipt.
- The two roster panels and both sets of reload controls matched on behavior.
  Six previous timestamp and spelling outputs matched apart from revision and,
  for spelling, the extractor digest. Raw combined hashes identify the runs.
  CPU, traced peaks and RSS can vary on replay.

## Replay and next decisions

Independent engineers can verify the local receipt hashes and the ordered parent
commits using an LF checkout of this report and full Git history. Use a disposable
clone. Each study above supplies its own clean-checkout commands. The [verifier](verify.py.txt)
checks archival consistency. Rerun the drivers to verify the measured effects.

```bash
set -eu
git fetch origin checks/combined-f1331f01
python -B -I docs/measurements/2027-01-02-rosters-corrections-and-dates/verify.py.txt
```

1. Keep the earlier [SQLite integrity warning][sqlite] visible before any further
   rebuild experiment.
2. Evaluate a caller-known event ID on new records without supplying answer data.
   Prefer indexed SQL for the closed lookup when it already meets the need.
3. Revisit correction delivery only with an explicit budget for selection and
   evidence of what ordinary material would be lost.

[base]: https://github.com/lazarevtill/Morgan/commit/d046439ec52519357627ae08ec51989b933b0056
[pr]: https://github.com/lazarevtill/Morgan/pull/245
[roster]: https://github.com/lazarevtill/Morgan/blob/99a7d97e53c6232d1a79f30f9efe4f93911821de/docs/measurements/2027-01-02-roster-input/README.md
[reuse]: https://github.com/lazarevtill/Morgan/blob/6b47c858b63dee784c13b626f96b57cf099d7bc5/docs/measurements/2027-01-02-handbook-reload/README.md
[rss]: https://github.com/lazarevtill/Morgan/blob/99a7d97e53c6232d1a79f30f9efe4f93911821de/docs/measurements/2027-01-02-roster-input/rss.md
[diag]: https://github.com/lazarevtill/Morgan/blob/99a7d97e53c6232d1a79f30f9efe4f93911821de/docs/measurements/2027-01-02-roster-input/handbooks.md
[correction]: https://github.com/lazarevtill/Morgan/blob/abcd068bc0c2d448a543d3981d022559bcb38641/docs/measurements/2027-01-02-correction-delivery/README.md
[node]: https://github.com/lazarevtill/Morgan/blob/3cdea98868e78a9e2e5512c2958219e2911095bd/docs/measurements/2027-01-02-deprecation-handoff/admission.md
[browser]: https://github.com/lazarevtill/Morgan/blob/64cd5f77445dc07241a12a63b3c69b90202a2487/docs/measurements/2027-01-02-browser-observations/README.md
[combined]: https://github.com/lazarevtill/Morgan/commit/111b3ceb663f869cf3eb1da47f38cce75ff1b4c7
[conflict]: https://github.com/lazarevtill/Morgan/blob/9e41bf1ee85874aa67c1fbf46482360c5dc7eb24/docs/measurements/2027-01-01-fact-forms/compatibility.md
[prior]: https://github.com/lazarevtill/Morgan/blob/4fce4be9443b44768d840494d00fd4894b643aa6/docs/measurements/2027-01-02-recording-and-spelling/README.md
[sqlite]: https://github.com/lazarevtill/Morgan/blob/02025cab7e6cd9ae86e9b74787b6e83e5c1eb25f/docs/measurements/2027-01-01-evidence-tradeoffs/README.md
[job]: https://github.com/lazarevtill/Morgan/actions/runs/53219396612/job/164806188183
[rosterjob]: https://github.com/lazarevtill/Morgan/actions/runs/53219239217/job/164805689966
