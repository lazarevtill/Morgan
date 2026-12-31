# Skipping absent terms in handbook search

Team-memory maintainers can use this report to check a change to the handbook BM25 loop.
The independent run measured **37.76% less elapsed time per paired block** for short
synthetic queries and **66.14% less** for long public queries. Every ranking and returned
citation matched. [The protocol](protocol.md) defines the decision before timing.

## Decision

Use this row to check the acceptance gates and the scope of the claim. Both panels and
the independent reproduction passed. This is a change to the cost of lexical search.

| Hypothesis | Owner | Baseline | Candidate | Dataset | Quality delta | Cost delta | Security | Independent reproduction | Decision | Evidence | Next step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| H, skip zero term counts | Team handbook | `7fba46a` | `59bf0bf` | 96 ArguAna and 64 short synthetic queries | Identical ranks, identifiers and payloads | 66.66% and 36.44% lower paired time | Space and decision checks passed | 66.14% and 37.76% lower | Accept for review | [Public](independent-h-dev.json), [synthetic](independent-h-holdout.json) | Recheck CI on the integrated head |

An absent term contributes zero to a document's BM25 score.
The [ranker](../../../morgan_brain/team_handbook.py) now reads each frequency once. It
omits the arithmetic for absent terms and keeps the existing sorted order, positive
term arithmetic, Python summation, tie breaking and identifier handling. No new index,
configuration or dependency is needed. See the
[BM25 derivation](https://doi.org/10.1561/1500000019) for the term-frequency factor.

## What changed in the measurements

Use these raw receipts to recompute the [runner's](../../../tests/benchmarks/handbook_cost.py)
decision. Each panel used eight paired blocks alternating which arm ran first, with
eight warmups per worker. There were 768 public and 512 synthetic timed calls per arm
in each run. All eight block comparisons favored the candidate in all four panels.
The interval resamples entire pairs 10,000 times with seed 301 on one host.

| Run | Median paired saving | 95% interval | Block ms | p50 ms | p95 ms | p99 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Public](h-dev.json) | 66.66% | 64.00–68.71% | 864.72 → 293.28 | 9.588 → 3.186 | 11.618 → 3.693 | 13.525 → 4.107 |
| [Synthetic](h-holdout.json) | 36.44% | 26.60–40.05% | 54.74 → 34.36 | 0.810 → 0.454 | 1.660 → 1.004 | 1.775 → 1.236 |
| [Independent public](independent-h-dev.json) | 66.14% | 64.51–69.37% | 866.25 → 290.65 | 9.619 → 3.154 | 11.408 → 3.693 | 12.488 → 4.276 |
| [Independent synthetic](independent-h-holdout.json) | 37.76% | 34.45–40.32% | 50.87 → 31.40 | 0.735 → 0.402 | 1.546 → 0.898 | 1.662 → 0.988 |

Block times and nearest-rank percentiles are medians across blocks, main then candidate.
Savings use the median of within-pair total reductions. The 10% guard compares median p95s
and, for common and unseen terms, the two medians of the eight-query group totals.

| Short queries | First run, ms per group | Independent run, ms per group | Independent change in time |
| --- | ---: | ---: | ---: |
| Sparse | 8.587 → 3.926 | 7.854 → 3.222 | −58.97% |
| Common | 6.396 → 6.325 | 5.628 → 5.778 | +2.66% |
| Unseen | 1.790 → 1.832 | 1.714 → 1.761 | +2.74% |
| Bare identifier | 6.781 → 5.282 | 6.209 → 4.911 | −20.90% |
| Mixed identifier | 13.331 → 7.856 | 12.352 → 7.178 | −41.89% |
| Repeated | 6.657 → 3.397 | 5.917 → 2.865 | −51.58% |
| Multilingual | 6.724 → 3.625 | 6.116 → 3.185 | −47.92% |
| Tied | 4.581 → 2.730 | 4.210 → 2.338 | −44.47% |

Two groups have little work to remove. A common term occurs in every section.
A completely unknown word already drops out before scoring. The first run also
took 2.31% longer for unseen words. Neither group supports a claim of a speedup.

## Workloads and limits

Readers comparing systems should keep the evidence budget and the scope of each panel
in view. The [previous public sample](../2026-12-team-handbook-public-arguana.md) selects
96 long debate queries from [ArguAna](https://aclanthology.org/P18-1023/) and puts
96 judged targets alongside 400 distractors. The 96 query documents are excluded.
The selector normalizes whitespace and clips queries and documents to 1,200 characters.
The [BEIR dataset card](https://huggingface.co/datasets/BeIR/arguana) labels the release
CC BY-SA 4.0. The archive and source passages stay outside Git.
The public fixture uses 496 synthetic paths in an in-memory index, exceeding the service's
256-file limit. This is a previously evaluated pool.

Both arms got 64/96 hits at 1, 81/96 at 3 and 91/96 at 10, with MRR@10 of 0.761384
and nDCG@10 of 0.806935. With one target per query, hit rate equals recall. The
[selector](../../../morgan_brain/eval/handbook_arguana.py) and rankings were unchanged.

The held-out synthetic workload used two spaces with 32 Markdown files and 1,024
sections each. Each search saw one space. Probes shared incident numbers across spaces.
The production splitter built the sections in memory. Synthetic digests stand in for
commits. The runner checks complete ranks, identifier counts, citations and responses
including misses. Separate tests exercise real Git inputs, access grants, hybrid fallback,
revocation and dated decisions using controlled local fixtures.

Only the complete lexical `HandbookIndex.search` call is timed. The configured team service
[requires a handbook embedding configuration](../../../morgan_brain/surfaces/team_models.py).
The benchmark uses the unprepared index with model calls forbidden. It excludes index
construction, notes, HTTP, embeddings and reranking. It does not establish faster service
responses, better answers or improvement over another BM25 implementation.

## Reproduce the comparison

Benchmark engineers can replay both panels with a clean checkout of this report and the
[development environment](../../../CONTRIBUTING.md). The host ran Ubuntu 24.04.4 WSL2,
Python 3.12.3 and pydantic 2.14.4 on CPU 9 of a Ryzen AI Max+ 395. Choose one available
CPU on another host and record it. Do not run timing jobs together.

Use the frozen runner from `29a92ff3ada9ef6fb633f982cede509c0720f67c`, checked by digest
below. Run it against two detached historical checkouts. The commands pin the candidate
to the exact revision recorded in the receipts. Use a clone containing the history of
[PR #180](https://github.com/lazarevtill/Morgan/pull/180). A shallow checkout may need
`git fetch origin refs/pull/180/head` and the base history. Verify the archive before
opening it. Stop before confirmation if development fails.

```bash
set -eu
base=7fba46a7cb65dfb284112edf94a7161494351449
run=tests/benchmarks/handbook_cost.py
measured=59bf0bfa7a61cb12404c314b7fa09ec507392684
package=a1454455cd1ba7dd3ec6386ad16d94eaa417ec6f
sha=a43d6ad43f6b7dd3a0bf3a06cdc664009a3b03f08eb98c578c60e10cff8f20c7
echo "$sha  $run" | sha256sum -c -
work=$(mktemp -d)
archive="$work/arguana.zip"
url=https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/arguana.zip
curl -fL --max-filesize 12000000 "$url" -o "$archive"
data=cfdf79adce27a401b3cd3ea267903134dbfab2c6afeb95d7fe5724a00bf7557b
echo "$data  $archive" | sha256sum -c -
git worktree add --detach "$work/main" "$base"
git worktree add --detach "$work/candidate" "$measured"
test "$(git -C "$work/candidate" rev-parse HEAD:morgan_brain)" = "$package"
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset -c 9 python -B "$run" --dev "$archive" "$work/main" "$work/candidate" > "$work/dev.json"
python -c 'import json,sys; sys.exit(not json.load(sys.stdin)["passed"])' < "$work/dev.json"
taskset -c 9 python -B "$run" --holdout "$work/main" "$work/candidate" > "$work/holdout.json"
python -c 'import json,sys; sys.exit(not json.load(sys.stdin)["passed"])' < "$work/holdout.json"
git worktree remove "$work/candidate"
git worktree remove "$work/main"
echo "$work"
```

## Integration checks

Maintainers can test the integrated code separately from the historical experiment.
[PR #179](https://github.com/lazarevtill/Morgan/pull/179) changed fact recall on main
at `6293b51420f7e36554d40e276e5dc9274c2d8455`. The integration commit
`5efa1edde798e0641658cab56e921b593eec8764` includes that change. Its handbook ranker,
benchmark script and all four receipts are byte-identical to the pre-integration versions.

Run these checks in the integrated checkout.

```bash
python -m pytest -q tests/unit/test_team_handbook_eval.py tests/unit/test_handbook_decisions.py \
  tests/unit/test_handbook_recovery.py tests/unit/eval/test_hindsight_style_retrieval.py \
  tests/integration/test_team_handbook.py \
  tests/integration/test_team_catalog.py::test_catalog_masks_ungranted_and_does_not_provision
```

These 65 checks passed alongside 109 memory and recovery checks. The separate optional
`tests/unit/test_handbook_full_corpus.py` suite skipped because NumPy was unavailable.
It also needs ONNX Runtime and tokenizers. No optional model or runtime was installed.
