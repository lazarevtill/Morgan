# Reproduce the recall comparisons

Use a fresh Linux checkout and trusted source revisions to rerun these offline panels.
The commands below give reviewers the same inputs and produce new local receipts.
Install the [development environment](../../../CONTRIBUTING.md) once, with Python 3.12.
The measured host used Ubuntu WSL2, Ryzen AI Max+ 395, Python 3.12.3, SQLite 3.45.1,
sqlite-vec 0.1.9, pydantic 2.14.4 and pytest 9.2.0. Use an available CPU in place of 4
on smaller machines. Timings vary. Do not run timing jobs together.

CPU pinning relies on the `taskset` commands below. The historical SciFact receipt records
language and SQLite versions but omits the full platform, affinity and runner digest.
The resource limits in the protocol were planned budgets. No continuous resource trace
establishes those limits as measured peaks. Run with assertions enabled. The SciFact
entry point now refuses optimized Python before reading any data.

## Prepare the two sources

Reviewers can replay an isolated candidate from the archived diff without trusting a branch
name. Start at the root of this report's checkout. The output directory must be new.
The script rejects a dirty package. Local reconstruction gives a different commit ID.
Verify the Git tree before committing in the disposable checkout.

```bash
set -eu
work=$(mktemp -d)
base=7fba46a7cb65dfb284112edf94a7161494351449
record=$PWD/docs/measurements/2026-12-31-recall-cost
run=$PWD/tests/benchmarks
git worktree add --detach "$work/main" "$base"
git worktree add --detach "$work/clock" "$base"
git -C "$work/clock" apply --index "$record/clock.diff"
test "$(git -C "$work/clock" write-tree)" = c2c75c8bff05e5764bbf3e1a86ba5f0f179edc8a
git -C "$work/clock" commit -qm "Replay B from the measured tree"
export PYTHONHASHSEED=0
PYTHONPATH=. python "$run/fts_query_quality.py" probes tests/memory_quality/probes.json "$work/probes.json"
taskset -c 4 python -B "$run/scoped_recall.py" "$work/main" "$work/clock" > "$work/b-synthetic.json"
```

The [probe receipt](probes.json) covers 46 labelled answerable probes out of 60 and 86
documents. The standalone FTS5 baseline got 0.4891 recall@10, 0.3222 nDCG@10 and 0.3061
MRR@20. This is the [existing compiler comparison](../2026-12-25-fts-query-quality.md).
It does not test model reasoning or unanswerable prompts. The synthetic harness's
`timing_gate` field evaluates A only. Apply the [protocol](protocol.md) to B.

## Public document retrieval

Use these commands to compare full keyword recall with standalone SQLite and empty results.
The [SciFact authors](https://github.com/allenai/scifact) provide the claims and evidence
annotations under CC BY 4.0 and the Semantic Scholar S2ORC abstracts under ODC-By 1.0.
See their [license](https://github.com/allenai/scifact/blob/master/LICENSE.md).
The [existing selector](../../../examples/scifact_recall.py) screens sensitive terms and
requires every annotated document to remain. Keep the downloaded text outside the repository.

```bash
url=https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz
curl -fL --max-filesize 15000000 "$url" -o "$work/data.tar.gz"
archive=11c621288d41ac144d29b13b0f8503b3820b7d6e8b1f6ff24dff335c196d76be
echo "$archive  $work/data.tar.gz" | sha256sum -c -
mkdir "$work/data"
for f in corpus claims_dev; do
  tar -xOzf "$work/data.tar.gz" "data/$f.jsonl" > "$work/data/$f.jsonl"
done
taskset -c 4 python -B "$run/scifact_recall_cost.py" "$work/main" "$work/clock" "$work/data" > "$work/b-first.json"
```

Each paired block starts a fresh process for each arm. Both processes also run standalone
FTS5. Use its main-side times for the reference. Each array of query times follows dataset
order. Compute percentiles by nearest rank within a block and take the median across blocks.
The benchmark checks every ranking digest and metric before emitting a receipt. Peak resident
memory covers both in-memory databases in that process. Neither storage size nor RSS measures
the cost of the eligibility operation alone.

## Project filter, procedural lookup and revision controls

Use this continuation to check the two project-filter receipts, both failed selection rounds
and the three-way lifecycle control. The secondary study changes only the split constants
and returns development statistics before the original held-out gate. It never evaluates
the new held-out fixture. The two origin patches are incremental.

```bash
git worktree add --detach "$work/project" "$base"
git -C "$work/project" apply --index "$record/project.diff"
test "$(git -C "$work/project" write-tree)" = e7fd38e695a1d8333b613ef885bd25c80ac10bb7
git -C "$work/project" commit -qm "Replay A"
taskset -c 4 python -B "$run/scoped_recall.py" "$work/main" "$work/project" > "$work/a-first.json"
PYTHONPATH=. python -B "$run/explicit_revision_control.py" > "$work/explicit.json"
sha256sum "$work/explicit.json"
git worktree add --detach "$work/origin" "$(git -C "$work/clock" rev-parse HEAD)"
git -C "$work/origin" apply --index "$record/origin.diff"
test "$(git -C "$work/origin" write-tree)" = 342427096950a202df713c1b6b769d169dc02671
git -C "$work/origin" commit -qm "Replay C1"
git worktree add --detach "$work/empty" "$(git -C "$work/origin" rev-parse HEAD)"
git -C "$work/empty" apply --index "$record/empty.diff"
test "$(git -C "$work/empty" write-tree)" = 17fc9f616e97a2f13c539af78f115c05db1b65ae
git -C "$work/empty" commit -qm "Replay C2"
git show 6fbb065b3708fefb4e7a8161c6d58310f2c8c547:tests/benchmarks/scoped_recall.py |
  sed -e 's/2048, 4, 131/2048, 4, 431/' -e 's/8192, 16, 881/8192, 8, 2213/' \
  -e 's/8192, 1, 881/8192, 1, 2213/' |
  sed -e '/^PAIRS =/i PANELS = {"dev": "dev"}' \
      -e '/^    held = stats/,/^    return {$/c\    return {' \
      -e '/"timing_gate": passed,/d' > "$work/development.py"
sha256sum "$work/development.py"
for candidate in origin empty; do
  for comparison in main clock origin; do
    if test "$candidate" = "$comparison"; then continue; fi
    taskset -c 4 python -B "$work/development.py" "$work/$comparison" "$work/$candidate" \
      > "$work/$candidate-vs-$comparison.json"
  done
done
```

Use the historical source for this gate-free development runner rather than the current
runner, whose acceptance checks have been corrected. The development runner's SHA-256 is
`dfb84055e25da7eb7deca251be107670dd8e0971e5f3e256e9cb69e3e7de4118`.
For each scope panel, percentiles in the JSON pool measured queries across blocks.
The p95 regression check uses the median of each arm's block p95s. Only whole paired
blocks enter the bootstrap. Each run checks complete ordered response digests after the
first reference result has passed an independent membership and cardinality oracle.

## Combined project and clock comparison

Use this last development test to check both components against the simpler alternatives.
Run the checked-in harness in the same directory as its scoped worker. The historical
receipt identifies the original runner's digest. The current runner includes inclusive
threshold corrections; report statistics and recorded decisions are unchanged. To recover
the historical runner bytes, use `1d9268a7c2193321940db11323027bd56305b14e` for
`recall_factorial.py` and `6fbb065b3708fefb4e7a8161c6d58310f2c8c547` for
`scoped_recall.py`. Do not attribute new timings to historical script hashes.

```bash
git worktree add --detach "$work/both" "$(git -C "$work/project" rev-parse HEAD)"
git -C "$work/both" apply --index "$record/combined.diff"
test "$(git -C "$work/both" write-tree)" = 835e940bf5486c9b1372d67c56b3f049bb012b27
git -C "$work/both" commit -qm "Replay E"
taskset -c 4 python -B "$run/recall_factorial.py" --dev \
  "$work/main" "$work/project" "$work/clock" "$work/both" > "$work/e-dev.json"
```

Development failed. The held-out stage was never run. Keep the recorded dev result
regardless of the speed observed on a new host. Clean up only these disposable worktrees
when finished. The receipts live outside them.

```bash
for tree in both empty origin project clock main; do
  git worktree remove "$work/$tree"
done
```
