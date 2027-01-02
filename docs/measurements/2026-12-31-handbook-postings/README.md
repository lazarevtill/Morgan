# Fast handbook lookup and the cost of storing terms

Team service maintainers should keep the current lexical scan. The
[first comparison](first.md) found an index that saved time but more than doubled
retained Python memory on a catalogue of distinct terms. The smaller index below
passed the allocation checks. It saved 14.39% in development and 15.64% in a separate
run, short of the required 20%. Neither run unlocked the new confirmation panel.

## Decision and design

Reviewers can trace the original [service gates](protocol.md), the
[allocation check](vocabulary.md) and the [follow-up design](compact.md).
A is main. B skips known misses and unnecessary identifier work. C stored a dictionary
per term. D kept the original section counters and stored each term's positions as a
single integer until a second section used it. Both indexed variants scored sections
matching at least one term. The worst case still visits every section.

| Hypothesis | Owner | Baseline | Candidate | Dataset | Quality delta | Cost delta | Security | Independent reproduction | Decision | Evidence | Next step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| J-D, reduce memory per unique term and keep the service gain | Handbook | A and B | D `50fd0ad` | Two synthetic Git handbooks, four vocabulary panels | Exact ranks and citations | 14.39% saved vs A, beat B in 9/12 | Scope, revision and revocation controls passed | 15.64% saved vs A, beat B in 9/12 | Reject | [Run](jd-dev.json), [repeat](independent-jd-dev.json) | Keep main, leave seed 15427 unused |

```mermaid
flowchart LR
    A[Main scan] --> B[Skip empty work]
    A --> C[Store counts by term]
    B --> X[Insufficient service saving]
    C --> Y[Allocation limit exceeded]
    Y --> D[Retain section counters and index positions]
    D --> M[Allocation checks passed]
    M --> T[Development time target missed]
    T --> R[Keep original scan]
```

## Whole request time

Read the savings as the median of 12 paired reductions in total time for 64 authenticated
requests on 2,048 sections. Each run also timed 64 requests per worker on 128 sections,
giving 1,536 requests per arm. There were eight warmups per space. Both runs used the same
development inputs. Intervals resample whole rounds 10,000 times on a single host.
The two CPUs had different baseline times. Do not pool their requests.

| CPU | D vs A, 95% interval | Wins | D vs B, 95% interval | Wins |
| --- | ---: | ---: | ---: | ---: |
| 4 | 14.39% [7.34, 26.17] | 10/12 | 14.45% [−2.23, 33.75] | 9/12 |
| 9 | 15.64% [4.46, 30.01] | 10/12 | 11.20% [0.72, 18.25] | 9/12 |

The table gives median block statistics in milliseconds and peak resident memory in
MiB. The last column includes configuration reload. One shot builds the lexical index
and ranks the first sparse query. The sensitivity column drops long queries and the
unseen class. It includes identifier lookups. D passed all cost guards. B exceeded the first
run's p95 limit. Individual request times remain in the receipts in canonical query order.

| CPU | Arm | Large total | p50 | p95 | p99 | Sensitivity | Small total | Startup | Cold | One shot | Reload peak |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | A | 362.30 | 4.69 | 11.59 | 15.65 | 239.02 | 195.75 | 480.49 | 529.88 | 92.68 | 85.62 |
| 4 | B | 374.35 | 4.86 | 12.81 | 17.15 | 245.82 | 199.49 | 484.48 | 531.22 | 86.64 | 85.63 |
| 4 | D | 316.25 | 3.84 | 12.38 | 16.31 | 218.34 | 201.34 | 441.78 | 489.72 | 69.28 | 86.35 |
| 9 | A | 704.16 | 9.04 | 23.14 | 29.41 | 471.23 | 373.33 | 706.08 | 787.92 | 149.08 | 85.62 |
| 9 | B | 654.03 | 8.14 | 21.38 | 31.76 | 435.72 | 382.31 | 700.85 | 769.01 | 158.58 | 85.63 |
| 9 | D | 534.56 | 7.27 | 19.82 | 29.02 | 369.82 | 369.61 | 674.48 | 747.99 | 100.40 | 86.31 |

Dividing CPU 9's two median totals would suggest a 24.09% reduction. That calculation
discards the pairing. It cannot replace the frozen 15.64% statistic. The synthetic query
mix, warm service, mocked embedder timeout and local transport limit the claim.
No reader, answer, network latency or production throughput was measured.

## Index allocations and correctness

Operators can compare memory used by the lexical structures alone with the service RSS
above. Each row measures 2,048 sections of 48 terms. The
[first](jd-vocabulary.json) and [independent](independent-jd-vocabulary.json) measurements
agree to the precision shown. Values give MiB with one index live, then with both live.
Peak measures construction. Only retained bytes govern the vocabulary limit.

| Term pattern | A retained | D retained | A peak | D peak |
| --- | ---: | ---: | ---: | ---: |
| All shared | 8.70 / 17.38 | 9.19 / 18.37 | 8.72 / 17.41 | 9.21 / 18.39 |
| Half unique | 11.65 / 23.30 | 10.60 / 21.20 | 14.30 / 25.94 | 11.48 / 22.08 |
| All unique | 14.61 / 29.21 | 12.02 / 24.03 | 19.88 / 34.48 | 13.86 / 25.87 |
| Adjacent pairs | 11.65 / 23.30 | 13.56 / 27.12 | 14.30 / 25.94 | 14.11 / 27.66 |

For adjacent pairs, two indexes retained 16.4% more than A. The increase of 3.82 MiB
stayed below the 8 MiB floor. The [guard](guard.py) produced the same 30 observations
on all four trees, including a floating-point tie, duplicate identifiers, semantic-only
hits, reranking, timeout, overlapping grants and removal of an inherited read grant.
The service runner checked Git citations, ordered lexical hits, identifiers and
entire responses before accepting timings. These fixtures cannot establish every
deployment's authorization behavior.

## Reproduce the comparisons

Benchmark engineers should start from a Linux checkout containing this report with the
[development dependencies](../../../CONTRIBUTING.md) installed. Use the recorded Python
and package versions in the receipts. Rebuild each rejected arm from its patch. The
script checks the original Git tree before committing locally. Commit IDs can differ
because replay metadata differs. The experiments do not modify a Morgan deployment.

| Arm | Source commit | Patch | Reconstructed tree |
| --- | --- | --- | --- |
| A | `f2d8857d41928d60f456461b61afdf7f076c91cc` | None | Main at study start |
| B | `0976332cd2077b3ccb791dee844182174689d9bb` | [Guards](guards.diff) | `04040aaaeb21cb5da9163df1a9f7728396717d9e` |
| C | `9827e9b11ef6b7b0f29c12a689c2df8fa350d12a` | [Counts](counts.diff) | `bc73a3edab347aeef5246243a4247000e563174d` |
| D | `50fd0adf995c1f6142f110a6d5efec17ca44beda` | [Positions](compact.diff) | `fc5f6817d6aa08746e2a4fff2eb9c01711d88ed6` |

```bash
set -eu
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
record=$PWD/docs/measurements/2026-12-31-handbook-postings
work=$(mktemp -d)
export TMPDIR=$work
cpu=4
git worktree add --detach "$work/A" f2d8857d41928d60f456461b61afdf7f076c91cc
rebuild() {
  git worktree add --detach "$work/$1" "$2"
  git -C "$work/$1" apply --index "$record/$3.diff"
  test "$(git -C "$work/$1" write-tree)" = "$4"
  git -C "$work/$1" -c user.name=Replay -c user.email=replay@example.test commit -qm "Replay $1"
}
rebuild B 8a90f6e105ab05aead33fabf80835200f7759047 guards 04040aaaeb21cb5da9163df1a9f7728396717d9e
rebuild C 8a90f6e105ab05aead33fabf80835200f7759047 counts bc73a3edab347aeef5246243a4247000e563174d
rebuild D 2edd3b14f1864d2f07171972aeff3fe55d79adb6 compact fc5f6817d6aa08746e2a4fff2eb9c01711d88ed6
for arm in A B C D; do
  (cd "$work/$arm" && PYTHONPATH=$PWD python -B "$record/guard.py")
done
git worktree add --detach "$work/original" d7929ec0dc906f2a7b20e74a020ad75dd56ff876
git worktree add --detach "$work/followup" 81d84f025babfbdfe5ccfecec48b812b60660b56
git worktree add --detach "$work/trace" dabaf208cf3815cbcb446c2745abd7e2131ed3ea
git worktree add --detach "$work/retrace" af330667711885a0af93840e932935b1a98fca36
trace() {
  script=$work/$1/docs/measurements/2026-12-31-handbook-postings/vocabulary.py
  arm=$2
  shift 2
  for panel do
    (cd "$work/$arm" && PYTHONPATH=$PWD taskset -c "$cpu" python -B "$script" "$panel")
  done
}
for arm in A C; do trace trace "$arm" 0 24 48 > "$work/$arm-first.jsonl"; done
for arm in A D; do trace retrace "$arm" 0 24 48 paired > "$work/$arm-next.jsonl"; done
measure() {
  script=$work/$1/tests/benchmarks/handbook_postings.py
  arm=$2
  shift 2
  taskset -c "$cpu" python -B "$script" "$@" --heads "$(git -C "$work/B" rev-parse HEAD)" \
    "$(git -C "$work/$arm" rev-parse HEAD)" "$work/A" "$work/B" "$work/$arm"
}
measure original C --dev > "$work/j-dev.json"
if python -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["score"]["passed"])' "$work/j-dev.json"; then
  measure original C --holdout "$work/j-dev.json" > "$work/j-held.json"
fi
measure followup D --dev > "$work/jd-dev.json"
for path in A B C D original followup trace retrace; do git worktree remove "$work/$path"; done
echo "$work"
```

Run the same sequence separately on CPU 9 for replication. The output directory keeps
only synthetic observations after cleanup. Do not run the new confirmation split.
