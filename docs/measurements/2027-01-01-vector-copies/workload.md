# Storage cost of vector metadata

Storage maintainers can use this frozen comparison to decide how Morgan should encode
new vector metadata. Compact UTF-8 may save significant space for Cyrillic imports even
when the decoded payload stays identical. An empty payload measures how much more space
omitting both fields could save. No arm rewrites existing data.

## Arms and eligibility

Reviewers can distinguish a compatible encoding change from a changed read contract.
Use the same [driver](measure.py.txt) and three exact clean checkouts.

| Arm | New writes | Role |
| --- | --- | --- |
| A | [Main][main] writes the content and owner as JSON with ASCII escapes | Baseline |
| B | Empty object on gate writes and when staging missing metadata | Space ceiling |
| C | UTF-8 JSON with compact separators on both [upsert paths][vectors] | Candidate |

B changes the decoded value a direct vector index reader sees on gate-created rows.
Keep B as a control regardless of its size result. C must preserve arbitrary explicit
payloads, including strings requiring escaped surrogate handling, and leave SQL backfill
unchanged. Compare both arms to A. Only C may advance. A failed integrity, authorization,
recovery or compatibility check of C vetoes it independently of the performance results.

## Frozen inputs

Benchmark operators can regenerate every input locally to detect a changed workload.
The [generator](measure.py.txt) uses CPython 3.12.3 and the repository's deterministic
hash embedder at 1,024 dimensions. There is no inference, download, GPU or provider cost.

| Panel | Seed | Events | Source year |
| --- | ---: | --- | ---: |
| Development | 31763 | Depot logs | 2024 |
| Confirmation | 90631 | Library logs | 2025 |

In each panel, build three separate files in this order. Each uses its panel seed plus
the zero-based file index. Store user-stated events with fixed provenance and a fixed
ingestion clock through `MemoryGate`. Generate sentences with varying quantities until
the target length is reached or the next sentence would exceed 6,000 characters.

| File | Rows | Target characters per event | Language |
| --- | ---: | ---: | --- |
| notes | 128 | 80–220 | Alternating English and Russian |
| en | 512 | 1,000–6,000 | English |
| ru | 512 | 1,000–6,000 | Russian |

The two long files match the [import length limit][import]. This measures storage of
synthetic events with import provenance. It excludes export parsing, model canaries,
conversation history and existing archives. Repeated vocabulary affects FTS size. The
equal row counts do not estimate a typical language mix. Each file fits within one
1,024-vector chunk. Its fixed cost matters especially for short notes.

Each file has 32 deterministic queries, each combining a source identifier and the
first word of the first sentence. The generator varies source positions and alternates
language in the notes file. Use hybrid recall with top eight, no prefix and no floor.
The SHA-256 of `--manifest` including its final LF must be
`d97af5aea78fc6b7ab383d226839f454881453d515de6e9be1c4c815683417a4`.
It covers both panels' event and query hashes. Generating the manifest opens no database.

## Acceptance rule

Reviewers should check these gates on development before opening confirmation. Run the
full three-arm comparison on one CPU and repeat independently on another. Confirmation
uses the same controls only if C clears development. Require C to pass every gate on
each operator and each panel. Do not pool across files or operators to cancel a veto.

- Compare complete closed database bytes and verified `VACUUM INTO` snapshot bytes
  separately. For each metric, C must save at least 20% versus A in Russian and 10%
  across the sum of both long files. Neither metric may grow in any file. This keeps
  a script-specific win from hiding a small overall effect or an English regression.
  The control B's descriptive targets are 20% across long files versus A and 10%
  versus C with no file growth versus A.
- Check SQLite integrity, original contents and exact packed vectors. Require identical
  digests for every event read by ID, all ordered recall records including attribution
  and revision fields, the vector bytes in ID order and 16 raw vector IDs and scores
  per query. Inspect scores separately outside the timer in the same single scope.
  [Gate recall][gate] exposes the fused order. This exercise tests equality, with no
  claims about semantic relevance or general recall quality.
- For each file and arm, pair each process with A in its triplet. Measure complete
  store-loop elapsed time per event and within-process recall p95. A slowdown vetoes
  when the median paired relative increase exceeds 5% **and** the median signed
  increase exceeds 50 µs per write or 100 µs per p95 read for that metric. The
  absolute limits allow small timing jitter. A storage change should have little
  effect on the hot path. One failing file on either CPU is sufficient.
- Stop on unexpected errors, mismatch, nondeterministic file sizes within an arm,
  or resource exhaustion. Keep the failure. The scorer emits booleans for size
  and timing. A false value is a failed gate even with exit status zero.

Time 32 whole recalls per process including the first one. The ingestion timer includes
embedding and indexing. Neither timer includes setup or the separate storage audits.
Use nearest-rank percentiles. Report pooled p50, p95 and p99 over 192 calls per arm
and file as context. Report the range and median of six paired timing differences and
the median relative change. Tails can be noisy. There are only 32 distinct questions
per file. The repeated calls cannot support a general latency guarantee.

Record WAL length before the final truncating checkpoint separately from the closed
database. Require a successful checkpoint and no surviving sidecars after close. Also
record process peak RSS. As a separate allocation check, compare the Russian generator
at 1,023 and 1,025 rows. These are overlapping prefixes. Check equality and report
sizes around the chunk boundary without treating these runs as extra independent
evidence or applying timing targets to them.

## Reproduce one panel

Reproducers need Ubuntu WSL2 on x86-64 with the [development dependencies][deps].
The measured host uses an AMD Ryzen AI Max+ 395, Python 3.12.3, Pydantic 2.14.4,
SQLite 3.45.1 with 4,096-byte pages and sqlite-vec 0.1.9. Use private Linux temporary
storage. Allow 100 MiB of temporary data, 512 MiB peak process RSS, one CPU, three
minutes expected and six minutes maximum per primary panel. Run one arm at a time.

Set `A`, `B` and `C` to absolute checkout paths. Verify heads against the supplied
receipts before reproduction. Start at this report's repository root. Use Bash with
assertions enabled and LF source files. Each triplet is one of six permutations.
The second operator uses CPU 9 and reverses the complete order.

```bash
set -euo pipefail
umask 077
d=$PWD/docs/measurements/2027-01-01-vector-copies
work=$(mktemp -d)
export HOME=$work TMPDIR=$work XDG_CONFIG_HOME=$work MORGAN_DATA_DIR=$work/data
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
panel=dev
cpu=4
order=ACBBCACABBACCBAABC
if [ "$cpu" = 9 ]; then order=$(rev <<< "$order"); fi
study() (
  case "$1" in
    A) cd "$A" ;;
    B) cd "$B" ;;
    C) cd "$C" ;;
    *) exit 1 ;;
  esac
  shift
  export PYTHONPATH=$PWD
  taskset -c "$cpu" python -B -P "$d/measure.py.txt" "$@"
)
study A --manifest | sha256sum
file=$work/$panel-$cpu.jsonl
for ((i=0; i<18; i++)); do
  arm=${order:i:1}
  study "$arm" "$panel" "$arm"
done > "$file"
study A score "$panel" "$file" "$(git -C "$B" rev-parse HEAD)" "$(git -C "$C" rev-parse HEAD)"
```

For an allocation check, keep the same shell and run the following separately.

```bash
for n in 1023 1025; do
  for arm in A B C; do study "$arm" "$panel" "$arm" "$n"; done
done > "$work/boundary-$panel.jsonl"
```

[main]: https://github.com/lazarevtill/Morgan/tree/d046439ec52519357627ae08ec51989b933b0056
[vectors]: ../../../morgan_brain/memory/store/vectors.py
[gate]: ../../../morgan_brain/memory/gate.py
[import]: ../../../morgan_brain/app/chatgpt_import.py
[deps]: ../../../CONTRIBUTING.md
