# Replay the LUFY development screen

Engineers can verify the two [development receipts](README.md) with a local copy
of the pinned public release. This compares evidence retrieval only. The
[protocol](protocol.md) records the data license, grouping, labels and thresholds.
All runs used temporary in-memory databases with no embedding or chat model.

## Reproduce the ordered rankings

Use a Linux checkout containing the measured revision. The following Bash commands
require CPUs 4 and 9, Python 3.12.3, SQLite 3.45.1, sqlite-vec 0.1.9 and the project
dependencies in an isolated environment. Run from the evidence checkout at the
repository root. The download uses three public files, about 1.32 MB total. Keep the
temporary directory private and remove the local copy when finished. No participant
text or identifiers belong in a receipt.

The [runner][program] checks file sizes and SHA-256 digests before parsing any rows.
Each replay checks a fresh receipt against its original CPU's receipt. Comparisons
include the digest of every ordered list by method, the aggregate counts, the
participant-weighted metrics and the resampling results. Only the cost field varies.
Receipt checksums establish content identity. They do not authenticate a publisher.

```bash
set -euo pipefail
umask 077
work=$(mktemp -d)
echo "$work"
record="$PWD/docs/measurements/2027-01-01-conversation-turns"
rev=6c2809393b9f4318eea6bb9046418337a833d2cb
test "$(git rev-parse "$rev:morgan_brain")" = 5748509d27dc91e2bedda633afb2a0568148e0f2
git worktree add --detach -q "$work/src" "$rev"
script="$work/src/tests/benchmarks/conversation_turns.py"
test "$(sha256sum "$script" | cut -c1-64)" = \
  40417796ea29dd5e658e24ae8dd9aca78124d13f70be4f33b0303d71f56be224
source_url=https://huggingface.co/datasets/RuiSumida/LUFY/resolve
pin=1b3fcb1682eae1f034ecdce03e183ebd3f34d179
mkdir "$work/data"
for file in README.md turns.jsonl qa.jsonl; do
  curl -q -fsSL --proto '=https' --max-filesize 1250000 \
    "$source_url/$pin/$file" -o "$work/data/$file"
done
for cpu in 4 9; do
  (
    cd "$work/src"
    dir="$work/run-$cpu"
    mkdir "$dir"
    env -i PATH="$PATH" HOME="$dir" TMPDIR="$dir" LANG=C.UTF-8 PYTHONPATH="$PWD" \
      PYTHONHASHSEED=0 PYTHONNOUSERSITE=1 MORGAN_DATA_DIR="$dir/data" \
      XDG_CONFIG_HOME="$dir/config" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
      OPENBLAS_NUM_THREADS=1 timeout 600 taskset -c "$cpu" python -B \
      -m tests.benchmarks.conversation_turns --dev "$work/data" > "$dir/new.json"
    python -I -B - "$dir/new.json" "$record/dev-$cpu.json" <<'PY'
import hashlib, json, sys
from pathlib import Path

def quality(path):
    row = json.loads(Path(path).read_bytes())
    expected = row.pop("receipt_sha256")
    data = json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    assert hashlib.sha256(data.encode()).hexdigest() == expected
    del row["cost"]
    return row

assert quality(sys.argv[1]) == quality(sys.argv[2])
print("All rankings, counts and statistical comparisons reproduced.")
PY
  )
done
git worktree remove "$work/src"
```

## Interpret the gate

Reviewers can use this check to distinguish a repeat of the development result from
testing a new cohort. The [synthetic tests][tests] cover participant isolation, time
cutoffs, score ties, budgets, participant resampling and refusal of invalid receipts.
The comparison uses the same fixed import clock for every turn. Conversation numbers
supply availability. Original role attribution follows [Morgan's importer][import].
Assistant turns are inferred. A user-role turn alone establishes no owner statement.

The confirmation command accepts only a passing development receipt with the same
pinned environment, CPU and driver. Both development runs failed. Do not use the
unopened participant rankings to select a new weight or promote a control.

[program]: https://github.com/lazarevtill/Morgan/blob/6c2809393b9f4318eea6bb9046418337a833d2cb/tests/benchmarks/conversation_turns.py
[tests]: ../../../tests/unit/test_conversation_turns.py
[import]: ../../../morgan_brain/app/chatgpt_import.py
