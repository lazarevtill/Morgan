# Reproduce the fact scorer decision

Performance engineers can use these Bash blocks in order from the root of a full clone
containing this report. They rebuild the exact package and test trees, including the
rejected alternative. Each reconstructed commit has a new ID. The drivers verify clean
detached commits and record code hashes. [The protocol](protocol.md) defines the gates.

The driver and patch snapshot is pinned at
`d2ece280a77ab004e94837b4218c1e509a740e14`.
Use a disposable Linux environment with the project's development dependencies, CPython
3.12.3, SQLite 3.45.1, sqlite-vec 0.1.9, git, curl, taskset and CPUs 4 and 9 available.
The collision driver checks both CPU numbers. Keep Python assertions enabled. Use an
empty home and no Morgan settings or provider credentials. Only downloading the pinned
data or fetching missing Git objects requires a network. The original runs took around
15 minutes in series on one Ryzen AI Max+ 395. Other environments can yield different
timings, winners and control tails.

## Rebuild the four scorers

Reviewers can verify the Git tree IDs before any scoring. The [direct patch](direct.diff)
shares C's comparison test. D adds a reuse test and early termination to C.

```bash
set -euo pipefail
umask 077
repo=$PWD
record=docs/measurements/2027-01-01-fact-word-cost
report=d2ece280a77ab004e94837b4218c1e509a740e14
if ! git cat-file -e "$report^{commit}" 2>/dev/null; then
  git fetch --no-tags origin "$report"
fi
base=9226100f5596468749b3f58f12690eca59c704ae
FQ=293e628ef0098fc8b543db82da235e46e9cbaa29
work=$(mktemp -d)
echo "$work"
git archive "$report" "$record" | tar -x -C "$work"
record_dir="$work/$record"
test "$(git rev-parse "$base:morgan_brain")" = 5748509d27dc91e2bedda633afb2a0568148e0f2
test "$(git rev-parse "$base:tests")" = 906d30d38b474abbfa924c1fa1a5cb43784f1267
for arm in A C B D; do
  git worktree add -q --detach "$work/$arm" "$base"
  if test "$arm" = A; then continue; fi
  (
    cd "$work/$arm"
    expected_tests=957c0de161d2ef9ef491d6a8cbce2d9a47bee1cb
    if test "$arm" = B; then
      git apply --index "$record_dir/direct.diff"
      git restore --staged --worktree --source="$(git -C "$work/C" rev-parse HEAD)" -- \
        tests/unit/memory/knowledge/test_shared_words.py
      expected=b7dd69fd9ac103829baacf51f0bcfd9ac89ebfd7
    else
      git apply --index "$record_dir/grouped.diff"
      expected=554244d8ffa61f69baf35d1b7fa55e7528a0c2a8
      if test "$arm" = D; then
        git apply --index "$record_dir/stop.diff"
        expected=defb78e10f4133ec0f134f17503ac06487197527
        expected_tests=8eaaebcd8295938ac3135fa15f6fe322116ea947
      fi
    fi
    git -c user.name=Replay -c user.email=replay@example.invalid \
      commit -qm "Reconstruct scorer $arm"
    test "$(git rev-parse HEAD:morgan_brain)" = "$expected"
    test "$(git rev-parse HEAD:tests)" = "$expected_tests"
  )
done
B=$(git -C "$work/B" rev-parse HEAD)
C=$(git -C "$work/C" rev-parse HEAD)
D=$(git -C "$work/D" rev-parse HEAD)
```

## Verify the drivers

Benchmark maintainers can inspect the [revision patch](early-runner.diff) separately from
the implementation. The original drivers measured A, B and C. In the revised drivers,
the JSON key C holds D and `candidate_in_slot_C` names D. Both use helpers from the base.

```bash
mkdir -p "$work"/{original,config,data,tmp,home}
git archive "$report" tests/benchmarks tests/unit/test_fact_{words,word_collisions}.py \
  | tar -x -C "$work/original"
cp -r "$work/original" "$work/early"
(cd "$work/early" && git apply "$record_dir/early-runner.diff")
if ! git cat-file -e "$FQ:tests/benchmarks/fact_ties.py" 2>/dev/null; then
  git fetch --no-tags origin refs/pull/203/head
  FQ=FETCH_HEAD
fi
git show "$FQ:tests/benchmarks/fact_ties.py" > "$work/fact_ties.py"
export HOME="$work/home" MORGAN_DATA_DIR="$work/data" TMPDIR="$work/tmp"
export PYTHONHASHSEED=0 XDG_CONFIG_HOME="$work/config" PYTHONNOUSERSITE=1
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$work/A:$work"
cd "$work"
sha256sum --check <<'HASHES'
a435e92579d0f7d11a55deaee4eda374a58eaa0ec28e3926095d623d94576e6b  fact_ties.py
70a31bd6e2a9745d9469c79b79190877bdf9dbb99fd5aa863f650e6bf704d35d  original/tests/benchmarks/fact_words.py
bfd632aa1c255ce48a9ba19abd2792bebea350e9e1c8ab244b72e192b6603e95  original/tests/benchmarks/fact_word_collisions.py
b9a0b87970b63f6f07d10ed3b0339c5a899e4e4cf3eee27992886c2537753730  early/tests/benchmarks/fact_words.py
1b21651e4744a60a04bedd3cbf21a272a98c5e3dc46e0e97d40ef74b38b36aee  early/tests/benchmarks/fact_word_collisions.py
1c50b25cf5ed6ddc6a08e73495c0faf6ccc615ed58206b652a866a0d302143dc  original/tests/benchmarks/fact_projection.py
17dd96ec29f293dda399a945a39586c3e566fb74ef8558923f45e2670ea8b174  original/tests/benchmarks/scoped_recall.py
c1532513120e24e3aa4fdb79624aadbac6c9964adf09886ab99bc05909ae9f57  original/tests/benchmarks/shared_support.py
HASHES
```

## Prepare the question panels

Reproducers need the [FreebaseQA files][source] under [CC BY 4.0][license]. Kelvin Jiang,
Dekun Wu and Hui Jiang describe the [dataset][paper]. The [grouping method][screen]
uses evaluation metadata to exclude overlaps. Both timers only use development text.
The export below drops answer labels, uses 944 facts and chooses two sets of 48 questions
from disjoint groups. Keep all text local. If you have verified copies, set `data` to
their directory instead of downloading them.

```bash
source_url=https://raw.githubusercontent.com/kelvin-jiang/FreebaseQA
version=d16aae5149aaa25e43ff2a7bd00a06f280ca19b9
for split in dev eval; do
  curl -fsSL --proto '=https' --max-filesize 4700000 --max-time 120 \
    "$source_url/${version}/FreebaseQA-$split.json" -o "$work/$split.json"
done
data=$work
```

```bash
python -B - "$data" <<'PY'
import json, sys
from pathlib import Path
from fact_ties import admit, digest, load

data = Path(sys.argv[1])
inventory, questions, counts = admit(*load((data / "dev.json", data / "eval.json")))
if counts["inventory_sha256"] != "52b97887fd3ff776893d49c9b4bfce734f0b67d36af2c62e1f4890030d24bbef":
    raise SystemExit("Unexpected development inventory")
edges = sorted(inventory, key=lambda edge: digest([301, edge]))
original = sorted(questions, key=lambda q: digest([4199, q[1]]))[:48]
used = {q[0] for q in original}
selected = []
for row in sorted(questions, key=lambda q: digest([19793, q[1]])):
    if row[0] not in used:
        selected.append(row)
        used.add(row[0])
    if len(selected) == 48:
        break
for name, sample in (("public", original), ("fresh", selected)):
    fixture = {
        "facts": [[digest(edge), *inventory[edge]] for edge in edges],
        "queries": [[qid, text] for _, qid, text, _ in sample],
    }
    blob = json.dumps(fixture, ensure_ascii=False, separators=(",", ":")).encode()
    with Path(name + ".json").open("xb") as output:
        output.write(blob)
PY
sha256sum --check <<'HASHES'
9fe8dd1b68d6d5efa69a584d68002da78534e2218fc6bf560d9e7aed86b6c250  public.json
f61818a00eb55be3a48461e292a30a8513257d17cc2e46e27a93af40fdb67320  fresh.json
HASHES
```

## Check behavior before timing

Core reviewers can run the independent [gate](guard.py.txt) and [word](unicode.py.txt)
oracles. Each arm must reproduce both lifecycle digests across 576 calls and all
4,784 word comparisons. These controls use only temporary synthetic data.

```bash
for arm in A B C D; do
  (
    cd "$work/$arm"
    export PYTHONPATH=$PWD
    python -B "$record_dir/guard.py.txt"
    python -B "$record_dir/unicode.py.txt"
  )
done
for runner in original early; do
  python -B "$runner/tests/benchmarks/fact_word_collisions.py" --help >/dev/null
  python -B "$runner/tests/benchmarks/fact_words.py" --help >/dev/null
done
```

## Repeat the decision in order

Reviewers can use the original and revised measurement sequence below. Stop at any
different selection or failed guard. Report such differences alongside the original
runs. The C veto occurred **after** its original confirmation and triggered a new
protocol. The D veto preceded development. The collision command prints a verdict,
so inspect the JSON even on a successful exit. The historical C verdict was false,
the D verdict true. Each confirmation driver also checks both development receipts.

```bash
function panel() {
  local dir=$1 arm=$2 split=$3 cpu
  shift 3
  for cpu in 4 9; do
    timeout 600 taskset -c "$cpu" python -B "$dir/tests/benchmarks/fact_words.py" \
      --b-sha "$B" --c-sha "${!arm}" "$@" "$work/A" "$work/B" "$work/$arm" \
      > "$arm-$split-$cpu.json"
  done
  python -B - "$arm" "$split" <<'PY'
import json, sys
arm, split = sys.argv[1:]
runs = [json.load(open(f"{arm}-{split}-{c}.json")) for c in (4, 9)]
assert runs[0]["identity"] == runs[1]["identity"]
assert runs[0]["answers"] == runs[1]["answers"]
for run in runs:
    print(arm, split, run["cpu"], run["score"])
    assert run["score"]["selected"] == arm
PY
}
function collision() {
  local driver=$1/tests/benchmarks/fact_word_collisions.py arm=$2 cpu
  for cpu in 4 9; do
    timeout 600 taskset -c "$cpu" python -B "$driver" --c-sha "${!arm}" \
      "$work/A" "$work/$arm" > "$arm-collisions-$cpu.json"
  done
  python -B "$driver" --compare "$arm-collisions-4.json" "$arm-collisions-9.json" \
    | tee "$arm-verdict.json"
}
```

### Replay the original decision

Investigators repeating the full historical sequence should run this block before
the revised experiment. If the original selection or veto differs on another system,
record that result. Stop the historical replay there.

```bash
panel original C dev --dev public.json
panel original C holdout --holdout C-dev-4.json C-dev-9.json
collision original C
python -B -c 'import json; assert not json.load(open("C-verdict.json"))["passed"]'
```

### Reproduce D independently

Engineers testing only the proposed scorer should use a fresh directory and run the
setup, checks and function definitions above. Omit the three C measurements. Start here
with D's collision screen. This also continues a successful full historical replay.

```bash
collision early D
python -B -c 'import json; assert json.load(open("D-verdict.json"))["passed"]'
panel early D dev --dev public.json
panel early D synthetic --holdout D-dev-4.json D-dev-9.json
panel early D fresh --holdout D-dev-4.json D-dev-9.json --fresh fresh.json
```

## Release the checkouts

Operators can remove just these disposable Git checkouts. Keep or delete the temporary
inputs and run outputs under the printed directory according to local policy.

```bash
for arm in A B C D; do
  git -C "$repo" worktree remove "$work/$arm"
done
echo "Receipts and inputs remain in $work"
```

[source]: https://github.com/kelvin-jiang/FreebaseQA/tree/d16aae5149aaa25e43ff2a7bd00a06f280ca19b9
[license]: https://creativecommons.org/licenses/by/4.0/
[paper]: https://aclanthology.org/N19-1028/
[screen]: https://github.com/lazarevtill/Morgan/blob/742eedb2b13a5c6316038af71a78d87a8b8169f0/docs/measurements/2027-01-01-fact-ranking/README.md
