# Canonical spelling in fact recall

**ACCEPT for review** for maintainers fixing fact lookups across composed and
decomposed spellings. [B][b] applies Unicode NFC before lowercasing the query
and fact text in `content_words`. Every tested spelling pair returned the same
ordered IDs as [A][a] with both strings composed. Returned evidence kept its
original text, author, scope and times. This adds one normalization per input
to that function with no new index, writes, model or dependency.

SQLite FTS5 and a specialist exact lookup both ranked every eligible name first.
B still missed first place on five of 354 confirmation names. Its advantage here
is over the previous fact matcher when stored text and queries differ in form.
See [compatibility with the grouped scorer in #204](compatibility.md) for the
separate integration checks and initial test failures.

## Decision against the frozen criteria

Reviewers can check the [protocol](protocol.md) on two panels of CLDR 47
territory names. Each query is the full object. C means NFC, D means NFD,
storage first. Primary names change under decomposition. Counts below are
primary / eligible / excluded queries. Exclusions remove previously seen
canonical case-folded labels from queries while retaining all distractors.
Confirmation also excludes development labels.

| Panel | Locale counts | Primary / eligible | Distinct primary codes |
| --- | --- | ---: | ---: |
| Development | de 23/141/122, hu 119/166/98, it 3/117/146 | 145/424 | 125 |
| Confirmation | pl 24/150/113, ro 39/110/153, sk 70/94/169 | 133/354 | 95 |

Both panels exceeded 50 primary codes and the five-point Hit@1 gain required
against A across CD and DC equally weighted. Normalizing only the query fixes
CD but leaves decomposed storage exposed. DC measures that remaining gap.
Both paired lower bounds had to exceed zero. No primary locale and form lost
any Hit@8 against A, within the one-point allowance.

| Panel | Comparison | First hits before | First hits B | Gain in percentage points (95% interval) |
| --- | --- | ---: | ---: | ---: |
| Development | A, CD and DC | 56/290 | 290/290 | +80.69 (73.43 to 87.42) |
| Development | Caller NFC, DC | 28/145 | 145/145 | +80.69 (73.43 to 87.42) |
| Confirmation | A, CD and DC | 133/266 | 264/266 | +49.25 (40.38 to 58.40) |
| Confirmation | Caller NFC, DC | 67/133 | 132/133 | +48.87 (40.00 to 58.06) |

The paired bootstrap draws code groups 10,000 times with seed 1647, keeping
locale and spelling observations together. The intervals describe variation
across codes. Entities can recur across panels and Hungarian names dominate
development. These synthetic spelling changes cannot establish prevalence in
real traffic, performance on questions, or latency. No inference was used.

## All lookup methods

Benchmark readers can audit first hits, hits anywhere in eight slots and
ranking under each spelling. Each cell under a method gives Hit@1 / Hit@8
counts. Wins and losses compare B to A at rank one. Caller reuses A with a
composed query. SQL uses SQLite FTS5 BM25 over the same fact strings with
Unicode61 diacritic removal mode 2. Exact uses the canonical case-folded
object groups directly, assuming the entire name is known. Empty returns
no evidence. Only A and B exercise Morgan's keyword-only gate.

| Panel | Set | n | Form | A | Caller | B | SQL | Exact | Empty | Wins/losses |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| dev | primary | 145 | CC | 145/145 | 145/145 | 145/145 | 145/145 | 145/145 | 0/0 | 0/0 |
| dev | primary | 145 | CD | 28/36 | 145/145 | 145/145 | 145/145 | 145/145 | 0/0 | 117/0 |
| dev | primary | 145 | DC | 28/36 | 28/36 | 145/145 | 145/145 | 145/145 | 0/0 | 117/0 |
| dev | primary | 145 | DD | 145/145 | 28/36 | 145/145 | 145/145 | 145/145 | 0/0 | 0/0 |
| dev | all | 424 | CC | 420/424 | 420/424 | 420/424 | 424/424 | 424/424 | 0/0 | 0/0 |
| dev | all | 424 | CD | 303/315 | 420/424 | 420/424 | 424/424 | 424/424 | 0/0 | 117/0 |
| dev | all | 424 | DC | 303/315 | 303/315 | 420/424 | 424/424 | 424/424 | 0/0 | 117/0 |
| dev | all | 424 | DD | 420/424 | 303/315 | 420/424 | 424/424 | 424/424 | 0/0 | 0/0 |
| confirm | primary | 133 | CC | 132/133 | 132/133 | 132/133 | 133/133 | 133/133 | 0/0 | 0/0 |
| confirm | primary | 133 | CD | 66/77 | 132/133 | 132/133 | 133/133 | 133/133 | 0/0 | 66/0 |
| confirm | primary | 133 | DC | 67/78 | 67/78 | 132/133 | 133/133 | 133/133 | 0/0 | 65/0 |
| confirm | primary | 133 | DD | 130/133 | 67/78 | 132/133 | 133/133 | 133/133 | 0/0 | 2/0 |
| confirm | all | 354 | CC | 349/354 | 349/354 | 349/354 | 354/354 | 354/354 | 0/0 | 0/0 |
| confirm | all | 354 | CD | 283/298 | 349/354 | 349/354 | 354/354 | 354/354 | 0/0 | 66/0 |
| confirm | all | 354 | DC | 284/299 | 284/299 | 349/354 | 354/354 | 354/354 | 0/0 | 65/0 |
| confirm | all | 354 | DD | 347/354 | 284/299 | 349/354 | 354/354 | 354/354 | 0/0 | 2/0 |

Ranking cells show MRR / nDCG at eight for the first acceptable code. CC
matches B throughout. SQL and Exact score 1/1, Empty scores 0/0. Misses
include empty results. B never missed at eight. Caller has A's DC misses
for either D storage case and zero misses for C storage.

| Panel | Set | Form | A | Caller | B | A misses/empty |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| dev | primary | CD | 0.2178/0.2256 | 1.0000/1.0000 | 1.0000/1.0000 | 109/104 |
| dev | primary | DC | 0.2178/0.2256 | 0.2178/0.2256 | 1.0000/1.0000 | 109/107 |
| dev | primary | DD | 1.0000/1.0000 | 0.2178/0.2256 | 1.0000/1.0000 | 0/0 |
| dev | all | CD | 0.7278/0.7317 | 0.9953/0.9965 | 0.9953/0.9965 | 109/104 |
| dev | all | DC | 0.7278/0.7317 | 0.7278/0.7317 | 0.9953/0.9965 | 109/107 |
| dev | all | DD | 0.9953/0.9965 | 0.7278/0.7317 | 0.9953/0.9965 | 0/0 |
| confirm | primary | CD | 0.5297/0.5421 | 0.9962/0.9972 | 0.9962/0.9972 | 56/50 |
| confirm | primary | DC | 0.5348/0.5476 | 0.5348/0.5476 | 0.9962/0.9972 | 55/52 |
| confirm | primary | DD | 0.9875/0.9907 | 0.5348/0.5476 | 0.9962/0.9972 | 0/0 |
| confirm | all | CD | 0.8172/0.8234 | 0.9925/0.9944 | 0.9925/0.9944 | 56/50 |
| confirm | all | DC | 0.8191/0.8255 | 0.8191/0.8255 | 0.9925/0.9944 | 55/52 |
| confirm | all | DD | 0.9892/0.9920 | 0.8191/0.8255 | 0.9925/0.9944 | 0/0 |

Inspect [development A](dev-a.json), [B](dev-b.json) and [scores](dev-score.json)
or [confirmation A](confirm-a.json), [B](confirm-b.json) and
[scores](confirm-score.json) for orders, exclusions and per-locale primary metrics.

## Behavior outside the name panels

Memory maintainers can inspect [32 synthetic probes](controls.py.txt) per
revision before and after reopening SQLite. CPU 7 repeated the exercise twice
with matching [A](controls-a.json) and [B](controls-b.json) receipts per arm.
The checks covered two users, two projects, hidden evidence, wrong-author
revision refusal, conflict and resolution, support lineage, unchanged write
counts during reads and database integrity.

- With one slot a newly matched fact displaced an episodic note. With two
  slots both survived. The label panels have no competing episodics.
- A decomposed Lopez query with an acute accent now finds the accented name
  instead of the fragment `pez`. The complete `Cafe\u0301_Paris` compound now
  matches its composed spelling, but searching `Paris` alone loses that hit.
- Canonically equivalent subject keys remain distinct. Both can match, and
  revising one leaves the other active. The control compares tied IDs as a set.
- Lowercasing U+0130 (capital I with dot) introduces a combining mark after
  composition. Both revisions still match `stanbul` in that example. The
  change neither strips accents nor applies compatibility normalization.

## Replay

Independent operators can reproduce the receipts from the repository root on
Linux with both revisions available, LF files and development dependencies
active. Use Python 3.12.3, Unicode 15.0.0, SQLite 3.45.1 with FTS5, sqlite-vec
0.1.9 and Pydantic 2.14.4. Set `CLDR` to the absolute directory containing the
12 locale files and LICENSE as [specified in the protocol](protocol.md).
The [driver](bench.py.txt) verifies all 13 hashes.

Before testing B, [the driver revision][driver] corrected [the initial
report][initial] to distinguish misses from empty lists. This changed no
decision criterion. CPU 4 ran A then B and an independent operator on CPU 9
ran B then A. Each revision and panel matched byte for byte across operators.
The Bash replay keeps scratch results under the printed directory.

```bash
set -eu
: "${CLDR:?Set CLDR to the absolute data directory}"
src="$PWD/docs/measurements/2027-01-01-fact-forms"
out=$(mktemp -d)
echo "$out"
git worktree add --detach "$out/a" d046439ec52519357627ae08ec51989b933b0056
git worktree add --detach "$out/b" 5f1f352823e1b81bf7d3fb23eb26381207d2346e
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
replay() (
    cpu=$1 arm=$2 panel=$3
    cd "$out/$arm"
    rev=$(git rev-parse HEAD)
    scratch=$(mktemp -d "$out/run.XXXXXXXX")
    export HOME="$scratch" XDG_CONFIG_HOME="$scratch/config" MORGAN_DATA_DIR="$scratch/data"
    export PYTHONPATH="$PWD" TMPDIR="$scratch/tmp"
    mkdir "$XDG_CONFIG_HOME" "$MORGAN_DATA_DIR" "$TMPDIR"
    if [[ $panel == controls ]]; then
        set -- "$src/controls.py.txt" "${arm^^}" "$rev"
    else
        set -- "$src/bench.py.txt" "$panel" "$CLDR" "$rev"
    fi
    taskset -c "$cpu" python -B -P "$@" > "$scratch/report.json"
    cmp "$scratch/report.json" "$src/$panel-$arm.json"
)
for arm in a b a b; do replay 7 "$arm" controls; done
for panel in dev confirm; do
    for arm in a b; do replay 4 "$arm" "$panel"; done
    for arm in b a; do replay 9 "$arm" "$panel"; done
    taskset -c 4 python -I -B "$src/bench.py.txt" score \
        "$src/$panel-a.json" "$src/$panel-b.json" > "$out/$panel-score.json"
    cmp "$out/$panel-score.json" "$src/$panel-score.json"
done
git worktree remove "$out/a"
git worktree remove "$out/b"
```

[a]: https://github.com/lazarevtill/Morgan/commit/d046439ec52519357627ae08ec51989b933b0056
[b]: https://github.com/lazarevtill/Morgan/commit/5f1f352823e1b81bf7d3fb23eb26381207d2346e
[driver]: https://github.com/lazarevtill/Morgan/commit/6f0109639226be925bf8c9e7b735ca4d0c1f8dd7
[initial]: https://github.com/lazarevtill/Morgan/commit/c30422e062c15b75eb6f9607d03329d7071f2af6
