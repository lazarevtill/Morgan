# Fact retrieval trailed SQLite on FreebaseQA development questions

Retrieval engineers can rule out a stable exact-word tie break on this panel. The best
possible nDCG@8 under the proposed rule was **at most 0.7711**. SQLite BM25 already
scored **0.7854**. The [protocol](protocol.md) required beating the strongest control
by 0.020. We stopped without changing the product or scoring evaluation questions.

The [follow-up with field-aware controls](subject.md) found a stronger comparison.
Prioritizing complete subject phrases before BM25 reached 0.90300. On this panel,
even a perfect order inside every primary tie could no longer clear the required gain.

| Hypothesis | Owner | Baseline | Candidate | Dataset | Quality delta | Cost delta | Security | Independent reproduction | Decision | Evidence | Next step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Break shared-word ties with exact overlap | Retrieval | FTS5 BM25 | Optimistic stable bound | 965 FreebaseQA dev questions | At most −0.01426 nDCG@8 vs FTS | Same eight slots, no inference | One disposable project | Identical receipt on CPU 9 | Reject | [Receipt](development.json) | Keep existing scoring |

## What the bound allows

Reviewers can compare the real rankings with two optimistic limits using the same
question and gold edge. Each metric averages the two ingestion orders per question.
One edge is relevant, so Hit@8 also measures recall and complete evidence coverage.

| Method | Hit@1 | Hit@8 | MRR@8 | nDCG@8 |
| --- | ---: | ---: | ---: | ---: |
| Empty | 0 | 0 | 0 | 0 |
| Morgan gate | 0.65026 | 0.82902 | 0.70748 | 0.73671 |
| Exact content-word count | 0.65078 | 0.84456 | 0.71439 | 0.74591 |
| SQLite FTS5 BM25 | 0.68342 | 0.87979 | 0.75444 | 0.78537 |
| Stable exact-word upper bound | 0.68394 | 0.86166 | 0.74223 | 0.77111 |
| Unrestricted tie upper bound | 0.88187 | 0.95440 | 0.90972 | 0.92077 |

Both bounds use the correct edge. The unrestricted one puts it first in every tie.
The tighter one leaves earlier tied facts ahead whenever they have at least as many
exact terms. It ignores demotions from later facts with more exact terms, so an actual
implementation could do worse. Neither can recover the 42 zero-overlap gold edges.

The stable upper bound minus the strongest control was −0.01426. A paired group bootstrap
gave a 95% interval of −0.03322 to +0.00456 over this fixed inventory. This interval
includes zero. The rejection follows the minimum gain on the panel. No claim about a
population-wide difference follows. The two real gate scores were 0.74052 and 0.73290.
The store returned different orders, both matching ingestion. The reconstructed ranking
agreed with every ordered gate reply.

## Which questions counted

Dataset users can audit selection on [FreebaseQA v1.0][data] by Kelvin Jiang, Dekun Wu and
Hui Jiang, licensed under [CC BY 4.0][license]. The [protocol](protocol.md) pins the data,
explains the lexical bias and specifies how the released labels become single facts.

Of 3,994 development questions, 1,451 overlapped evaluation directly. Transitive grouping
removed another 79. Among the remainder, 1,013 lacked a unique parse and 470 used more
than one relation. No additional questions failed the answer-count or blank-field checks.
Four renderings conflicted and 12 more rows had ambiguous keys. The retained 965 questions
covered 930 components and 944 distinct facts. We stored each fact once and kept all 21
repeated edge targets in the denominator. The two files still share 211 relations and
217 answer IDs. This is a restricted English trivia sample with one known answer per query.
It leaves ambiguous questions, multi-hop evidence, access control, updates and answers
untested. The standalone FTS index has no temporal or source lifecycle.

## Replay

Benchmark engineers can reproduce the [runner](../../../tests/benchmarks/fact_ties.py)
at `293e628ef0098fc8b543db82da235e46e9cbaa29` using the baseline package and
the identical script in this report. Use Bash, a full clone, the
[development dependencies](../../../CONTRIBUTING.md), Python 3.12.3, SQLite 3.45.1 and
sqlite-vec 0.1.9. Run at the report revision. The two runs on WSL Ubuntu used cores
4 and 9 on one Ryzen AI Max+ 395. Change the CPU number to an available core if needed.

Both independent processes wrote identical JSON with SHA-256
`be1f3a30f57c5cff56328a65cb0132242a7ba793fdbbc7266f61596f88f8578f`.
The replay compares it directly and leaves the disposable data and output for inspection.

```bash
set -eu
work=$(mktemp -d)
record=docs/measurements/2027-01-01-fact-ranking
receipt=$PWD/$record/development.json
git worktree add -q --detach "$work/src" 9226100f5596468749b3f58f12690eca59c704ae
git show HEAD:tests/benchmarks/fact_ties.py > "$work/fact_ties.py"
source_url=https://raw.githubusercontent.com/kelvin-jiang/FreebaseQA
data=d16aae5149aaa25e43ff2a7bd00a06f280ca19b9
for split in dev eval; do
  curl -fsSL --proto '=https' --max-filesize 4700000 --max-time 120 \
    "$source_url/$data/FreebaseQA-$split.json" -o "$work/$split.json"
done
(
  cd "$work/src"
  test "$(git rev-parse HEAD:morgan_brain)" = 5748509d27dc91e2bedda633afb2a0568148e0f2
  (cd "$work" && sha256sum -c <<'HASHES'
a435e92579d0f7d11a55deaee4eda374a58eaa0ec28e3926095d623d94576e6b  fact_ties.py
HASHES
  )
  mkdir -p "$work"/{home,config,data,tmp}
  cpu=4
  env -i PATH="$PATH" PYTHONPATH="$PWD" PYTHONHASHSEED=0 \
    HOME="$work/home" TMPDIR="$work/tmp" XDG_CONFIG_HOME="$work/config" \
    MORGAN_DATA_DIR="$work/data" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    /usr/bin/time -f '%e seconds %M KiB' timeout 600 taskset -c "$cpu" \
    python -B "$work/fact_ties.py" "$work/dev.json" "$work/eval.json" \
    > "$work/screen.json"
  cmp "$receipt" "$work/screen.json"
)
git worktree remove "$work/src"
echo "$work"
```

[data]: https://github.com/kelvin-jiang/FreebaseQA/tree/d16aae5149aaa25e43ff2a7bd00a06f280ca19b9
[license]: https://creativecommons.org/licenses/by/4.0/
