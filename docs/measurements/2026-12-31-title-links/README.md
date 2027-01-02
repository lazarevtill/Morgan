# Title links stopped at the cohort check

Retrieval engineers should defer the proposed title-link comparison. The [frozen plan](protocol.md)
required at least 70% of the original 2,417 MuSiQue questions. The check retained **1,685
(69.71%)**, seven short of the minimum of 1,692. Neither split was ranked. This result
concerns sample selection and leaves the value of title links unknown.

| Hypothesis | Owner | Baseline | Candidate | Dataset | Quality delta | Cost delta | Security | Independent reproduction | Decision | Evidence | Next step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Q, follow titles in selected evidence | Retrieval | Direct keyword order and simpler controls | Repeated title matching | MuSiQue-Ans v1.0 dev | Unmeasured | Unmeasured | Input screening only | Both ordered split digests matched | Defer | [Receipt](q-screen.json) | Design a new split that retains longer chains |

## Where the questions went

Reviewers can use these counts to check the denominator. Every question appears in one of
the excluded, quarantined, development or confirmation columns. Retention combines the
last two groups and divides by the original count for that hop length.

| Hops | Original | Excluded | Quarantined | Development | Confirmation | Retained |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 1,252 | 42 | 89 | 452 | 669 | 89.54% |
| 3 | 760 | 95 | 298 | 111 | 256 | 48.29% |
| 4 | 405 | 10 | 198 | 88 | 109 | 48.64% |
| All | 2,417 | 147 | 585 | 651 | 1,034 | 69.71% |

No whole question matched SQuAD development after normalization. Required titles matched
for 118 questions and component questions matched for 12. Ten met both conditions, so
120 questions overlapped. The paragraph screen removed 481 candidate occurrences. This
cost 39 questions a required paragraph, including 12 already counted for SQuAD overlap.
The other 27 brought exclusions to 147.

Of the 2,270 remaining questions, 585 would have joined related groups into components
larger than 16. The check set those questions aside in the frozen hash order. The share
of two-hop questions rose from 51.80% to 66.53%. Three-hop and four-hop questions each
lost more than half their original examples. Using only the 2,270 survivors as the
denominator or redrawing the split would change the rule after seeing that loss.

## What the split separates

Benchmark designers can use these checks to distinguish shared evidence from shared
distractors. Development had 168 components and confirmation had 289. Both passed their
question and component minima. No normalized question, decomposition ID, required title
or required body key linked the two retained splits.

Distractors shared 1,406 normalized titles and 1,275 bodies across splits. Development
distractors matched 121 confirmation support titles and 45 bodies. In the opposite
direction the counts were 95 and 48. These counts track distinct keys separately.
They cannot rule out aliases, paraphrases or previous exposure to this public dataset.

## Reproduce the stop

Engineers can compare the complete [preflight output](q-screen.json) without building
a retrieval index. A separate implementation reproduced both split membership digests
in the frozen order. Use Linux, Python 3.12 and the [development setup](../../../CONTRIBUTING.md).
The [preflight](../../../tests/benchmarks/title_cohort.py) checks both file hashes before
partitioning. See the [protocol](protocol.md) for attribution and licenses.

```bash
set -eu
record=$PWD/docs/measurements/2026-12-31-title-links
work=$(mktemp -d)
git worktree add --detach "$work/run" 0685d44c3f014d6a29014e75160363e7e4f0113a
revision=763b65f844118a148e92bb88e7de5cb191b4c5dc
base=https://huggingface.co/datasets/dgslibisey/MuSiQue/resolve
file=musique_ans_v1.0_dev.jsonl
curl -fsSL "$base/$revision/$file" -o "$work/$file"
curl -fsSL https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json \
  -o "$work/squad-dev.json"
(
  cd "$work/run"
  PYTHONHASHSEED=0 PYTHONPATH=$PWD python -B tests/benchmarks/title_cohort.py "$work" \
    > "$work/check.json"
)
python -B - "$record/q-screen.json" "$work/check.json" <<'PY'
import json, pathlib, sys
saved, fresh = (json.loads(pathlib.Path(p).read_bytes()) for p in sys.argv[1:])
if fresh != saved or fresh["eligible"] is not False:
    raise SystemExit("Cohort result changed")
print(fresh["retained"], fresh["total"], fresh["eligible"])
PY
git worktree remove "$work/run"
echo "$work"
```
