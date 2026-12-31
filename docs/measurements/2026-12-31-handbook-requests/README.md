# Authenticated handbook recall missed the request latency target

Maintainers assessing [the lexical optimization](https://github.com/lazarevtill/Morgan/pull/180)
can use this study to separate the component result from the cost of an authenticated request.
**The median paired saving was 18.15%, below the required 20%.** The earlier ranking measurement
remains scoped to index search. We stopped after development.

| Hypothesis | Owner | Baseline | Candidate | Dataset | Quality delta | Cost delta | Security | Independent reproduction | Decision | Evidence | Next step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| I, faster full requests | Retrieval | `6293b51` | `51b47c2` | 80 SQuAD questions | Identical Morgan responses | 18.15% less elapsed time | Grant and revocation checks passed | Independent rescore and SQLite reconstruction only | Reject request claim | [Receipt](i-dev.json) | Keep component finding |

## Request timing

Reviewers can use the [protocol](protocol.md) to check the decision against the raw blocks.
Each of eight alternating pairs used fresh processes and 80 sequential requests per arm after
eight warmups. Each arm therefore contributed 640 measured requests. The statistic is the
median of eight savings, each computed as one minus candidate total divided by control total
within the pair. Dividing the two separately computed medians gives a different saving of
22.14% and discards the pairing.

| Operation | Median block total, ms | p50, ms | p95, ms | p99, ms |
| --- | ---: | ---: | ---: | ---: |
| Control request | 518.04 | 6.39 | 8.08 | 8.85 |
| Integrated request | 403.35 | 4.87 | 5.98 | 7.04 |
| Standalone FTS5 in control process | 81.02 | 1.06 | 1.53 | 1.91 |
| Standalone FTS5 in integrated process | 82.47 | 1.05 | 1.55 | 1.93 |

Percentiles are medians of nearest-rank block percentiles. The integrated arm won seven pairs.
Its p95 decreased 25.96%. The paired 95% bootstrap interval for savings was 6.12% to 28.91%
across 10,000 resamples of whole pairs. Only the median saving failed the timing gates.
An independent rescore confirmed the failure. There was no timing repeat or confirmation run.

The in-process HTTPX client measured the authenticated POST through response serialization,
including empty note lookup. A mock timed out once during warmup and stayed installed through
revocation. The normal cooldown kept all measured requests lexical. Temporary agent grants
denied cross-space access, allowed the other agent its own empty space and denied the revoked
reader after reload. No model, live network, populated notes or concurrent traffic was measured.
Standalone FTS5 timed query compilation and retrieval alone after the request block.

## Source recovery

Benchmark users can check whether a simpler lexical search found the annotated source.
The [Stanford SQuAD 2.0 development set](https://rajpurkar.github.io/SQuAD-explorer/) by
Rajpurkar and colleagues carries [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
Question writers saw the Wikipedia passages. Hash selection drew four answerable and four
impossible questions on distinct paragraphs from each of ten articles. The reserved 25
articles supplied no queries. Both planned splits share the full 1,204-paragraph corpus.
The Git loader verified 1,378 chunks in 17 files. Splits preserved character offsets and
used a uniform heading. FTS5 indexed the same searchable strings with Morgan's quoted OR query.

| Answerable questions | Paragraph@1 | Paragraph@8 | MRR@8 | nDCG@8 | Complete answer span@8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Empty retrieval | 0/40 | 0/40 | 0 | 0 | 0/40 |
| SQLite FTS5 | 31/40 | 37/40 | 0.8252 | 0.8492 | 37/40 |
| Morgan, both revisions | 31/40 | 37/40 | 0.8252 | 0.8492 | 37/40 |

An independent reconstruction verified all 80 FTS5 outcomes. All 40 answerable questions
had the same first relevant rank or miss in both systems. The article bootstrap interval for
the recall difference was zero at both ends. Both searches returned results for 40/40
impossible questions and found the designated paragraph for 37/40. On one, Morgan placed
it first and FTS5 second. The impossible label applies only to the assigned paragraph.
These data cannot establish general ranking equivalence, answer accuracy or abstention quality.

## Reproduce development

Use a Linux clone with [development dependencies](../../../CONTRIBUTING.md) to audit the result.
The run used Ubuntu 24.04 under WSL2, Ryzen AI Max+ 395 CPU 4, Python 3.12.3, SQLite 3.45.1,
Git 2.43.0, HTTPX 0.29.0, Starlette 1.11.2, sqlite-vec 0.1.9, Pydantic 2.14.4 and structlog
26.1.0. Start in the repository root. Keep temporary data local. The runner checks the input,
chunk contents and snapshot identity across arms. Verify the runner digest before use.
The holdout entry point expects an operator-verified development receipt: verify the raw
gates and integrity controls before providing it. The runner checks the receipt stage,
pass flag, exact source heads and runner digest; it does not independently recompute the
raw development gates. The recorded development panel failed. Do not run the holdout
or replace the archived failure.

```bash
set -eu
work=$(mktemp -d)
control=6293b51420f7e36554d40e276e5dc9274c2d8455
candidate=51b47c28ef18720845bcb1a67bb17ebd9e489aec
run=50705e3181f358a20cd6248f42ab1eb9ce355eb4
git cat-file -e "$candidate^{commit}" 2>/dev/null || git fetch --no-tags https://github.com/lazarevtill/Morgan.git refs/pull/180/head
git cat-file -e "$run^{commit}" 2>/dev/null || run=$(git rev-parse HEAD)
git worktree add --detach "$work/runner" "$run"
git worktree add --detach "$work/control" "$control"
git worktree add --detach "$work/candidate" "$candidate"
script=$work/runner/tests/benchmarks/handbook_requests.py
sha=b80be419b97d7f52b249bc819cee146e9ee129ba5fc1ae521376ffe2d3321a49
echo "$sha  $script" | sha256sum -c -
curl -fL --proto '=https' --max-filesize 5000000 https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json -o "$work/dev.json"
export PYTHONHASHSEED=0 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset -c 4 python -B "$script" --dev "$work/dev.json" "$work/control" "$work/candidate" > "$work/i-dev.json"
for tree in control candidate runner; do git worktree remove "$work/$tree"; done
echo "$work/i-dev.json"
```
