# Can an interrupted turn leave a partial write?

For maintainers reviewing the [chat guard](protocol.md), these additional controls check
what remains in SQLite after an interruption and whether a new request can succeed.
All 72 synthetic cases passed at `99379cd888eda75444fed9f87db521afe7dd44bd`.
All 59 refused or cancelled operations were followed by a successful explicit retry.
These cases exercise the candidate only. They do not estimate how often interruptions
occur or measure model performance.

## What the controls exercise

Reviewers can match these groups to the [ordered case log](lifecycle.jsonl). The first 60
lines record the initial operation's events. The remaining 12 retain the second script's
format. Correction rows give the interrupted stage. Keyword rows include any retry events.

| Control | Cases | Expected result |
| --- | ---: | --- |
| Same-width reembedding with the same fake model | 12 | Direct recall retries the query and succeeds. Five chats skip generation. Six already dispatched answers fail to commit. |
| Opposite vectors at the same width or a change from 8 to 16 dimensions | 4 | The original caller receives `EmbeddingSpaceMismatch`. A new caller using the replacement model succeeds. |
| Task cancellation | 11 | Cancellation propagates during query, counting, generation or either store embedding. |
| Simulated provider failures | 21 | 16 refusals and five unavailable-provider errors, including five refusals after a successful reembed. |
| Failed forget transaction | 8 | A temporary SQLite trigger aborts deletion after the generation advances. The transaction rolls back and chat succeeds. |
| Stable and read-only | 4 | Two normal turns commit. Two migration refusals precede model work. |
| Concurrent correction | 7 | Commit detects changed evidence. The new call uses the current revision. |
| Keyword-only chat over seeded memory | 5 | Two stable turns and three interruptions by a committed forget of an empty project. Successful turns add no vectors. |

Each case uses a private database, two connections and a fixed UTC clock. A verified
temporary snapshot precedes each reembed or forget. The store contains a correction,
a sibling project and another owner with a colliding session key. The driver checks
scope markers in prompts, ten tables after interruptions and reopen, and attribution
and history on successful turns. Keyword retries reuse the client before reopen.
Other retries follow reopen. Strict counts are synthetic, with 1,000 total tokens,
32 reserved for output and seven for safety. The third-count cases force a history trim.

## Replay on Linux

Independent operators need this study directory and a separate clean checkout of the
candidate. Activate a Morgan development environment first. The recorded run used
CPython 3.12.3, SQLite 3.45.1 and sqlite-vec 0.1.9 on Ubuntu under WSL2. Set
`CANDIDATE` to the candidate checkout and start in the checkout containing this study.

```bash
(
  set -euo pipefail
  d="$PWD/docs/measurements/2027-01-01-turn-dispatch"
  cd "$CANDIDATE"
  test "$(git rev-parse HEAD)" = 99379cd888eda75444fed9f87db521afe7dd44bd
  test -z "$(git status --porcelain)"
  p=$(mktemp -d)
  trap 'rmdir "$p"' EXIT
  env -i PATH="$PATH" HOME="$p" TMPDIR="$p" MORGAN_DATA_DIR="$p" XDG_CONFIG_HOME="$p" \
    PYTHONPATH="$PWD" PYTHONHASHSEED=0 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 \
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    python -B -P "$d/lifecycle.py.txt" | cmp "$d/lifecycle.jsonl" -
  test -z "$(git status --porcelain)"
)
```

The [combined driver](lifecycle.py.txt) reproduced both original logs byte for byte.
Assertions are the test checks. Optimized Python is refused. For Ruff, use
`--extension txt:python` and ignore only `S101` for this driver.

## Limits of the model check

Embedding maintainers should distinguish independent fixture identities from a live model
changing behind an endpoint. An initial run reused one fake endpoint across cases with
different model behavior. The second case inherited a process-level fingerprint check
and returned the chat interruption error where a model mismatch was expected. Each case
now has a distinct offline endpoint label. This isolates the checks and leaves detection
of later drift at one unchanged endpoint untested. The driver contacts no provider.
