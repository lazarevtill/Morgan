# Reproduce the event checks

Use a Linux checkout containing both measured revisions. Reviewers need
[development dependencies][setup], the versions in the [protocol](protocol.md)
and Bash. Use one shell. Pick a CPU listed by `taskset -pc $$` with
`CPU=4` or `CPU=9` to repeat the placements on the test host.

## Run the matched comparison

Benchmark maintainers can compare both product revisions and the ISO
client with the [frozen script](panel.py.txt). Both scripts were pinned at
`57e87a8a0a7857d6356a9ff1875d3830eab5eefd`.
After a squash, a revision with the same package tree also works for C.

```bash
set -euo pipefail
umask 077
work=$(mktemp -d)
echo "$work"
src=$PWD/docs/measurements/2027-01-01-event-identity
base=9226100f5596468749b3f58f12690eca59c704ae
candidate=3b959e5f791b245ffd71f9791d1098af71c5eae9
test "$(git rev-parse "$base:morgan_brain")" = 5748509d27dc91e2bedda633afb2a0568148e0f2
test "$(git rev-parse "$candidate:morgan_brain")" = 9695b56a52c56010818ac909a2e85749fec55d5e
git worktree add --detach "$work/a" "$base"
git worktree add --detach "$work/c" "$candidate"
panel() (
  cd "$work/$1"
  shift
  test -z "$(git status --porcelain)"
  home=$(mktemp -d "$work/home.XXXXXXXX")
  mkdir "$home/tmp" "$home/config" "$home/data"
  ulimit -v 524288
  timeout 240s env -i HOME="$home" PATH="$PATH" TMPDIR="$home/tmp" \
    XDG_CONFIG_HOME="$home/config" MORGAN_DATA_DIR="$home/data" \
    PYTHONNOUSERSITE=1 PYTHONHASHSEED=0 PYTHONPATH="$PWD" \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    taskset -c "${CPU:-4}" python -B "$@"
)
for split in dev held
do
  panel a "$src/panel.py.txt" --"$split" > "$work/a-$split.json"
  panel a "$src/panel.py.txt" --"$split" --fixed > "$work/b-$split.json"
  panel c "$src/panel.py.txt" --"$split" > "$work/c-$split.json"
  for arm in a b c
  do
    cmp "$work/$arm-$split.json" "$src/$arm-$split.json"
  done
done
for arm in a c
do
  panel "$arm" "$src/lineage.py.txt" > "$work/$arm-lineage.json"
  cmp "$work/$arm-lineage.json" "$src/lineage.json"
done
```

## Check offset handling in spring

SDK reviewers can use this additional control to check that the caller's
supplied offset survives serialization. Python permits both offsets for
New York's skipped 02:30. This checks the instant that each offset denotes.
It makes no claim that the wall time occurred.

```bash
panel c - <<'PY'
import asyncio
from datetime import UTC, datetime
from unittest.mock import AsyncMock
from zoneinfo import ZoneInfo

import pytest
from morgan_brain.composition import build_memory_module
from morgan_brain.memory.embedder import FakeEmbedder
from morgan_brain.memory.gate import MemoryGate
from morgan_brain.memory.store.db import open_db
from morgan_brain.memory.store.episodic import EventIdentityConflict
from morgan_brain.models import Memory


async def gaps():
    conn = open_db(":memory:")
    embed = FakeEmbedder(4)
    embed.embed = AsyncMock(wraps=embed.embed)
    gate = MemoryGate(build_memory_module(conn, embedder=embed, dim=4))
    scope = {"project": "example", "user_id": "fixture"}
    for fold, hour in enumerate((7, 6)):
        zone = ZoneInfo("America/New_York")
        t = datetime(2024, 3, 10, 2, 30, tzinfo=zone, fold=fold)
        utc = datetime(2024, 3, 10, hour, 30, tzinfo=UTC)
        assert t.astimezone(UTC) == utc
        other = t.replace(fold=1 - fold)
        args = dict(id=f"gap{fold}", content="spring", **scope)
        m = Memory(**args, created_at=t)
        assert await gate.store(m) == m.id
        before = conn.serialize(), conn.total_changes, embed.embed.await_count
        for same in (t, t.isoformat(), utc):
            assert await gate.store(Memory(**args, created_at=same, effective_at=t)) == m.id
        with pytest.raises(ValueError, match="conflicting event time aliases"):
            Memory(**args, created_at=t, effective_at=other)
        with pytest.raises(EventIdentityConflict, match="created_at"):
            await gate.store(Memory(**args, created_at=other))
        assert before == (conn.serialize(), conn.total_changes, embed.embed.await_count)
        (row,) = (await gate.evidence(**scope, evidence_ids=[m.id], effective_at=utc)).records
        assert row.created_at.isoformat() == t.isoformat()
    conn.close()


asyncio.run(gaps())
PY
```

## Exercise adjacent contracts

Maintainers can run this selection to include invalid chronology, legacy
and omitted times, atomic turn retry, changed attribution and import
replay. Keep any failed fixture for diagnosis.

```bash
panel c -m pytest -p no:cacheprovider -q \
  tests/unit/memory/test_immutable_events.py \
  tests/unit/memory/test_event_revisions.py \
  tests/unit/memory/test_credentials.py \
  tests/unit/app/test_chat_atomic.py \
  tests/unit/app/test_chatgpt_import.py
git worktree remove "$work/a"
git worktree remove "$work/c"
```

[setup]: ../../../CONTRIBUTING.md
