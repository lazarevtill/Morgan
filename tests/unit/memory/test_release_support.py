"""A source withdrawal must not revive a superseded release, even after reopening."""

from contextlib import closing
from datetime import UTC, datetime, timedelta

from morgan_brain.composition import build_memory_module
from morgan_brain.memory.gate import MemoryGate
from morgan_brain.memory.store.db import open_db
from morgan_brain.models import Memory, MemorySource, TemporalFact

SCOPE = {"user_id": "owner", "project": "catalogue"}
START = datetime(2025, 1, 1, tzinfo=UTC)
NEXT = START + timedelta(days=1)
WITHDRAWAL = NEXT + timedelta(days=1)
TICK = timedelta(microseconds=1)


async def _check(gate: MemoryGate) -> None:
    for at, expected in (
        (NEXT - TICK, ["v1"]),
        (NEXT, ["v2"]),
        (WITHDRAWAL - TICK, ["v2"]),
        (WITHDRAWAL, []),
    ):
        facts = await gate.current_facts(**SCOPE, subject="stable", effective_at=at)
        assert [fact.id for fact in facts] == expected

    ids = ["v1", "v2", "notice2", "withdrawn"]
    for at, state in ((WITHDRAWAL - TICK, "current"), (WITHDRAWAL, "inactive_support")):
        result = await gate.evidence(**SCOPE, evidence_ids=ids, effective_at=at)
        assert not result.missing_ids and [r.id for r in result.records] == ids
        old, new, source, correction = result.records
        assert (old.valid_from, old.valid_to, old.superseded_by) == (START, NEXT, "v2")
        assert old.support_event_ids == ["notice1"] and old.support_state == "current"
        assert (new.valid_from, new.valid_to, new.superseded_by) == (NEXT, None, None)
        assert new.support_event_ids == ["notice2"] and new.support_state == state
        assert new.source is MemorySource.AGENT_INFERRED and new.content == "stable release 2"
        assert source.source is MemorySource.TOOL_OBSERVED and source.content == "Release 2"
        assert (source.author_id, source.created_at, source.recorded_at) == ("feed", NEXT, NEXT)
        assert correction.revises_event_ids == ["notice2"]
        assert source.revision_state == ("active" if at < WITHDRAWAL else "inactive")
        assert correction.revision_state == ("inactive" if at < WITHDRAWAL else "active")
        for scope in (SCOPE | {"user_id": "other"}, SCOPE | {"project": "other"}):
            assert await gate.current_facts(**scope, effective_at=at) == []
            denied = await gate.evidence(**scope, evidence_ids=ids, effective_at=at)
            assert not denied.records and denied.missing_ids == ids


async def test_release_withdrawal_survives_restart(tmp_path):
    path = str(tmp_path / "releases.db")
    source = {**SCOPE, "source": MemorySource.TOOL_OBSERVED, "author_id": "feed"}
    now = START
    with closing(open_db(path)) as conn:
        gate = MemoryGate(build_memory_module(conn, embedder=None, dim=4, clock=lambda: now))
        for version, now in (("1", START), ("2", NEXT)):
            notice = Memory(id="notice" + version, content="Release " + version, **source)
            await gate.store(notice)
            await gate.upsert_fact(
                TemporalFact(
                    **SCOPE,
                    id="v" + version,
                    subject="stable",
                    predicate="release",
                    object=version,
                    valid_from=now,
                    source=MemorySource.AGENT_INFERRED,
                    support_event_ids=[notice.id],
                )
            )
        now = WITHDRAWAL
        revision = {"effective_at": now, "revises_event_ids": ["notice2"]}
        await gate.store(Memory(id="withdrawn", content="Withdrawn", **source, **revision))
        await _check(gate)

    with closing(open_db(path)) as conn:
        await _check(MemoryGate(build_memory_module(conn, embedder=None, dim=4, clock=lambda: now)))
