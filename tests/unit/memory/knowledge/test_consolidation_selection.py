"""A consolidation run reads the newest memories no fact cites before those one already does."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from morgan_brain.composition import build_memory_module
from morgan_brain.memory.embedder import FakeEmbedder
from morgan_brain.memory.gate import MemoryGate
from morgan_brain.memory.knowledge.basis import MAX_SOURCE_INPUTS
from morgan_brain.memory.store.db import open_db
from morgan_brain.models import Memory, MemorySource, TemporalFact

T0 = datetime(2026, 1, 1, tzinfo=UTC)


@pytest.fixture
def gate():
    conn = open_db(":memory:")
    now = T0 + timedelta(days=365)
    yield MemoryGate(
        build_memory_module(conn, embedder=FakeEmbedder(dim=16), dim=16, clock=lambda: now)
    )
    conn.close()


async def _store(gate: MemoryGate, count: int) -> None:
    for day in range(count):
        await gate.store(
            Memory(
                id=f"m{day:03}",
                user_id="u1",
                project="p",
                content=f"statement number {day}",
                source=MemorySource.USER_STATED,
                created_at=T0 + timedelta(days=day),
            )
        )


async def _cite(gate: MemoryGate, *days: int) -> str:
    fact = TemporalFact(
        user_id="u1",
        project="p",
        subject=f"subject {days[0]}",
        predicate="is",
        object="noted",
        source=MemorySource.AGENT_INFERRED,
        support_event_ids=[f"m{day:03}" for day in days],
    )
    return await gate.upsert_fact(fact, now=T0 + timedelta(days=100))


def _read(gate: MemoryGate) -> list[str]:
    return gate.newest_consolidation_sources(user_id="u1", project="p")


async def test_what_an_earlier_run_left_over_is_read_before_what_it_cited(gate):
    await _store(gate, MAX_SOURCE_INPUTS + 20)
    first = _read(gate)
    assert first == [f"m{day:03}" for day in range(69, 19, -1)]

    await _cite(gate, *range(40, 70))

    # The 40 no fact cites, the oldest 20 among them, then the newest cited ones.
    assert _read(gate) == [f"m{day:03}" for day in (*range(39, -1, -1), *range(69, 59, -1))]


async def test_the_source_of_a_closed_fact_still_counts_as_cited(gate):
    await _store(gate, 2)
    fact_id = await _cite(gate, 1)
    await gate.close_fact(fact_id, user_id="u1", project="p", now=T0 + timedelta(days=101))

    assert _read(gate) == ["m000", "m001"]
