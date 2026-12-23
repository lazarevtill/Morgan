"""Which memories a consolidation run reads: the newest ones no fact cites yet, first."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pytest

from morgan_brain.composition import build_memory_module
from morgan_brain.memory.embedder import FakeEmbedder
from morgan_brain.memory.gate import MemoryGate
from morgan_brain.memory.knowledge.basis import MAX_SOURCE_INPUTS
from morgan_brain.memory.knowledge.consolidation import (
    FactOp,
    FactOpBatch,
    FactOpKind,
    MemoryConsolidator,
)
from morgan_brain.memory.store.db import open_db
from morgan_brain.models import Memory, MemorySource, TemporalFact
from tests.fakes import FakeChatClient

T0 = datetime(2026, 1, 1, tzinfo=UTC)
NOW = T0 + timedelta(days=365)


class DeadEmbedder(FakeEmbedder):
    """Embeds what the test stores, then refuses: reading for a run needs no vector."""

    down = False

    async def embed(self, text: str) -> list[float]:
        if self.down:
            raise AssertionError("consolidation asked for an embedding")
        return await super().embed(text)


class RecordingClient(FakeChatClient):
    shown: list[str]

    async def agenerate(self, messages, *, model, tools=None, response_format=None):
        body = messages[-1].content.split("Recent episodics:\n", 1)[1]
        self.shown = [event["id"] for event in json.JSONDecoder().raw_decode(body)[0]]
        return await super().agenerate(
            messages, model=model, tools=tools, response_format=response_format
        )


@pytest.fixture
def stack():
    conn = open_db(":memory:")
    embedder = DeadEmbedder(dim=16)
    # A floor that declines everything it judges: it is recall's, and must not reach a run.
    module = build_memory_module(
        conn, embedder=embedder, dim=16, clock=lambda: NOW, floor_margin=99.0
    )
    yield MemoryGate(module), embedder
    conn.close()


async def _store(gate: MemoryGate, count: int, **changes) -> None:
    # Stored newest first, so insertion order cannot stand in for time.
    for day in reversed(range(count)):
        fields = {
            "id": f"m{day:03}",
            "user_id": "u1",
            "project": "p",
            "content": f"statement number {day}",
            "source": MemorySource.USER_STATED,
            "created_at": T0 + timedelta(days=day),
        }
        await gate.store(Memory(**(fields | changes)))


async def _run(gate: MemoryGate, *ops: FactOp) -> list[str]:
    client = RecordingClient(reply=FactOpBatch(ops=list(ops)).model_dump_json())
    client.shown = []
    worker = MemoryConsolidator(gate=gate, client=client, model="m", clock=lambda: NOW)
    await worker.consolidate("u1", project="p")
    return client.shown


async def test_a_run_reads_the_newest_memories_without_an_embedding_or_the_floor(stack):
    gate, embedder = stack
    await _store(gate, MAX_SOURCE_INPUTS + 20)
    embedder.down = True

    shown = await _run(gate)

    # keep_surprising passes on 30 of the 50 read, in the order it was given.
    assert shown == [f"m{day:03}" for day in range(69, 39, -1)]


async def test_a_memory_a_fact_already_cites_waits_behind_those_none_cites(stack):
    gate, _ = stack
    await _store(gate, MAX_SOURCE_INPUTS + 20)
    await _run(
        gate,
        *(
            FactOp(
                op=FactOpKind.ADD,
                subject=f"s{day}",
                predicate="is",
                object="noted",
                support_event_ids=[f"m{day:03}"],
            )
            for day in range(69, 39, -1)
        ),
    )

    second = await _run(gate)

    assert second[0] == "m039"
    assert not set(second) & {f"m{day:03}" for day in range(40, 70)}


async def test_the_source_of_a_closed_fact_still_counts_as_cited(stack):
    gate, _ = stack
    await _store(gate, 2)
    fact = TemporalFact(
        user_id="u1",
        project="p",
        subject="owner",
        predicate="lives_in",
        object="Prague",
        source=MemorySource.AGENT_INFERRED,
        support_event_ids=["m001"],
    )
    fact_id = await gate.upsert_fact(fact, now=T0 + timedelta(days=2))
    await gate.close_fact(fact_id, user_id="u1", project="p", now=T0 + timedelta(days=3))

    # m001 is newer, but its fact was already drawn and closed: m000 comes first.
    assert await _run(gate) == ["m000", "m001"]


async def test_only_trusted_effective_memories_of_the_project_are_read(stack):
    gate, _ = stack
    await _store(gate, 1)
    await _store(gate, 1, id="inferred", source=MemorySource.AGENT_INFERRED)
    await _store(gate, 1, id="elsewhere", project="other")
    await _store(gate, 1, id="someone", user_id="u2")
    await _store(gate, 1, id="future", created_at=NOW + timedelta(days=1))

    assert await _run(gate) == ["m000"]
