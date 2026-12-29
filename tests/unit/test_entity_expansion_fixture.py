from datetime import UTC, datetime

import pytest

from examples.benchmarks.entity_expansion_fixture import EntityExpansionFixture
from morgan_brain.memory.gate import MemoryGate
from morgan_brain.models import Entity, Memory, MemoryQuery, MemorySource


def ctx():
    return EntityExpansionFixture()


async def add(gate, mid, names, *, user="u", project="p", **kwargs):
    return await gate.store(
        Memory(
            id=mid,
            user_id=user,
            project=project,
            content=kwargs.pop("content", mid + " text"),
            entities=[Entity(name=n) for n in names],
            **kwargs,
        )
    )


async def test_expansion_finds_link_not_new_query_result():
    c = ctx()
    try:
        g = c.gate
        await add(g, "seed", ["bridge"], content="question keyword")
        await add(g, "linked", ["bridge"], content="indirect evidence")
        await add(g, "unrelated", ["other"])
        initial = await g.recall(MemoryQuery(user_id="u", project="p", text="keyword"))
        assert [m.id for m in initial.memories] == ["seed"]
        result = await c.neighbors(user_id="u", project="p", seed_ids=["seed"])
        assert [(n.memory.id, n.seed_ids, n.shared_entity_count) for n in result] == [
            ("linked", ("seed",), 1)
        ]
        assert await g.recall(MemoryQuery(user_id="u", project="p", text="keyword")) == initial
    finally:
        c.close()


async def test_foreign_records_never_influence_results_or_seeds():
    c = ctx()
    try:
        g = c.gate
        await add(g, "seed", ["a", "b"])
        await add(g, "wanted", ["a"])
        before = await c.neighbors(user_id="u", project="p", seed_ids=["seed"], limit=1)
        for i in range(12):
            await add(g, f"foreign{i:02}", ["a", "b"], user="foreign")
            await add(g, f"other{i:02}", ["a", "b"], project="other")
        # Corrupt index attribution alone cannot make a foreign source eligible.
        c.conn.execute(
            "UPDATE memory_entities SET user_id='u',project='p' WHERE memory_id='foreign00'"
        )
        c.conn.commit()
        after = await c.neighbors(user_id="u", project="p", seed_ids=["seed"], limit=1)
        assert before == after
        for identifier in ("foreign00", "other00", "absent"):
            with pytest.raises(ValueError, match="unavailable"):
                await c.neighbors(user_id="u", project="p", seed_ids=["seed", identifier])
    finally:
        c.close()


async def test_temporal_revision_before_ranking_and_limit():
    c = ctx()
    try:
        g = c.gate
        t1 = datetime(2025, 1, 1, tzinfo=UTC)
        t2 = datetime(2025, 2, 1, tzinfo=UTC)
        await add(g, "seed", ["a", "b"], created_at=t1)
        await add(g, "old", ["a", "b"], created_at=t1, source=MemorySource.USER_STATED)
        await add(
            g,
            "new",
            ["a"],
            created_at=t2,
            source=MemorySource.USER_STATED,
            author_id="u",
            revises_event_ids=["old"],
        )
        await add(g, "future", ["a", "b"], created_at=t2)
        current = await c.neighbors(
            user_id="u", project="p", seed_ids=["seed"], limit=1, effective_at=t1
        )
        assert [n.memory.id for n in current] == ["old"]
        later = await c.neighbors(
            user_id="u", project="p", seed_ids=["seed"], limit=2, effective_at=t2
        )
        assert [n.memory.id for n in later] == ["future", "new"]
        assert all(n.memory.revision_state == "active" for n in later)
        with pytest.raises(ValueError, match="unavailable"):
            await c.neighbors(user_id="u", project="p", seed_ids=["old"], effective_at=t2)
        with pytest.raises(ValueError, match="unavailable"):
            await c.neighbors(user_id="u", project="p", seed_ids=["future"], effective_at=t1)
    finally:
        c.close()


async def test_validation_and_deterministic_one_hop():
    c = ctx()
    try:
        g = c.gate
        await add(g, "s1", ["a", "b"])
        await add(g, "s2", ["a"])
        await add(g, "aa", ["a", "c"])
        await add(g, "zz", ["a", "b"])
        await add(g, "secondhop", ["c"])
        result = await c.neighbors(user_id="u", project="p", seed_ids=["s2", "s1"])
        assert [(n.memory.id, n.seed_ids, n.shared_entity_count) for n in result] == [
            ("zz", ("s1", "s2"), 2),
            ("aa", ("s1", "s2"), 1),
        ]
        for seeds in ([], ["s1"] * 9, ["s1", "s1"], [" "], ["x" * 257]):
            with pytest.raises(ValueError):
                await c.neighbors(user_id="u", project="p", seed_ids=seeds)
        for limit in (0, 9, True):
            with pytest.raises(ValueError):
                await c.neighbors(user_id="u", project="p", seed_ids=["s1"], limit=limit)
    finally:
        c.close()


async def test_named_frontier_cap_and_hidden_bridge():
    c = ctx()
    try:
        g = c.gate
        names = [f"a{i:02}" for i in range(16)]
        await add(g, "seed", [*names, "z", "ü" * 65])
        await add(g, "direct", ["a00"])
        await add(g, "late", ["z"])
        await add(g, "long", ["ü" * 65])
        await add(g, "foreign_bridge", ["a00", "secret"], user="foreign")
        await add(g, "unrelated", ["secret"])
        result = await c.neighbors(user_id="u", project="p", seed_ids=["seed"], limit=8)
        assert [n.memory.id for n in result] == ["direct"]
        # An eligible source added later can be reached; no result is cached.
        await add(g, "positive", ["a01", "a02"])
        result = await c.neighbors(user_id="u", project="p", seed_ids=["seed"], limit=8)
        assert [n.memory.id for n in result] == ["positive", "direct"]
        # No transitive traversal even through a valid result.
        assert "unrelated" not in [n.memory.id for n in result]
    finally:
        c.close()


async def test_fixture_has_no_shipping_gate_api_and_refuses_attachment():
    assert not hasattr(MemoryGate, "experimental_entity_neighbors")
    c = ctx()
    try:
        await add(c.gate, "seed", ["x"])
        c.conn.execute("ATTACH DATABASE ':memory:' AS other")
        with pytest.raises(ValueError, match="isolated in-memory fixture"):
            await c.neighbors(user_id="u", project="p", seed_ids=["seed"])
    finally:
        c.close()
