"""Finite historical imports cannot silently change present or overlap history."""

from datetime import UTC, datetime, timedelta, timezone

import pytest

from morgan_brain.composition import build_memory_module
from morgan_brain.memory.embedder import FakeEmbedder
from morgan_brain.memory.errors import HistoricalIntervalConflict
from morgan_brain.memory.gate import MemoryGate
from morgan_brain.memory.store.db import open_db
from morgan_brain.models import MemorySource, TemporalFact

NOW = datetime(2026, 12, 1, tzinfo=UTC)
DAY = timedelta(days=1)


def source(identity, *, start, end=None, project="personal", owner="owner", value="fixture"):
    return TemporalFact(
        id=identity,
        user_id=owner,
        project=project,
        subject="user",
        predicate="preferred_drink",
        object=value,
        source=MemorySource.USER_STATED,
        valid_from=start,
        valid_to=end,
    )


@pytest.fixture
def stack(tmp_path):
    conn = open_db(str(tmp_path / "history.db"))
    gate = MemoryGate(
        build_memory_module(conn, embedder=FakeEmbedder(dim=4), dim=4, clock=lambda: NOW)
    )
    yield conn, gate
    conn.close()


async def fact_ids(gate, when, *, project="personal", owner="owner"):
    return [
        fact.id
        for fact in await gate.current_facts(user_id=owner, project=project, effective_at=when)
    ]


async def test_disjoint_historical_backfill_preserves_committed_head(stack):
    _, gate = stack
    await gate.upsert_fact(source("current", start=NOW - 2 * DAY))
    await gate.upsert_fact(source("history", start=NOW - 5 * DAY, end=NOW - 3 * DAY))
    assert await fact_ids(gate, NOW) == ["current"]
    assert await fact_ids(gate, NOW - 4 * DAY) == ["history"]
    assert await fact_ids(gate, NOW - 3 * DAY) == []
    evidence = await gate.evidence(
        user_id="owner", project="personal", evidence_ids=["current", "history"]
    )
    records = {r.id: r for r in evidence.records}
    assert records["current"].valid_to is None and records["current"].superseded_by is None
    assert records["history"].valid_to == NOW - 3 * DAY


@pytest.mark.parametrize("days", [(-6, -5), (-5, -3), (-2, -1), (-7, -8), (-7, -7)])
async def test_overlapping_or_empty_history_is_refused_atomically(stack, days):
    conn, gate = stack
    await gate.upsert_fact(source("older", start=NOW - 9 * DAY, end=NOW - 4 * DAY))
    await gate.upsert_fact(source("current", start=NOW - 2 * DAY))
    before = conn.serialize()
    # The first two overlap the older interval; the third overlaps the head.
    # The remaining two are malformed or zero-length.
    with pytest.raises(ValueError):
        await gate.upsert_fact(
            source("ambiguous", start=NOW + days[0] * DAY, end=NOW + days[1] * DAY)
        )
    assert conn.serialize() == before
    assert await fact_ids(gate, NOW) == ["current"]


async def test_an_ended_fact_without_a_start_cannot_close_the_current_one(stack):
    conn, gate = stack
    await gate.upsert_fact(source("current", start=NOW - 2 * DAY))
    before = conn.serialize()
    with pytest.raises(HistoricalIntervalConflict):
        await gate.upsert_fact(source("ended", start=None, end=NOW - 3 * DAY))
    assert conn.serialize() == before
    assert await fact_ids(gate, NOW) == ["current"]


@pytest.mark.parametrize("order", [(0, 1, 2), (2, 0, 1), (1, 2, 0)])
async def test_boundary_disjoint_history_in_any_ingestion_order(stack, order):
    _, gate = stack
    await gate.upsert_fact(source("current", start=NOW - DAY))
    bounds = [(-4, -3), (-3, -2), (-2, -1)]
    for i in order:
        start, end = bounds[i]
        # Mix UTC and offset representations; adjacency uses effective UTC instants.
        await gate.upsert_fact(
            source(
                f"old-{i}",
                start=NOW + start * DAY,
                end=(NOW + end * DAY).astimezone(timezone(timedelta(hours=3))),
            )
        )
    for i, (start, _) in enumerate(bounds):
        assert await fact_ids(gate, NOW + start * DAY) == [f"old-{i}"]
    assert await fact_ids(gate, NOW - DAY) == ["current"]
    assert await fact_ids(gate, NOW) == ["current"]


async def test_independent_owner_and_project_histories_are_not_overlap_constraints(stack):
    _, gate = stack
    start, end = NOW - 3 * DAY, NOW - DAY
    await gate.upsert_fact(source("main", start=start, end=end))
    await gate.upsert_fact(source("other-project", start=start, end=end, project="other"))
    await gate.upsert_fact(source("other-owner", start=start, end=end, owner="other"))
    assert await fact_ids(gate, NOW - 2 * DAY) == ["main"]
    assert await fact_ids(gate, NOW - 2 * DAY, project="other") == ["other-project"]
    assert await fact_ids(gate, NOW - 2 * DAY, owner="other") == ["other-owner"]
