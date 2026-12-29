"""Synthetic declared dependency closure; no policy or content mutations."""

from __future__ import annotations

from contextlib import closing
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from morgan_brain.composition import build_memory_module
from morgan_brain.memory.embedder import FakeEmbedder
from morgan_brain.memory.gate import MemoryGate
from morgan_brain.memory.store.db import open_db
from morgan_brain.memory.store.episodic import EpisodicStore
from morgan_brain.memory.store.temporal import SqliteTemporalStore
from morgan_brain.models import Memory, MemoryQuery, MemorySource, Scope, TemporalFact
from morgan_brain.team_artifacts import PREFIX, TeamArtifact
from morgan_brain.team_withdrawal_graph import DependencyInventory, review_closure
from morgan_brain.team_withdrawal_types import WithdrawalConflict, WithdrawalScope

SCOPE = WithdrawalScope(deployment="a" * 32, space_id="b" * 32)
NOW = datetime(2026, 11, 1, tzinfo=UTC)


def event(
    identity: str,
    *,
    parents: list[str] | None = None,
    root: str | None = None,
    content: str = "Orion note",
) -> Memory:
    return Memory(
        id=identity,
        user_id="team",
        project="platform",
        content=content,
        source=MemorySource.USER_STATED,
        scope=Scope.SHARED,
        author_id="fixture",
        created_at=NOW,
        revises_event_ids=parents or [],
        revision_root_id=root,
    )


def fact(
    identity: str, *, support: list[str] | None = None, successor: str | None = None
) -> TemporalFact:
    return TemporalFact(
        id=identity,
        user_id="team",
        project="platform",
        subject="Orion",
        predicate="launch",
        object="Friday",
        source=MemorySource.AGENT_INFERRED,
        support_event_ids=support or [],
        superseded_by=successor,
    )


def artifact(identity: str, *sources: str) -> Memory:
    return event(
        identity,
        content=TeamArtifact(
            kind="distill",
            title="Planning",
            text="Orion summary",
            origin="fixture",
            source_ids=list(sources),
        ).encode(),
    )


def inventory(events: list[Memory], facts: list[TemporalFact] | None = None) -> DependencyInventory:
    facts = facts or []
    return DependencyInventory(SCOPE, "platform", events, facts, len(events), len(facts))


def test_revision_family_and_transitive_dependent_closure_is_deterministic() -> None:
    source = event("source")
    left = event("left", parents=["source"], root="source")
    right = event("right", parents=["source"], root="source")
    direct = artifact("direct", "left")
    indirect = artifact("indirect", "direct")
    linked_fact = fact("fact-old", support=["source"], successor="fact-new")
    newer_fact = fact("fact-new", support=["right"])
    from_fact = artifact("fact-derived", "fact-new")
    unrelated = event("unrelated", content="Orion summary")
    events = [source, left, right, direct, indirect, from_fact, unrelated]
    facts = [linked_fact, newer_fact]
    graph = inventory(events, facts)
    result = review_closure(graph, ["right"])
    assert set(result.affected_ids) == {row.id for row in [*events, *facts]} - {"unrelated"}
    reversed_result = review_closure(inventory(events[::-1], facts[::-1]), ["right"])
    assert result == reversed_result
    assert review_closure(graph, ["left"]).affected_ids == result.affected_ids
    extended = review_closure(graph, ["right", "unrelated"])
    assert set(extended.affected_ids) == set(result.affected_ids) | {"unrelated"}
    assert extended.inventory_sha256 == result.inventory_sha256
    assert extended.preview_sha256 != result.preview_sha256
    foreign = replace(graph, scope=WithdrawalScope(deployment="a" * 32, space_id="c" * 32))
    assert review_closure(foreign, ["right"]).preview_sha256 != result.preview_sha256


@pytest.mark.parametrize(
    "events,facts",
    [
        ([event("a"), artifact("b", "missing")], []),
        ([event("a"), event("a")], []),
        ([event("a")], [fact("a", support=["a"])]),
        ([event("a"), artifact("b", "b")], []),
        ([artifact("a", "b"), artifact("b", "a")], []),
        ([event("a"), event("b", parents=["missing"], root="a")], []),
        ([event("a"), event("b", parents=["a"], root="b")], []),
        ([event("a"), event("b").model_copy(update={"project": "elsewhere"})], []),
        ([event("a"), event("b").model_copy(update={"revision_truncated": True})], []),
        ([event("a"), event("b", content=PREFIX + "not-json")], []),
        ([event("a"), event("b", content="morgan-artifact-v2\n{}")], []),
        ([event("a")], [fact("f", support=["missing"])]),
        ([event("a")], [fact("f")]),
        ([event("a")], [fact("f", support=["a"], successor="missing")]),
        (
            [event("a")],
            [fact("f", support=["a"], successor="g"), fact("g", support=["a"], successor="f")],
        ),
    ],
)
def test_incomplete_or_invalid_graph_refuses_even_if_unrelated(
    events: list[Memory], facts: list[TemporalFact]
) -> None:
    with pytest.raises(WithdrawalConflict):
        review_closure(inventory(events, facts), ["a"])


def test_invalid_selection_counts_and_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    graph = inventory([event("a"), artifact("b", "a")])
    for requested in ([], ["a", "a"], ["missing"]):
        with pytest.raises(WithdrawalConflict):
            review_closure(graph, requested)
    with pytest.raises(WithdrawalConflict):
        review_closure(replace(graph, event_count=3), ["a"])
    monkeypatch.setattr("morgan_brain.team_withdrawal_graph.MAX_LINKS", 0)
    with pytest.raises(WithdrawalConflict):
        review_closure(graph, ["a"])
    monkeypatch.setattr("morgan_brain.team_withdrawal_graph.MAX_RECORDS", 1)
    with pytest.raises(WithdrawalConflict):
        review_closure(graph, ["a"])


async def test_real_sqlite_declared_records_and_ordinary_recall_are_unchanged(
    tmp_path: Path,
) -> None:
    path = tmp_path / "notes.db"
    with closing(open_db(str(path))) as conn:
        gate = MemoryGate(
            build_memory_module(conn, embedder=FakeEmbedder(dim=4), dim=4, clock=lambda: NOW)
        )
        source = event("source", content="Orion launches Thursday")
        await gate.store(source)
        derived = artifact("direct", "source")
        await gate.store(derived)
        await gate.store(artifact("indirect", "direct"))
        await gate.upsert_fact(fact("fact", support=["source"]))
        correction = event("correction", parents=["source"], content="Orion launches Friday")
        correction.created_at = NOW + timedelta(days=1)
        await gate.store(correction)
        await gate.store(event("unrelated", content="Mercury release"))
        # Extract raw persisted rows through the actual existing store types.
        episodic = EpisodicStore(conn, initialize=False)
        temporal = SqliteTemporalStore(conn=conn, initialize=False)
        events = [
            episodic.get(i, user_id="team", project="platform")
            for i in ("source", "direct", "indirect", "correction", "unrelated")
        ]
        stored_fact = await temporal.get_fact("fact", user_id="team", project="platform")
        assert stored_fact is not None and all(row is not None for row in events)
        before = conn.total_changes
        saved = review_closure(
            inventory([row for row in events if row is not None], [stored_fact]), ["source"]
        )
        assert set(saved.affected_ids) == {"source", "direct", "indirect", "fact", "correction"}
        recalled = await gate.recall(
            MemoryQuery(
                user_id="team",
                project="platform",
                text="Orion",
                keyword_only=True,
                effective_at=NOW + timedelta(days=1),
            )
        )
        assert "correction" in {row.id for row in recalled.memories}
        assert "source" not in {row.id for row in recalled.memories}
        assert conn.total_changes == before
    persisted = path.read_bytes()
    with closing(open_db(str(path))) as conn:
        # The helper's work is metadata only; opening existing raw data is separate.
        assert conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 5
    assert path.read_bytes() == persisted


def test_large_declared_graph_keeps_unrelated_records_out() -> None:
    source = event("source")
    linked = [artifact("derived-0", "source")]
    for i in range(1, 256):
        linked.append(artifact(f"derived-{i}", f"derived-{i - 1}"))
    unrelated = [event(f"unrelated-{i}") for i in range(4096)]
    graph = inventory([source, *linked, *unrelated])
    expected = {source.id, *(row.id for row in linked)}
    assert set(review_closure(graph, ["source"]).affected_ids) == expected
    assert set(review_closure(graph, ["source", "unrelated-0"]).affected_ids) == expected | {
        "unrelated-0"
    }


def test_declaration_digest_does_not_claim_content_identity() -> None:
    first = event("source", content="Original fictional statement")
    other = first.model_copy(update={"content": "Different fictional statement"})
    # This is a declaration digest, not a hash of original content bytes.
    assert review_closure(inventory([first]), ["source"]) == review_closure(
        inventory([other]), ["source"]
    )
