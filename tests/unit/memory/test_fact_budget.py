"""Facts must never crowd episodic memory out of recall.

`recall` prepended every currently-valid fact, unranked, ahead of the fused episodics and
then truncated to top_k. Once a project held top_k facts, no episodic memory could be
returned at all, however well it matched -- and `current_facts` has no limit, so the fact
count only grows as consolidation runs. The probe harness stores no facts, so the
measurement could never see it.

The evidence says the union is right and the eviction is not: verbatim episodics beat
extracted artifacts on both LoCoMo and LongMemEval, and the most heavily structured
retrieval path in the published comparisons regressed on raw-utterance questions.
"""

from __future__ import annotations

from contextlib import closing
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from morgan_brain.composition import build_memory_module
from morgan_brain.memory import module
from morgan_brain.memory.embedder import FakeEmbedder
from morgan_brain.memory.gate import MemoryGate
from morgan_brain.memory.store.db import open_db
from morgan_brain.models import Memory, MemoryKind, MemoryQuery, MemorySource, TemporalFact


@pytest.fixture
def gate(tmp_path):
    conn = open_db(str(tmp_path / "morgan.db"))
    return MemoryGate(build_memory_module(conn=conn, embedder=FakeEmbedder(dim=16), dim=16))


async def _add_facts(gate: MemoryGate, n: int, *, subject: str = "unrelated") -> None:
    for i in range(n):
        await gate.upsert_fact(
            TemporalFact(
                user_id="u",
                project="p",
                subject=f"{subject}{i}",
                predicate="is",
                object=f"value{i}",
                source=MemorySource.USER_STATED,
            )
        )


async def test_an_exactly_matching_memory_survives_a_project_full_of_facts(gate):
    await gate.store(
        Memory(
            user_id="u",
            project="p",
            kind=MemoryKind.EPISODIC,
            content="the harbor mirror blocked the deploy",
            source=MemorySource.USER_STATED,
        )
    )
    await _add_facts(gate, 12)

    found = (
        await gate.recall(MemoryQuery(user_id="u", project="p", text="harbor", top_k=8))
    ).memories

    assert any("harbor" in m.content for m in found), [m.content for m in found]


async def test_facts_still_fill_the_window_when_there_is_little_else(gate):
    """The budget reserves room for episodics; it must not waste it when none exist."""
    await _add_facts(gate, 12)

    found = (
        await gate.recall(MemoryQuery(user_id="u", project="p", text="unrelated values", top_k=8))
    ).memories

    assert len(found) == 8


async def test_only_facts_placed_beside_episodics_are_projected(gate):
    await _add_facts(gate, 3)
    await _add_facts(gate, 3, subject="mirror")
    await gate.upsert_fact(
        TemporalFact(
            id="legacy",
            user_id="u",
            project="p",
            subject="harbor",
            predicate="mirror_status",
            object="stale",
            source=MemorySource.AGENT_INFERRED,
        )
    )
    await gate.store(Memory(id="note", user_id="u", project="p", content="mirror status"))
    with patch.object(module, "fact_memory", wraps=module.fact_memory) as project:
        found = await gate.recall(
            MemoryQuery(user_id="u", project="p", text="mirror status", top_k=2)
        )
    assert [call.args[0].id for call in project.call_args_list] == ["legacy"]
    fact, note = found.memories
    assert note.id == "note"
    assert fact.content == "harbor mirror status stale"
    assert fact.support_state == "unsupported"
    exact = await gate.evidence(user_id="u", project="p", evidence_ids=["legacy"])
    assert exact.records == [fact]


async def test_nonmatching_current_fact_still_requires_valid_confidence():
    with closing(open_db(":memory:")) as conn:
        gate = MemoryGate(build_memory_module(conn, embedder=None, dim=16))
        await _add_facts(gate, 1, subject="harbor")
        await _add_facts(gate, 1)
        conn.execute("UPDATE facts SET confidence=1.5 WHERE subject='unrelated0'")
        conn.commit()
        with pytest.raises(ValidationError, match="confidence"):
            await gate.recall(MemoryQuery(user_id="u", project="p", text="harbor", top_k=1))


async def test_a_fact_sharing_no_content_word_is_never_placed(gate):
    """One fact and one memory: the budget is not exceeded, and the fact is still not about it."""
    await gate.upsert_fact(
        TemporalFact(
            user_id="u",
            project="p",
            subject="editor",
            predicate="is",
            object="helix",
            source=MemorySource.USER_STATED,
        )
    )
    deploy = Memory(
        user_id="u", project="p", content="the release goes out on Monday", source="user_stated"
    )
    await gate.store(deploy)

    for query, top_k in [("when is the release?", 1), ("when is the release?", 8)]:
        found = await gate.recall(MemoryQuery(user_id="u", project="p", text=query, top_k=top_k))
        assert [m.id for m in found.memories] == [deploy.id]


async def test_an_inflected_word_still_finds_its_fact(gate):
    await gate.upsert_fact(
        TemporalFact(
            user_id="u",
            project="p",
            subject="owner",
            predicate="lives_in",
            object="Берлине",
            source=MemorySource.USER_STATED,
        )
    )
    for query in ("Where do I live?", "Берлин"):
        found = await gate.recall(MemoryQuery(user_id="u", project="p", text=query, top_k=8))
        assert len(found.memories) == 1, query


@pytest.mark.parametrize(("stored", "query"), [("López", "Lo\u0301pez"), ("Lo\u0301pez", "López")])
async def test_fact_matching_preserves_the_original_spelling(gate, stored, query):
    for name in (stored, "pez", "Lopez", "\uff2cópez"):
        await gate.upsert_fact(
            TemporalFact(
                user_id="u",
                project="p",
                subject=name,
                predicate="is",
                object="listed",
                source=MemorySource.USER_STATED,
            )
        )

    for text, expected in ((query, stored), ("pez", "pez")):
        found = await gate.recall(MemoryQuery(user_id="u", project="p", text=text, top_k=8))
        assert [hit.content for hit in found.memories] == [f"{expected} is listed"]


async def test_the_facts_that_survive_the_budget_are_the_ones_the_query_asked_about(gate):
    """Cutting the fact block by arbitrary order would drop the relevant fact as readily as
    an irrelevant one, trading one silent failure for another."""
    # Subjects chosen to sort and insert ahead of the relevant one, so a cut that keeps
    # whichever facts happen to come first drops exactly the fact the query asked for.
    await _add_facts(gate, 12, subject="aaa")
    await gate.upsert_fact(
        TemporalFact(
            user_id="u",
            project="p",
            subject="harbor",
            predicate="mirror_state",
            object="stale",
            source=MemorySource.USER_STATED,
        )
    )
    for i in range(8):
        await gate.store(
            Memory(
                user_id="u",
                project="p",
                kind=MemoryKind.EPISODIC,
                content=f"an unrelated note number {i}",
                source=MemorySource.USER_STATED,
            )
        )

    found = (
        await gate.recall(MemoryQuery(user_id="u", project="p", text="harbor", top_k=8))
    ).memories

    facts = [m.content for m in found if m.kind is MemoryKind.SEMANTIC]
    assert any("harbor" in c for c in facts), facts
