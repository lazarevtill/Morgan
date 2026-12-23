"""``include_personal`` searches one named project and ``personal``, and nothing else."""

from __future__ import annotations

import argparse

import pytest

from morgan_brain.composition import build_memory_context
from morgan_brain.models import Memory, MemorySource, TemporalFact
from morgan_brain.surfaces.cli.__main__ import build_parser
from morgan_brain.surfaces.cli.commands import cmd_recall
from morgan_brain.surfaces.mcp_server import build_server


@pytest.fixture
async def server(settings_for_tmp):
    ctx = build_memory_context(settings_for_tmp)
    try:
        for project in ("harbor", "personal", "other"):
            await ctx.gate.store(
                Memory(id=project, user_id="owner", project=project, content="answer style note")
            )
            await ctx.gate.upsert_fact(
                TemporalFact(
                    user_id="owner",
                    project=project,
                    subject="answer",
                    predicate="style",
                    object=f"brief in {project}",
                    source=MemorySource.USER_STATED,
                )
            )
    finally:
        ctx.conn.close()
    return build_server(settings_for_tmp)


async def test_both_scopes_are_searched_and_named_and_no_other_is(server):
    query = {"query": "answer style", "project": "harbor"}

    alone = await server.call_tool("recall", query)
    both = await server.call_tool("recall", {**query, "include_personal": True})

    assert {r["project"] for r in alone["results"]} == {"harbor"}
    assert len(both["results"]) == 4 and both["include_personal"] is True
    assert {(r["project"], r["kind"]) for r in both["results"]} == {
        (project, kind) for project in ("harbor", "personal") for kind in ("episodic", "semantic")
    }


async def test_a_superseded_personal_memory_stays_out(server, settings_for_tmp):
    ctx = build_memory_context(settings_for_tmp)
    try:
        for identity, parents in [("old", []), ("new", ["old"])]:
            await ctx.gate.store(
                Memory(
                    id=identity,
                    user_id="owner",
                    content=f"answer style {identity}",
                    source=MemorySource.USER_STATED,
                    author_id="owner",
                    created_at="2026-01-01T00:00:00Z",
                    revises_event_ids=parents,
                )
            )
    finally:
        ctx.conn.close()

    found = await server.call_tool(
        "recall", {"query": "answer style", "project": "harbor", "include_personal": True}
    )
    ids = {r["id"] for r in found["results"]}
    assert "new" in ids and "old" not in ids


async def test_it_is_refused_beside_all_projects(settings_for_tmp):
    args = argparse.Namespace(query="x", top_k=8, all_projects=True, include_personal=True)
    with pytest.raises(ValueError, match="include_personal"):
        await cmd_recall(args, settings_for_tmp, "harbor")
    assert build_parser().parse_args(["recall", "x", "--include-personal"]).include_personal


@pytest.mark.parametrize("scope", [{}, {"project": ""}, {"project": "p", "all_projects": True}])
async def test_mcp_forget_needs_one_explicit_scope(server, scope):
    with pytest.raises(ValueError, match="exactly one of project or all_projects"):
        await server.call_tool("forget", scope)
    kept = await server.call_tool("recall", {"query": "answer", "all_projects": True})
    assert "personal" in {r["project"] for r in kept["results"]}
