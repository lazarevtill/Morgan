"""What ``recall`` and ``facts`` bring into an agent's context is bounded, and says so.

The CLI's ``--json`` keeps every field: it is a contract other programs parse.
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime

import pytest

from morgan_brain.composition import build_memory_context
from morgan_brain.models import Memory, MemorySource, TemporalFact
from morgan_brain.surfaces.cli.commands import cmd_recall
from morgan_brain.surfaces.cli.payloads import compact_facts
from morgan_brain.surfaces.mcp_server import build_server

LONG = "harbor " * 400


async def _seed(settings, *records) -> None:
    ctx = build_memory_context(settings)
    try:
        for record in records:
            if isinstance(record, TemporalFact):
                await ctx.gate.upsert_fact(record)
            else:
                await ctx.gate.store(record)
    finally:
        ctx.conn.close()


def _memory(identity: str, content: str) -> Memory:
    return Memory(id=identity, user_id="owner", project="p", content=content, author_id="a")


def _fact(n: int, value: str = "x") -> TemporalFact:
    return TemporalFact(user_id="owner", project="p", subject=f"s{n}", predicate="is", object=value)


async def test_long_text_is_cut_visibly_and_evidence_returns_all_of_it(settings_for_tmp):
    await _seed(settings_for_tmp, _memory("long", LONG), _memory("short", "harbor mirror"))
    server = build_server(settings_for_tmp)

    found = await server.call_tool("recall", {"query": "harbor", "project": "p"})
    by_id = {record["id"]: record for record in found["results"]}

    assert by_id["long"]["truncated"] is True
    assert LONG.startswith(by_id["long"]["content"]) and len(by_id["long"]["content"]) < 1000
    assert "truncated" not in by_id["short"]
    for key in ("id", "project", "source", "author_id", "effective_at", "recorded_at"):
        assert key in by_id["short"]
    assert by_id["short"]["revision_state"] == "active"
    whole = await server.call_tool("evidence", {"ids": ["long"], "project": "p"})
    assert whole["results"][0]["content"] == LONG


async def test_compact_recall_distinguishes_zero_from_unset_confidence(settings_for_tmp):
    settings = settings_for_tmp.model_copy(update={"embedding_backend": "none"})
    facts = [
        _fact(n, "harbor").model_copy(
            update={"source": MemorySource.USER_STATED, "confidence": value}
        )
        for n, value in enumerate((0.0, 0.75))
    ]
    await _seed(settings, _memory("note", "harbor"), *facts)
    found = await build_server(settings).call_tool("recall", {"query": "harbor", "project": "p"})
    by_id = {item["id"]: item for item in found["results"]}
    assert "confidence" not in by_id["note"]
    for fact in facts:
        confidence = by_id[fact.id]["confidence"]
        assert isinstance(confidence, float) and confidence == fact.confidence


async def test_a_conflict_keeps_its_branches(settings_for_tmp):
    root = _memory("root", "harbor mirror").model_copy(
        update={"source": MemorySource.USER_STATED, "created_at": datetime(2026, 1, 1, tzinfo=UTC)}
    )
    forks = [
        root.model_copy(
            update={"id": name, "content": f"harbor {name}", "revises_event_ids": ["r"]}
        )
        for name in ("amber", "cobalt")
    ]
    await _seed(settings_for_tmp, root.model_copy(update={"id": "r"}), *forks)

    found = await build_server(settings_for_tmp).call_tool(
        "recall", {"query": "harbor", "project": "p"}
    )

    for record in found["results"]:
        assert record["revision_state"] == "conflicted"
        assert record["eligible_leaf_ids"] == ["amber", "cobalt"]
        assert (record["eligible_leaf_count"], record["revision_truncated"]) == (2, False)


@pytest.mark.parametrize("top_k", [0, 21])
async def test_top_k_is_bounded(settings_for_tmp, top_k):
    with pytest.raises(ValueError, match="top_k must be between 1 and 20"):
        await build_server(settings_for_tmp).call_tool("recall", {"query": "x", "top_k": top_k})


async def test_facts_are_bounded_with_a_count_of_the_rest(settings_for_tmp):
    await _seed(settings_for_tmp, *(_fact(n) for n in range(5)), _fact(9, LONG))
    server = build_server(settings_for_tmp)

    found = await server.call_tool("facts", {"project": "p", "limit": 2})

    assert (len(found["facts"]), found["remaining"]) == (2, 4)
    assert found["facts"][0]["subject"] == "s9" and found["facts"][0]["truncated"] is True
    assert (await server.call_tool("facts", {"project": "p"}))["remaining"] == 0


async def test_facts_limit_keeps_the_newer_instant_across_offsets(settings_for_tmp):
    ctx = build_memory_context(settings_for_tmp)
    try:
        await ctx.gate.upsert_fact(
            _fact(1), now=datetime.fromisoformat("2025-08-21T18:00:00+09:00")
        )
        await ctx.gate.upsert_fact(_fact(2, LONG), now=datetime(2025, 8, 21, 10, tzinfo=UTC))
    finally:
        ctx.conn.close()
    found = await build_server(settings_for_tmp).call_tool("facts", {"project": "p", "limit": 1})
    assert (len(found["facts"]), found["remaining"]) == (1, 1)
    newest = found["facts"][0]
    assert newest["subject"] == "s2" and newest["recorded_at"] == "2025-08-21T10:00:00+00:00"
    assert newest["truncated"] is True


def test_facts_order_preserves_ties_extreme_dates_and_original_offsets():
    times = {
        "missing": None,
        "earliest": "0001-01-01T00:00:00+14:00",
        "legacy": "2025-08-21T10:00:00",
        "same": "2025-08-21T15:45:00+05:45",
        "later": "2025-08-21T07:00:00.000001-03:00",
        "latest": "9999-12-31T23:59:59.999999-12:00",
        "also_missing": None,
    }
    rows = [{"id": key, "recorded_at": stamp, "object": "x"} for key, stamp in times.items()]
    found = compact_facts({"facts": rows}, limit=len(rows))
    expected = ["latest", "later", "legacy", "same", "earliest", "missing", "also_missing"]
    assert [f["id"] for f in found["facts"]] == expected
    assert [f.get("recorded_at") for f in found["facts"]] == [times[key] for key in expected]


def test_facts_reject_malformed_recording_time():
    with pytest.raises(ValueError):
        compact_facts({"facts": [{"recorded_at": "invalid", "object": "x"}]}, limit=1)


async def test_cli_json_keeps_every_field_and_the_whole_text(settings_for_tmp):
    await _seed(settings_for_tmp, _memory("long", LONG))
    args = argparse.Namespace(query="harbor", top_k=50, all_projects=False)

    record = (await cmd_recall(args, settings_for_tmp, "p"))["results"][0]

    assert record["content"] == LONG
    assert {"status", "importance", "origin_kind", "scope", "superseded_by"} <= record.keys()
