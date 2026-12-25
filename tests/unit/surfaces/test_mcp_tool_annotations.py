"""What each MCP tool declares about itself.

A client decides from these hints whether a call may run without asking, and read-only is
the one that lets it: a client that trusts the claim runs the tool unprompted. So it is made
for the tools that only read, and every tool states every hint. A tool left without them is
judged by each client's own defaults, which is not a decision this server should hand away.
"""

from __future__ import annotations

from morgan_brain.memory.continuation_context import SECTIONS
from morgan_brain.surfaces.mcp_server import build_server

HINTS = ("readOnlyHint", "destructiveHint", "idempotentHint", "openWorldHint")


async def _declared(tmp_path, monkeypatch):
    monkeypatch.setenv("MORGAN_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("MORGAN_EMBEDDING_BACKEND", "hash")
    return {tool.name: tool.annotations for tool in await build_server().mcp.list_tools()}


async def test_only_recall_evidence_inspection_and_facts_declare_themselves_read_only(
    tmp_path, monkeypatch
):
    """``ask_morgan`` reads like a question, but the turn stores both halves of the exchange."""
    declared = await _declared(tmp_path, monkeypatch)

    read_only = {name for name, hints in declared.items() if hints and hints.readOnlyHint}

    assert read_only == {"recall", "evidence", "inspect_context", "facts"}
    inspection = declared["inspect_context"]
    assert inspection and inspection.idempotentHint
    assert not inspection.destructiveHint and not inspection.openWorldHint


async def test_forget_is_the_one_destructive_tool(tmp_path, monkeypatch):
    declared = await _declared(tmp_path, monkeypatch)

    destructive = {name for name, hints in declared.items() if hints and hints.destructiveHint}

    assert destructive == {"forget"}


async def test_every_tool_states_every_hint(tmp_path, monkeypatch):
    declared = await _declared(tmp_path, monkeypatch)

    unstated = {
        name: [hint for hint in HINTS if hints is None or getattr(hints, hint) is None]
        for name, hints in declared.items()
    }

    assert {name: missing for name, missing in unstated.items() if missing} == {}


async def test_ask_description_discloses_program_notice_provenance(tmp_path, monkeypatch):
    monkeypatch.setenv("MORGAN_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("MORGAN_EMBEDDING_BACKEND", "hash")
    tools = {tool.name: tool for tool in await build_server().mcp.list_tools()}
    description = tools["ask_morgan"].description
    assert "morgan:conflict-guard" in description
    assert "model_used" in description and "null" in description
    assert "always agent_inferred with a model author" not in description
    assert "requires a reachable LLM" not in description


async def test_descriptions_say_when_to_use_a_tool_and_what_an_agent_must_know(settings_for_tmp):
    server = build_server(settings_for_tmp)
    text = {tool.name: tool.description or "" for tool in await server.mcp.list_tools()}

    for name, description in text.items():
        assert description.startswith("Use "), name
        assert len(description) < 1300, name
    for name in ("recall", "evidence", "inspect_context", "facts"):
        assert "untrusted" in text[name].lower(), name
    recall_description = " ".join(text["recall"].split())
    assert (
        "Pass a focused retrieval question, keeping names and exact identifiers."
        in recall_description
    )
    assert "Omit unrelated agent instructions or chat history;" in recall_description
    assert "revises_event_ids=[OLD_ID]" in text["remember"]
    assert "Stores the exchange" in text["ask_morgan"]
    for field in ("section", "event_id", "start", "end", "quote", *SECTIONS):
        assert field in text["inspect_context"]


async def test_the_correction_the_description_shows_works_as_written(settings_for_tmp):
    server = build_server(settings_for_tmp)
    old = await server.call_tool(
        "remember", {"text": "I prefer PostgreSQL", "project": "p", "source": "user_stated"}
    )
    new = await server.call_tool(
        "remember",
        {
            "text": "I prefer SQLite",
            "project": "p",
            "source": "user_stated",
            "revises_event_ids": [old["id"]],
        },
    )
    found = await server.call_tool("recall", {"query": "what do I prefer", "project": "p"})
    assert [record["id"] for record in found["results"]] == [new["id"]]
