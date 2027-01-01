"""CLI and MCP facts use the same explicit instant for a historical listing."""

from datetime import UTC, datetime

import pytest
from mcp.shared.memory import create_connected_server_and_client_session

from morgan_brain.composition import build_memory_context
from morgan_brain.models import TemporalFact
from morgan_brain.surfaces.cli.__main__ import build_parser
from morgan_brain.surfaces.cli.commands import cmd_facts
from morgan_brain.surfaces.cli.render import RENDERERS
from morgan_brain.surfaces.mcp_server import build_server


async def test_facts_cutoff_at_replacement_on_both_surfaces(settings_for_tmp):
    settings = settings_for_tmp.model_copy(update={"embedding_backend": "none"})
    ctx = build_memory_context(settings)
    try:
        for day, drink in ((1, "tea"), (2, "coffee")):
            await ctx.gate.upsert_fact(
                TemporalFact(
                    id=drink,
                    user_id=settings.owner_user_id,
                    subject="user",
                    predicate="prefers",
                    object=drink,
                    source="user_stated",
                ),
                now=datetime(2026, 1, day, tzinfo=UTC),
            )
    finally:
        ctx.conn.close()

    parser = build_parser()
    async with create_connected_server_and_client_session(build_server(settings).mcp) as client:
        for instant, expected in (
            ("2025-12-31T23:59:59Z", []),
            ("2026-01-01T23:59:59.999999Z", ["tea"]),
            ("2026-01-02T00:00:00Z", ["coffee"]),
            ("2026-01-02T00:00:00.000001Z", ["coffee"]),
            ("2026-01-02T02:00:00+02:00", ["coffee"]),
        ):
            args = parser.parse_args(["facts", "--effective-at", instant])
            cli = await cmd_facts(args, settings, "personal")
            result = await client.call_tool("facts", {"effective_at": instant})
            assert not result.isError
            label = datetime.fromisoformat(instant).isoformat()
            for payload in (cli, result.structuredContent):
                assert payload["effective_at"] == label
                assert [fact["id"] for fact in payload["facts"]] == expected
            assert label in RENDERERS["facts"](cli)

        current = await client.call_tool("facts", {})
        assert not current.isError and "effective_at" not in current.structuredContent
    args = parser.parse_args(["facts", "--subject", "absent"])
    default = await cmd_facts(args, settings, "personal")
    assert default == {"project": "personal", "all_projects": False, "facts": []}
    assert RENDERERS["facts"](default) == (
        "No currently-valid facts (project='personal', all_projects=False)."
    )


@pytest.mark.parametrize(
    "instant", ["", " ", "bad", "2026-01-01T00:00:00", "2026-01-01T00:00:00." + "1" * 44 + "Z"]
)
async def test_facts_rejects_invalid_cutoff_before_opening(settings_for_tmp, monkeypatch, instant):
    def unexpected(settings):
        pytest.fail("Invalid facts request opened storage")

    monkeypatch.setattr("morgan_brain.surfaces.cli.commands.build_memory_context", unexpected)
    args = build_parser().parse_args(["facts", "--effective-at", instant])
    with pytest.raises(ValueError, match="effective_at"):
        await cmd_facts(args, settings_for_tmp, "personal")
    with pytest.raises(ValueError, match="effective_at"):
        await build_server(settings_for_tmp).call_tool("facts", {"effective_at": instant})
