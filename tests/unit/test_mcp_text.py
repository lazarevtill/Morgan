"""Exercise one off-panel synthetic fixture and its protocol controls."""

import json

import pytest

from tests.benchmarks import mcp_text


async def test_scoped_mcp_responses(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    fixture = mcp_text.Fixture(91, 15)
    digest, rows, discovery, probes = await mcp_text.collect(fixture, tmp_path, check_controls=True)
    assert len(digest) == len(discovery) == 64
    assert [(t, error) for t, error, _, _ in probes] == [
        (tool, error) for tool in mcp_text.TOOLS for error in (False, True)
    ]
    assert [(r["tool"], r["size"]) for r in rows] == [
        ("facts", 1),
        ("facts", 8),
        ("recall", 1),
        ("recall", 8),
        ("evidence", 1),
        ("evidence", 4),
        ("inspect_context", 1),
        ("inspect_context", 4),
    ]
    for row in rows:
        result = json.loads(row["result"])
        assert result["isError"] is False
        assert result["structuredContent"] == json.loads(result["content"][0]["text"])
    event = json.loads(rows[4]["result"])["structuredContent"]["results"][0]
    assert len(event["content"]) == 1000 and event["instruction_like"] is True
    assert "valid_to" in event and event["valid_to"] is None


def test_source_lengths_off_panel():
    for index in range(16):
        fixture = mcp_text.Fixture(91, index)
        sizes = sorted(map(len, fixture.events.values()))
        if index & 2:
            assert sizes == [160] * 11 + [1000]
            assert len(fixture.events[fixture.anchor]) == 1000
        else:
            assert sizes == [60] * 12


def test_order_and_type_checks():
    assert mcp_text.compact({"b": True, "a": None}) != mcp_text.compact({"a": None, "b": True})
    assert mcp_text.compact({"a": 1}) != mcp_text.compact({"a": True})
    with pytest.raises(ValueError, match="Duplicate"):
        mcp_text.unique([("a", False), ("a", True)])
