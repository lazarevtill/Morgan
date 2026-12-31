"""Exercise one off-panel synthetic fixture and its protocol controls."""

import json

import pytest

from tests.benchmarks import mcp_text


async def test_scoped_mcp_responses(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    fixture = mcp_text.Fixture(91, 15)
    digest, rows = await mcp_text.collect(fixture, tmp_path, check_controls=True)
    assert len(digest) == 64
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


def test_order_and_type_checks():
    assert mcp_text.compact({"b": True, "a": None}) != mcp_text.compact({"a": None, "b": True})
    assert mcp_text.compact({"a": 1}) != mcp_text.compact({"a": True})
    with pytest.raises(ValueError, match="Duplicate"):
        mcp_text.unique([("a", False), ("a", True)])
