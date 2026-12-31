"""Exercise the serialization harness with synthetic values and no tool requests."""

import pytest
from mcp.server.fastmcp import FastMCP
from mcp.types import CallToolResult, TextContent
from pydantic_core import to_json

from tests.benchmarks import mcp_text_cost as cost


class Example(FastMCP):
    async def call_tool(self, name, arguments):
        blocks, obj = await super().call_tool(name, arguments)
        blocks[0].text = to_json(obj).decode()
        return blocks, obj


def report(head, indent):
    value = {"z": [' \\ "  Привет\n', None], "a": False}
    block = TextContent(type="text", text=to_json(value, indent=indent).decode())
    result = CallToolResult(content=[block], structuredContent=value)
    text = result.model_dump_json(by_alias=True, exclude_none=True)
    return {
        "split": "dev",
        "head": head,
        "schema": cost.capture.SCHEMA,
        "controls": 8,
        "rows": [
            {"fixture": i, "tool": t, "size": n, "result": text}
            for i in range(16)
            for t, maximum in cost.sizes.TOOLS.items()
            for n in (1, maximum)
        ],
    }


async def test_preflight(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="override"):
        cost.converters(FastMCP)
    arms = cost.converters(Example)
    old, new = report(cost.capture.BASE, 2), report("a" * 40, None)
    inputs = (arms, [old, new], "dev", new["head"])
    groups = await cost.prepare(*inputs)
    assert list(groups) == list(cost.capture.TOOLS)
    assert all(len(cases) == 32 for cases in groups.values())
    with pytest.raises(ValueError, match="Replay differed"):
        await cost.prepare(arms[::-1], *inputs[1:])
    new["rows"][0]["result"] = old["rows"][0]["result"]
    with pytest.raises(ValueError, match="rendering"):
        await cost.prepare(*inputs)
    new["rows"].reverse()
    with pytest.raises(ValueError, match="order"):
        await cost.prepare(*inputs)


async def test_schedule(monkeypatch):
    calls = []

    async def fake_block(arm, groups, passes):
        calls.append((arm, passes))

    monkeypatch.setattr(cost, "block", fake_block)
    await cost.measure("AB", {})
    assert calls[:8] == [(arm, 1) for arm in "AAAABBBB"]
    assert calls[8:] == [(arm, 16) for arm in "ABBA" * 6]


def test_both_medians_and_interval_guard():
    def decision(old, new):
        pairs = [
            {"baseline": {"all": a}, "candidate": {"all": b}} for a, b in zip(old, new, strict=True)
        ]
        return cost.summarize(pairs, "all", 1)["decision"]

    assert decision([100] * 12, [110] * 12) == "pass"
    assert decision([100] * 12, [95] * 7 + [120] * 5) == "defer"
    # The median paired ratio is 1, while the ratio of medians is 1.5.
    assert decision([100] * 7 + [900] * 5, [100] * 5 + [150] * 2 + [900] * 5) == "stop"
    # Only the paired ratio vetoes this panel.
    a = [100] * 5 + [200] * 2 + [900] * 5
    b = [120] * 5 + [240] * 2 + [100] * 5
    assert decision(a, b) == "stop"
