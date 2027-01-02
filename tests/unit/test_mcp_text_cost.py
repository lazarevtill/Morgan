"""Exercise the serialization harness with synthetic values and no tool requests."""

from types import SimpleNamespace
from typing import Any

import pytest
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.tools import Tool
from mcp.server.fastmcp.utilities.func_metadata import FuncMetadata
from mcp.types import CallToolResult, TextContent
from pydantic_core import to_json

from tests.benchmarks import mcp_text_cost as cost


class Example(FuncMetadata):
    def convert_result(self, value):
        return [TextContent(type="text", text=to_json(value).decode())], value


def server(metadata=Example):
    def dictionary() -> dict[str, Any]:
        raise RuntimeError("Benchmark called a handler")

    tools = []
    dispatch = dict.fromkeys(cost.capture.TOOLS, dictionary)
    for name in dispatch:
        tool = Tool.from_function(dictionary, name=name, annotations=cost.TOOL_ANNOTATIONS[name])
        changed = metadata(**dict(tool.fn_metadata))
        tools.append(tool.model_copy(update={"fn_metadata": changed}))
    return SimpleNamespace(mcp=FastMCP("synthetic", tools=tools), _dispatch=dispatch)


def report(head, indent):
    value = {"z": [' \\ "  Привет\n', None], "a": False}
    block = TextContent(type="text", text=to_json(value, indent=indent).decode())
    result = CallToolResult(content=[block], structuredContent=value)
    text = result.model_dump_json(by_alias=True, exclude_none=True)
    return {
        "split": "dev",
        "head": head,
        "schema": cost.capture.SCHEMA,
        "discovery": cost.capture.DISCOVERY,
        "controls": 8,
        "probes": [
            [tool, error, "empty" if error else value, "refusal" if error else text]
            for tool in cost.capture.TOOLS
            for error in (False, True)
        ],
        "rows": [
            {"fixture": i, "tool": t, "size": n, "result": text}
            for i in range(16)
            for t, maximum in cost.sizes.TOOLS.items()
            for n in (1, maximum)
        ],
    }


def test_distinct_converters_on_same_handler(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="distinct"):
        cost.converters(server(FuncMetadata))
    mismatched = server()
    mismatched._dispatch["recall"] = report
    with pytest.raises(ValueError, match="registration"):
        cost.converters(mismatched)


def test_preflight(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    arms = cost.converters(server())
    old, new = report(cost.capture.BASE, 2), report("a" * 40, None)
    inputs = (arms, [old, new], "dev", new["head"])
    groups = cost.prepare(*inputs)
    assert list(groups) == list(cost.capture.TOOLS)
    assert all(len(cases) == 32 for cases in groups.values())
    with pytest.raises(ValueError, match="Replay differed"):
        cost.prepare(arms[::-1], *inputs[1:])
    new["probes"][1][3] = "changed"
    with pytest.raises(ValueError, match="refusal"):
        cost.prepare(*inputs)
    new["probes"][1][3] = "refusal"
    old["rows"].reverse()
    new["rows"].reverse()
    with pytest.raises(ValueError, match="order"):
        cost.prepare(*inputs)
    new["rows"][0]["result"] = old["rows"][0]["result"]
    with pytest.raises(ValueError, match="changed result"):
        cost.prepare(*inputs)


def test_schedule(monkeypatch):
    calls = []

    def fake_block(arm, groups, passes):
        calls.append((arm, passes))

    monkeypatch.setattr(cost, "block", fake_block)
    cost.measure("AB", {})
    assert calls[:8] == [(arm, 1) for arm in "AAAABBBB"]
    assert calls[8:] == [(arm, 16) for arm in "ABBA" * 6]


def test_block_keeps_each_tool_together(monkeypatch):
    ticks = iter((10, 30, 37, 67))
    seen = []
    monkeypatch.setattr(cost, "perf_counter_ns", lambda: next(ticks))
    monkeypatch.setattr(cost, "render", lambda fn, obj: seen.append((fn, obj)))
    arm = {"facts": "a", "recall": "b"}
    elapsed = cost.block(arm, {"facts": [1, 8], "recall": [2]}, 2)
    assert seen == [("a", 1), ("a", 8)] * 2 + [("b", 2)] * 2
    assert elapsed == {"facts": 20, "recall": 30, "all": 50}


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
