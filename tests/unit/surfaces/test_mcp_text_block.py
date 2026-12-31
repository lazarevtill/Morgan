"""Check the personal MCP adapter against synthetic SDK responses."""

from mcp.server.fastmcp import FastMCP
from mcp.types import CallToolResult, ImageContent, TextContent

from morgan_brain.surfaces.mcp_server import _CompactMCP


class _Responses(FastMCP):
    def __init__(self, response):
        self.response = response
        self.calls = []

    async def call_tool(self, name, arguments):
        self.calls.append((name, arguments))
        return self.response


class _Adapter(_CompactMCP, _Responses):
    """Supply controlled responses to the adapter's super call."""


async def test_compacts_only_text_and_preserves_sdk_pair_and_metadata():
    block = TextContent(type="text", text='{\n  "value": null\n}', _meta={"note": "fixture"})
    pair = ([block], {"value": None})
    server = _Adapter(pair)
    assert await server.call_tool("facts", {"project": "p"}) is pair
    assert server.calls == [("facts", {"project": "p"})]
    assert pair[0][0] is block
    assert block.meta == {"note": "fixture"}
    assert block.text == '{"value":null}'


async def test_writes_and_other_sdk_shapes_pass_through():
    block = TextContent(type="text", text="original")
    for name, response in (
        ("remember", ([block], {})),
        ("ask_morgan", ([block], {})),
        ("forget", ([block], {})),
        ("recall", ([], {})),
        ("recall", ([block, block], {})),
        ("recall", ([ImageContent(type="image", data="", mimeType="image/png")], {})),
        ("recall", ([block], None)),
        ("recall", ([block], {}, {})),
        ("recall", {"value": None}),
        ("recall", CallToolResult(content=[block], isError=True)),
    ):
        server = _Adapter(response)
        assert await server.call_tool(name, {}) is response
        assert block.text == "original"
