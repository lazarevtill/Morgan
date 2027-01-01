"""Exercise the read converter with independent synthetic FastMCP tools."""

from typing import Annotated

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.tools import Tool
from mcp.shared.memory import create_connected_server_and_client_session
from mcp.types import CallToolResult
from pydantic import WithJsonSchema

from morgan_brain.surfaces.mcp_server import _ReadMetadata


def test_unstructured_wrapped_and_explicit_results_keep_sdk_conversion():
    def untyped():
        return {"message": "no schema"}

    def wrapped() -> dict[int, str]:
        return {1: "wrapped"}

    def explicit() -> CallToolResult:
        return CallToolResult(content=[], isError=True)

    for fn in (untyped, wrapped, explicit):
        original = Tool.from_function(fn).fn_metadata
        reader = _ReadMetadata.model_validate(original, from_attributes=True)
        assert reader.convert_result(fn()) == original.convert_result(fn())


async def test_read_conversion_preserves_both_output_checks_and_tool_errors():
    # The integer type is checked by Pydantic. Only the final JSON Schema has a minimum.
    def count(
        case: str,
    ) -> dict[str, Annotated[int, WithJsonSchema({"type": "integer", "minimum": 2})]]:
        return {"value": {"invalid": "wrong type", "small": 1, "valid": 2}[case]}

    tool = Tool.from_function(count)
    tool.fn_metadata = _ReadMetadata.model_validate(tool.fn_metadata, from_attributes=True)
    async with create_connected_server_and_client_session(FastMCP(tools=[tool])) as session:
        invalid = await session.call_tool("count", {"case": "invalid"})
        small = await session.call_tool("count", {"case": "small"})
        valid = await session.call_tool("count", {"case": "valid"})
    assert invalid.isError and invalid.structuredContent is None
    assert "Error executing tool count" in invalid.content[0].text
    assert small.isError and small.structuredContent is None
    assert "Output validation error" in small.content[0].text
    assert not valid.isError and valid.structuredContent == {"value": 2}
    assert valid.content[0].text == '{"value":2}'
