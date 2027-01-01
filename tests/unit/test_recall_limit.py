"""A negative recall limit must never become an unbounded search."""

import json
from unittest.mock import AsyncMock, patch

import pytest
from pydantic import ValidationError

from morgan_brain.memory.gate import MemoryGate
from morgan_brain.models import MemoryQuery
from morgan_brain.surfaces.cli import __main__ as cli
from morgan_brain.surfaces.cli import commands


def test_query_requires_a_nonnegative_count_without_the_mcp_ceiling():
    assert MemoryQuery(user_id="owner", text="tea").top_k == 8
    for count in (0, 1, 21, 100):
        assert MemoryQuery(user_id="owner", text="tea", top_k=count).top_k == count
    with pytest.raises(ValidationError) as error:
        MemoryQuery(user_id="owner", text="tea", top_k=-1)
    assert error.value.errors()[0]["loc"] == ("top_k",)


async def test_gate_refuses_a_modified_count_before_dispatch():
    store = AsyncMock()
    query = MemoryQuery(user_id="owner", text="tea")
    query.top_k = -1
    with pytest.raises(ValueError, match="top_k"):
        await MemoryGate(store).recall(query)
    store.recall.assert_not_called()


@pytest.mark.parametrize("args", [["--top-k", "-1"], ["--top-k=-2", "--json"]])
def test_cli_refuses_negative_count_before_opening_memory(
    args, capsys, tmp_path, monkeypatch, settings_for_tmp
):
    monkeypatch.chdir(tmp_path)
    with (
        patch.object(cli, "settings_for", return_value=settings_for_tmp),
        patch.object(commands, "build_memory_context", side_effect=AssertionError) as build,
    ):
        assert cli.main(["recall", "tea", *args]) == 1
    build.assert_not_called()
    out, err = capsys.readouterr()
    message = "--top-k must be 0 or greater"
    if "--json" in args:
        assert not err and json.loads(out) == {"error": message}
    else:
        assert not out and err.strip() == f"error: {message}"
