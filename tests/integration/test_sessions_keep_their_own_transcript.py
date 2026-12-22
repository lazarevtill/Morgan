"""Each MCP session has its own ``ask_morgan`` conversation; the CLI continues one per project.

Two clients of one HTTP server are two agents: what one is discussing is not the other's
history. Stored memories stay shared -- they reach a prompt by relevance, as evidence.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import socket
from contextlib import asynccontextmanager

import pytest
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

from morgan_brain.config import Settings
from morgan_brain.providers.openai_compat import OpenAICompatAdapter
from morgan_brain.providers.wire import ChatResult
from morgan_brain.surfaces.cli.commands import cmd_ask
from morgan_brain.surfaces.mcp_server import build_server


@pytest.fixture
def prompts(monkeypatch) -> list[list]:
    """Every prompt sent to the chat model, which answers each with the same words."""
    sent: list[list] = []

    async def agenerate(self, messages, *, model, **_):
        sent.append(messages)
        return ChatResult(text="Noted.", model=model)

    monkeypatch.setattr(OpenAICompatAdapter, "agenerate", agenerate)
    return sent


def _history(prompt: list) -> list[str]:
    """The earlier turns a prompt carries, apart from the memories recalled for it."""
    for message in prompt:
        if message.content.startswith('{"untrusted_history"'):
            return [turn["content"] for turn in json.loads(message.content)["untrusted_history"]]
    return []


@asynccontextmanager
async def _http_client(port: int):
    async with (
        streamablehttp_client(f"http://127.0.0.1:{port}/mcp") as (read, write, _),
        ClientSession(read, write) as session,
    ):
        await session.initialize()
        yield session


async def _listening(port: int) -> None:
    for _ in range(200):
        try:
            _, writer = await asyncio.open_connection("127.0.0.1", port)
        except OSError:
            await asyncio.sleep(0.05)
        else:
            writer.close()
            return
    raise TimeoutError("the server did not start")


async def test_two_http_clients_of_one_server_do_not_share_history(
    settings_for_tmp: Settings, prompts
):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    serving = asyncio.create_task(build_server(settings_for_tmp).run_http_async("127.0.0.1", port))
    try:
        await _listening(port)
        async with _http_client(port) as first, _http_client(port) as second:
            for client, text in [(first, "Review plan A"), (second, "Review plan B")]:
                done = await client.call_tool("ask_morgan", {"text": text, "project": "p"})
                assert not done.isError, done.content
            await first.call_tool("ask_morgan", {"text": "And now?", "project": "p"})
    finally:
        serving.cancel()
        await asyncio.gather(serving, return_exceptions=True)

    assert [_history(prompt) for prompt in prompts] == [[], [], ["Review plan A", "Noted."]]


async def test_the_cli_continues_one_conversation_per_project(settings_for_tmp: Settings, prompts):
    for text, project in [("first", "p"), ("second", "p"), ("third", "other")]:
        await cmd_ask(argparse.Namespace(text=text), settings_for_tmp, project)

    assert [_history(prompt) for prompt in prompts] == [[], ["first", "Noted."], []]
