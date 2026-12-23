"""A bounded model stream cannot associate replies with the wrong input."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

import httpx
import pytest

from morgan_brain.providers.embeddings import OpenAICompatEmbedder, RetryBudget


class _TrackedStream(httpx.AsyncByteStream):
    def __init__(self, *chunks: bytes) -> None:
        self.chunks = chunks
        self.read = 0
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self.chunks:
            self.read += 1
            yield chunk

    async def aclose(self) -> None:
        self.closed = True


async def _consume(
    stream: _TrackedStream, *, limit: int, headers: dict[str, str] | None = None
) -> list[list[float]]:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["accept-encoding"] == "identity"
        return httpx.Response(200, headers=headers, stream=stream)

    embedder = OpenAICompatEmbedder(
        "http://127.0.0.1:1234/v1",
        "fixture",
        budget=RetryBudget(1, 1, 0.1, 0.2, 1),
        setting="fixture",
        key_setting="fixture",
        max_response_bytes=limit,
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        return await embedder._attempt(client, ["first", "second"], timeout=1, connect_timeout=1)


def _reply(indices: list[object]) -> bytes:
    return json.dumps(
        {"data": [{"index": index, "embedding": [i, 0.0]} for i, index in enumerate(indices)]}
    ).encode()


@pytest.mark.asyncio
async def test_ordered_by_unique_indices_under_the_cap() -> None:
    payload = _reply([1, 0])
    stream = _TrackedStream(payload[:12], payload[12:])
    assert await _consume(stream, limit=len(payload)) == [[1, 0], [0, 0]]
    assert stream.read == 2
    assert stream.closed


@pytest.mark.parametrize("indices", [[0, 0], [0], [0, 2], [-1, 0], [False, 1], [0.0, 1]])
@pytest.mark.asyncio
async def test_missing_duplicate_and_invalid_indices_are_rejected(indices: list[object]) -> None:
    stream = _TrackedStream(_reply(indices))
    with pytest.raises(ValueError, match=r"embedding input index|requested batch"):
        await _consume(stream, limit=256)
    assert stream.closed


@pytest.mark.parametrize("length", [None, "30"])
@pytest.mark.asyncio
async def test_read_stops_at_the_byte_cap_with_or_without_a_header(length: str | None) -> None:
    stream = _TrackedStream(b"one ", b"two ", b"not read")
    headers = None if length is None else {"Content-Length": length}
    with pytest.raises(ValueError, match="byte limit"):
        await _consume(stream, limit=6, headers=headers)
    assert stream.read == (2 if length is None else 0)
    assert stream.closed


@pytest.mark.asyncio
async def test_unsupported_content_encoding_is_never_read() -> None:
    stream = _TrackedStream(b"ordinary fixture")
    with pytest.raises(ValueError, match="identity-coded"):
        await _consume(stream, limit=256, headers={"Content-Encoding": "gzip"})
    assert stream.read == 0
    assert stream.closed
