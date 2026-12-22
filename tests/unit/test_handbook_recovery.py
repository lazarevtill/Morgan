"""A cold model may resume its index without exposing partial semantic results."""

from __future__ import annotations

import pytest

from morgan_brain import team_handbook
from morgan_brain.team_handbook import Chunk, HandbookIndex


class _LateSecondBatch:
    def __init__(self) -> None:
        self.sizes: list[int] = []

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        self.sizes.append(len(texts))
        if len(self.sizes) == 2:
            raise TimeoutError
        return [[1.0, 0.0] for _ in texts]

    async def embed(self, text: str) -> list[float]:
        return (await self.embed_batch([text]))[0]


@pytest.mark.asyncio
async def test_cold_index_reuses_complete_batches_after_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(team_handbook, "SEMANTIC_COOLDOWN", 0)
    embedder = _LateSecondBatch()
    chunks = tuple(Chunk("guide", "test", f"{i}.md", "", 1, 1, "restart") for i in range(17))
    index = HandbookIndex(chunks, embedder)
    first = await index.search("restart", 1, prepare_if_needed=True)
    assert first["mode"] == "lexical_only"
    assert embedder.sizes == [16, 1]
    second = await index.search("restart", 1, prepare_if_needed=True)
    assert second["mode"] == "hybrid"
    assert embedder.sizes == [16, 1, 1, 1]  # Only the unfinished batch plus the query.
