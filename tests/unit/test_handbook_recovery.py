"""A cold model may resume its index without exposing partial semantic results."""

from __future__ import annotations

import asyncio

import pytest

from morgan_brain import team_handbook
from morgan_brain.team_handbook import Chunk, HandbookIndex


class _Model:
    """Every text gets the same vector; call number *late* times out."""

    def __init__(self, *, late: int = 0, seconds: float = 0) -> None:
        self.sizes: list[int] = []
        self._late, self._seconds = late, seconds

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        self.sizes.append(len(texts))
        if len(self.sizes) == self._late:
            raise TimeoutError
        await asyncio.sleep(self._seconds)
        return [[1.0, 0.0] for _ in texts]

    async def embed(self, text: str) -> list[float]:
        return (await self.embed_batch([text]))[0]


def _index(model: _Model, sections: int) -> HandbookIndex:
    chunks = (Chunk("guide", "test", f"{i}.md", "", 1, 1, "restart") for i in range(sections))
    return HandbookIndex(tuple(chunks), model)


@pytest.mark.asyncio
async def test_cold_index_reuses_complete_batches_after_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(team_handbook, "SEMANTIC_COOLDOWN", 0)
    embedder = _Model(late=2)
    index = _index(embedder, 17)
    first = await index.search("restart", 1, prepare_if_needed=True)
    assert first["mode"] == "lexical_only"
    assert embedder.sizes == [16, 1]
    second = await index.search("restart", 1, prepare_if_needed=True)
    assert second["mode"] == "hybrid"
    assert embedder.sizes == [16, 1, 1, 1]  # Only the unfinished batch plus the query.


@pytest.mark.asyncio
async def test_one_recall_is_enough_to_build_an_index_slower_than_its_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(team_handbook, "SEMANTIC_COOLDOWN", 0)
    monkeypatch.setattr(team_handbook, "SEMANTIC_DEADLINE", 0.02)
    embedder = _Model(seconds=0.05)
    index = _index(embedder, 48)
    for _ in range(2):  # The second caller neither waits nor starts the work again.
        found = await index.search("restart", 1, prepare_if_needed=True)
        assert found["mode"] == "lexical_only"
    assert index._preparing is not None
    await index._preparing
    monkeypatch.setattr(team_handbook, "SEMANTIC_DEADLINE", 4)
    assert (await index.search("restart", 1, prepare_if_needed=True))["mode"] == "hybrid"
    assert embedder.sizes == [16, 16, 16, 1]


class _ByPath:
    def __init__(self, cosines: dict[str, float]) -> None:
        self.cosines = cosines

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        found = [self.cosines.get(text.split("\n")[0], 0.0) for text in texts]
        return [[value, (1 - value**2) ** 0.5] for value in found]

    async def embed(self, text: str) -> list[float]:
        return [1.0, 0.0]


@pytest.mark.asyncio
async def test_the_best_match_of_one_search_beats_a_middling_match_of_both() -> None:
    """Thirteenth by words and by meaning: ahead of a single first place at k=60, not at k=10."""

    def chunk(path: str, hits: int) -> Chunk:
        return Chunk("guide", "test", path, "", 1, 1, "restart " * hits + "filler " * (20 - hits))

    by_words = [chunk(f"w{i}.md", 14 - i) for i in range(12)]
    by_meaning = [chunk(f"m{i}.md", 0) for i in range(12)]
    cosines = {f"m{i}.md": 0.95 - i / 100 for i in range(12)} | {"both.md": 0.5}
    index = HandbookIndex((*by_words, *by_meaning, chunk("both.md", 1)), _ByPath(cosines))
    matches = (await index.search("restart", 25, prepare_if_needed=True))["matches"]
    assert isinstance(matches, list)
    paths = [match["path"] for match in matches]
    assert paths.index("w0.md") < paths.index("both.md")
