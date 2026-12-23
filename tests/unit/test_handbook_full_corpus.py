"""Guard offline runner scoring against the bounded production implementation."""

from __future__ import annotations

import runpy
from pathlib import Path

import pytest

from morgan_brain.team_handbook import RRF_K, Chunk, HandbookIndex

np = pytest.importorskip("numpy")
pytest.importorskip("onnxruntime")
pytest.importorskip("tokenizers")
RUNNER = runpy.run_path(
    str(Path(__file__).resolve().parents[2] / "examples/team-memory/handbook_full_corpus.py")
)


class LookupEmbedder:
    def __init__(self, vectors: dict[str, list[float]]) -> None:
        self.vectors = vectors

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [self.vectors[value] for value in texts]

    async def embed(self, text: str) -> list[float]:
        return self.vectors[text]


@pytest.mark.asyncio
async def test_full_corpus_scoring_matches_service_on_small_corpus() -> None:
    query = {"restart guide": [0.8, 0.6], "OPS-142": [0.6, 0.8], "OPS-999": [0.0, 1.0]}
    chunks = tuple(
        Chunk("guide", "hash", path, "", 1, 1, text)
        for path, text in (
            ("a.md", "Restart daemon; OPS-142 is the alert."),
            ("b.md", "Restart guide for OPS-1420."),
            ("c.md", "A runbook for the daemon."),
            ("d.md", "A different reference."),
        )
    )
    matrix = [[0.6, 0.8], [0.8, 0.6], [0.0, 1.0], [-1.0, 0.0]]
    embedder = LookupEmbedder(
        dict(zip((chunk.searchable for chunk in chunks), matrix, strict=True)) | query
    )
    one = HandbookIndex(chunks, embedder)
    two = HandbookIndex(chunks, embedder)
    await two.prepare()
    lexical = RUNNER["OfflineLexical"]([chunk.searchable for chunk in chunks])
    for value, vector in query.items():
        scores, exact = lexical.rank(value)
        lexical_ranks = RUNNER["positive_ranks"](scores, 0)
        semantic_ranks = RUNNER["positive_ranks"](np.asarray(matrix) @ vector, 0.2)
        for index, ranks in ((one, (lexical_ranks,)), (two, (lexical_ranks, semantic_ranks))):
            expected = [chunk["path"] for chunk in (await index.search(value, 10))["matches"]]
            actual = [chunks[i].path for i in RUNNER["fused"](value, exact, *ranks, k=RRF_K)]
            assert actual == expected


def test_missing_ground_truth_remains_a_miss() -> None:
    hit1, hit3, hit10, ndcg, recall, reciprocal = RUNNER["score"](
        {"good": 1, "missing-from-corpus": 1}, ["unjudged", "good"]
    )
    assert (hit1, hit3, hit10, recall, reciprocal) == (0.0, 1.0, 1.0, 0.5, 0.5)
    assert 0 < ndcg < 1
    assert RUNNER["score"]({"missing-from-corpus": 1}, ["unjudged"]) == (0.0,) * 6
