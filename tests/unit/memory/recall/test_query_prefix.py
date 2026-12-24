"""The instruction a retrieval model expects goes before a question, and before nothing stored."""

from __future__ import annotations

import pytest

from morgan_brain import composition
from morgan_brain.composition import build_memory_context
from morgan_brain.config import Settings
from morgan_brain.memory.embedder import FakeEmbedder
from morgan_brain.models import Memory, MemoryQuery, MemorySource

QWEN = (
    "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"
)


class RecordingEmbedder(FakeEmbedder):
    def __init__(self) -> None:
        super().__init__(dim=16)
        self.asked: list[str] = []

    async def embed(self, text: str) -> list[float]:
        self.asked.append(text)
        return await super().embed(text)


@pytest.mark.parametrize(
    ("model", "prefix"),
    [
        ("qwen3-embedding:0.6b", QWEN),
        ("Qwen/Qwen3-Embedding-0.6B", QWEN),
        ("qwen3-embedding:8b", QWEN),
        ("Qwen/Qwen3-Embedding-8B", QWEN),
        # The same family and the same documented instruction, but never measured with it.
        ("Qwen/Qwen3-Embedding-4B", ""),
        # Names no size, so it may be one that was not measured.
        ("qwen3-embedding", ""),
        ("mxbai-embed-large", ""),
        ("bge-m3", ""),
    ],
)
def test_only_a_model_measured_to_gain_from_its_prefix_brings_it(model, prefix):
    assert Settings(embedding_model=model).query_prefix == prefix


def test_the_default_model_is_one_measured_with_its_prefix():
    assert Settings().query_prefix == QWEN


@pytest.mark.parametrize("own", ["", "search_query: "])
def test_the_owners_prefix_replaces_the_models_and_empty_turns_it_off(own):
    settings = Settings(embedding_model="qwen3-embedding:0.6b", embedding_query_prefix=own)
    assert settings.query_prefix == own


def test_the_hash_stub_is_no_model_and_brings_no_prefix():
    # Identical texts share a hash vector; a prefix on one side would part them.
    settings = Settings(embedding_backend="hash", embedding_model="qwen3-embedding:0.6b")
    assert settings.query_prefix == ""


def test_a_floor_keeps_the_bare_questions_it_was_fitted_on_until_the_owner_sets_a_prefix():
    # The instruction moves every margin, so it would silently loosen a floor fitted without it.
    fitted = {"embedding_model": "qwen3-embedding:0.6b", "recall_floor_margin": 0.11}
    assert Settings(**fitted).query_prefix == ""
    assert Settings(**fitted, embedding_query_prefix=QWEN).query_prefix == QWEN


async def test_recall_prefixes_the_question_and_a_stored_memory_is_embedded_as_written(
    tmp_path, monkeypatch
):
    embedder = RecordingEmbedder()
    monkeypatch.setattr(composition, "build_embedder", lambda *_, **__: embedder)
    ctx = build_memory_context(
        Settings(
            data_dir=str(tmp_path),
            embedding_backend="hash",
            embedding_dim=16,
            embedding_query_prefix="ask: ",
        )
    )
    try:
        await ctx.gate.store(
            Memory(
                user_id="u",
                project="p",
                content="the pager is in the drawer",
                source=MemorySource.USER_STATED,
            )
        )
        await ctx.gate.recall(MemoryQuery(user_id="u", project="p", text="where is the pager?"))
    finally:
        ctx.conn.close()

    assert embedder.asked == ["the pager is in the drawer", "ask: where is the pager?"]
