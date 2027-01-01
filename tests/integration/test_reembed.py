"""Changing the embedding model, and working without one.

A database keeps the model its vectors were written with until ``morgan reembed`` replaces
every vector at once. Memories stored with no model configured are found by their words, and
get their vectors the same way.
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import UTC, datetime
from pathlib import Path

import pytest

from morgan_brain.composition import build_memory_context, sqlite_path
from morgan_brain.config import Settings
from morgan_brain.memory import fingerprint, snapshot
from morgan_brain.memory import reembed as reembed_module
from morgan_brain.memory.embedder import FakeEmbedder
from morgan_brain.memory.store.db import open_db
from morgan_brain.memory.store.vectors import pack
from morgan_brain.models import Memory, MemoryQuery
from morgan_brain.providers.wire import EmbeddingSpaceMismatch
from morgan_brain.surfaces.cli.commands import cmd_forget
from morgan_brain.surfaces.cli.maintenance import cmd_reembed
from tests.fakes import _unit_vector, counting_model_server, model_server


def _settings(tmp_path: Path, url: str = "http://embed.invalid/v1", **kwargs: object) -> Settings:
    values: dict[str, object] = {
        "data_dir": str(tmp_path / "data"),
        "snapshot_dir": str(tmp_path / "snapshots"),
        "embedding_endpoint": url,
        "embedding_model": "first",
        "embedding_dim": 8,
        **kwargs,
    }
    return Settings(**values)


async def _store(settings: Settings, *texts: str) -> list[str]:
    ctx = build_memory_context(settings)
    try:
        return [
            await ctx.gate.store(Memory(user_id=settings.owner_user_id, project="p", content=text))
            for text in texts
        ]
    finally:
        ctx.conn.close()


async def _recall(settings: Settings, text: str):
    ctx = build_memory_context(settings)
    try:
        return await ctx.gate.recall(
            MemoryQuery(user_id=settings.owner_user_id, project="p", text=text, top_k=1)
        )
    finally:
        ctx.conn.close()


async def _reembed(settings: Settings, *, everything: bool = False) -> dict[str, object]:
    return await cmd_reembed(argparse.Namespace(all=everything), settings, "p")


def _is_file(path: str) -> bool:
    return Path(path).is_file()


def _vectors(settings: Settings) -> dict[str, bytes]:
    conn = open_db(sqlite_path(settings.temporal_db_url))
    try:
        return {
            r["id"]: r["embedding"]
            for r in conn.execute(
                "SELECT m.id, v.embedding FROM vec_items v JOIN vec_meta m ON m.rowid = v.rowid"
            )
        }
    finally:
        conn.close()


async def test_a_model_of_another_width_replaces_the_first_behind_a_snapshot(tmp_path):
    with model_server(embedding_dim=8) as url:
        ids = await _store(_settings(tmp_path, url), "the harbor closes", "a kettle boils")
    with model_server(embedding_dim=16) as url:
        second = _settings(tmp_path, url, embedding_model="second", embedding_dim=16)
        with pytest.raises(RuntimeError, match="morgan reembed"):
            build_memory_context(second)

        result = await _reembed(second)

        assert (result["embedded"], result["kept"], result["dims"]) == (2, 0, 16)
        assert _is_file(str(result["snapshot"]))
        assert {len(v) for v in _vectors(second).values()} == {16 * 4}
        # Identical text has an identical vector, so only the vector search can put it first.
        assert [m.id for m in (await _recall(second, "a kettle boils")).memories] == [ids[1]]


async def test_a_run_that_fails_leaves_the_vectors_as_they_were(tmp_path, monkeypatch):
    with model_server(embedding_dim=8) as url:
        first = _settings(tmp_path, url)
        await _store(first, "one", "two")
        before = _vectors(first)
        original = reembed_module._strings
        answers = 0

        async def another_model_at_the_end(embedder, dims):
            nonlocal answers
            answers += 1
            vectors = await original(embedder, dims)
            return vectors if answers == 1 else [[-x for x in v] for v in vectors]

        monkeypatch.setattr(reembed_module, "_strings", another_model_at_the_end)
        with pytest.raises(RuntimeError, match="different model"):
            await _reembed(first, everything=True)
        assert _vectors(first) == before


async def test_without_a_model_memories_are_kept_and_found_by_words_then_get_vectors(tmp_path):
    with counting_model_server(embedding_dim=8) as (url, calls):
        none = _settings(tmp_path, url, embedding_backend="none")
        [first, _] = await _store(none, "the harbor closes at nine", "a kettle boils")
        found = await _recall(none, "harbor")
        assert ([m.id for m in found.memories], found.reason) == ([first], "keyword_only")
        assert calls.total == 0
        assert _vectors(none) == {}

        with_model = _settings(tmp_path, url)
        assert (await _reembed(with_model))["embedded"] == 2
        [third] = await _store(with_model, "stored with the model")
        [fourth] = await _store(none, "stored while the model is away")
        kept = _vectors(with_model)
        assert set(kept) == {first, _, third}

        # The same model: only the memory without a vector is sent.
        result = await _reembed(with_model)
        assert (result["embedded"], result["kept"]) == (1, 3)
        after = _vectors(with_model)
        assert set(after) == {*kept, fourth}
        assert all(after[i] == kept[i] for i in kept)


async def test_memories_stored_and_forgotten_during_the_run_are_neither_lost_nor_revived(
    tmp_path, monkeypatch
):
    with model_server(embedding_dim=8) as url:
        settings = _settings(tmp_path, url)
        await _store(settings, "stays")
        ctx = build_memory_context(settings)
        gone = await ctx.gate.store(
            Memory(user_id=settings.owner_user_id, project="gone", content="forgotten meanwhile")
        )
        original = reembed_module._stage_missing
        late: list[str] = []

        async def others_write_after_the_first_pass(conn, embedder, dims):
            await original(conn, embedder, dims)
            if not late:
                late.append(
                    await ctx.gate.store(
                        Memory(user_id=settings.owner_user_id, project="p", content="late")
                    )
                )
                await ctx.gate.forget(user_id=settings.owner_user_id, project="gone")

        monkeypatch.setattr(reembed_module, "_stage_missing", others_write_after_the_first_pass)
        try:
            await _reembed(settings, everything=True)
        finally:
            ctx.conn.close()
        stored = _vectors(settings)
        assert late[0] in stored and gone not in stored and len(stored) == 2


def _after_staging(monkeypatch, *actions):
    stage = reembed_module._stage_missing
    pending = iter(actions)

    async def interrupt(conn, embedder, dims):
        await stage(conn, embedder, dims)
        if action := next(pending, None):
            assert not conn.in_transaction
            await action()

    monkeypatch.setattr(reembed_module, "_stage_missing", interrupt)


@pytest.mark.parametrize("everything", [True, False])
async def test_reimported_id_invalidates_staged_vectors_and_retained_ids(
    tmp_path, monkeypatch, everything
):
    with model_server(embedding_dim=8) as url:
        settings = _settings(tmp_path, url)
        [ident] = await _store(settings, "old text")
        none = _settings(tmp_path, url, embedding_backend="none")
        replacement = Memory(id=ident, user_id=none.owner_user_id, project="p", content="new text")

        async def replace():
            await cmd_forget(argparse.Namespace(all_projects=False), none, "p")
            writer = build_memory_context(none)
            try:
                await writer.gate.store(replacement)
            finally:
                writer.conn.close()

        _after_staging(monkeypatch, replace)
        result = await _reembed(settings, everything=everything)
        assert _vectors(settings) == {ident: pack(_unit_vector(replacement.content, 8))}
        assert (result["embedded"], result["kept"]) == (1, 0)


async def test_backfill_refuses_a_concurrent_space_change(tmp_path, monkeypatch):
    with model_server(embedding_dim=8) as url:
        first = _settings(tmp_path, url)
        second = _settings(tmp_path, url, embedding_model="second")
        await _store(first, "same width")
        _after_staging(monkeypatch, lambda: _reembed(second, everything=True))
        with pytest.raises(RuntimeError, match=r"space changed.*retry"):
            await _reembed(first)
        assert (await _reembed(second))["kept"] == 1


async def test_two_invalidations_require_an_explicit_retry(tmp_path, monkeypatch):
    with model_server(embedding_dim=8) as url:
        settings = _settings(tmp_path, url)
        none = _settings(tmp_path, url, embedding_backend="none")
        await _store(none, "still pending")

        async def invalidate():
            await cmd_forget(argparse.Namespace(all_projects=False), none, "empty")

        _after_staging(monkeypatch, invalidate, invalidate)
        with pytest.raises(RuntimeError, match=r"again.*retry"):
            await _reembed(settings)
        assert _vectors(settings) == {}
        assert (await _reembed(settings))["embedded"] == 1


async def test_a_memory_embedded_by_the_old_model_cannot_land_after_the_swap(tmp_path):
    with model_server(embedding_dim=8) as url:
        settings = _settings(tmp_path, url)
        await _store(settings, "first")
        ctx = build_memory_context(settings)
        module = ctx.gate._store
        original = module._embedder.embed

        async def the_swap_happens_while_this_text_is_embedded(text: str) -> list[float]:
            vector = await original(text)
            await _reembed(settings, everything=True)
            return vector

        module._embedder.embed = the_swap_happens_while_this_text_is_embedded
        try:
            with pytest.raises(RuntimeError):
                await ctx.gate.store(
                    Memory(user_id=settings.owner_user_id, project="p", content="second")
                )
        finally:
            ctx.conn.close()
        assert len(_vectors(settings)) == 1


async def test_hash_vectors_and_a_models_are_never_mixed(tmp_path):
    with model_server(embedding_dim=8) as url:
        model = _settings(tmp_path / "model", url)
        await _store(model, "by the model")
        with pytest.raises(RuntimeError, match="set MORGAN_EMBEDDING_BACKEND to none"):
            build_memory_context(_settings(tmp_path / "model", url, embedding_backend="hash"))

        hashed = _settings(tmp_path / "hash", url, embedding_backend="hash")
        await _store(hashed, "by the hash")
        with pytest.raises(RuntimeError, match="hash backend"):
            build_memory_context(_settings(tmp_path / "hash", url))
        # The refusal registered nothing, so the hash backend still opens it.
        build_memory_context(hashed).conn.close()

        assert (await _reembed(_settings(tmp_path / "hash", url)))["embedded"] == 1
        found = await _recall(_settings(tmp_path / "hash", url), "by the hash")
        assert len(found.memories) == 1


def test_the_fingerprint_is_the_new_models(tmp_path):
    with model_server(embedding_dim=8) as url:
        settings = _settings(tmp_path, url)
        asyncio.run(_store(settings, "x"))
        asyncio.run(_reembed(settings, everything=True))
    conn = open_db(sqlite_path(settings.temporal_db_url))
    try:
        [space] = conn.execute("SELECT * FROM embedding_spaces").fetchall()
    finally:
        conn.close()
    assert space["status"] == "active"
    assert len(space["fingerprint"]) == len(fingerprint.STRINGS) * 8 * 4


@pytest.mark.parametrize("width", [8, 16])
async def test_a_recall_overtaken_by_a_reembed_never_searches_with_the_old_vector(tmp_path, width):
    with model_server(embedding_dim=8) as url, model_server(embedding_dim=width) as new_url:
        first = _settings(tmp_path, url)
        await _store(first, "the harbor mirror is stale")
        ctx = build_memory_context(first)
        try:
            query = MemoryQuery(user_id=first.owner_user_id, project="p", text="harbor", top_k=1)
            await ctx.gate.recall(query)  # The process has proven its model.
            embed, asked = ctx.embedder.embed, []

            async def overtaken(text: str) -> list[float]:
                vector = await embed(text)
                asked.append(text)
                if len(asked) == 1:
                    new = _settings(tmp_path, new_url, embedding_dim=width)
                    await _reembed(new, everything=True)
                return vector

            ctx.embedder.embed = overtaken
            if width == 8:
                [found] = (await ctx.gate.recall(query)).memories
                assert found.content == "the harbor mirror is stale"
                assert asked == ["harbor", "harbor"]
            else:
                with pytest.raises(EmbeddingSpaceMismatch):
                    await ctx.gate.recall(query)
        finally:
            ctx.conn.close()


@pytest.mark.parametrize("separate", [True, False])
async def test_staging_seeks_between_batches_but_restarts_after_rowid_reuse(tmp_path, separate):
    settings = _settings(tmp_path, embedding_backend="none")
    before = [f"old {i}" for i in range(16)]
    after = [f"new {i}" for i in range(17)]
    await _store(settings, *before)
    snapshot.take(
        sqlite_path(settings.temporal_db_url),
        into=Path(settings.snapshot_dir),
        reason="forget",
        clock=lambda: datetime.now(UTC),
    )
    ctx = build_memory_context(settings)
    writer = build_memory_context(settings) if separate else ctx
    owner = settings.owner_user_id
    calls, statements = [], []

    class Interrupted(FakeEmbedder):
        async def embed_batch(self, texts):
            assert not ctx.conn.in_transaction
            calls.append(texts)
            if len(calls) == 1:
                await writer.gate.forget(user_id=owner, project="p")
                for text in after:
                    await writer.gate.store(Memory(user_id=owner, project="p", content=text))
            return await super().embed_batch(texts)

    try:
        reembed_module._start_staging(ctx.conn, keep=False)
        ctx.conn.set_trace_callback(statements.append)
        await reembed_module._stage_missing(ctx.conn, Interrupted(8), 8)
    finally:
        if separate:
            writer.conn.close()
        ctx.conn.close()
    assert calls == [before, after[:16], after[16:]]
    assert any("rowid > 16" in sql for sql in statements)
