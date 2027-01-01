"""The local models a team configuration names, and whether a space's vectors fit them."""

from __future__ import annotations

import contextlib
import sqlite3
from collections.abc import Mapping
from pathlib import Path

from pydantic_settings import BaseSettings, PydanticBaseSettingsSource

from morgan_brain.config import Settings
from morgan_brain.memory.embedder import Embedder
from morgan_brain.memory.store import spaces as embedding_spaces
from morgan_brain.memory.store.vectors import declared_width
from morgan_brain.providers.factory import build_embedder
from morgan_brain.providers.rerank import LocalReranker
from morgan_brain.surfaces.team_config import Config
from morgan_brain.team_handbook import (
    MAX_CHUNKS,
    MAX_FILES,
    SEMANTIC_DEADLINE,
    HandbookEmbedding,
    HandbookIndex,
    load_handbooks,
)

MAX_EMBEDDING_RESPONSE = 2 * 1024 * 1024


class StoreSettings(Settings):
    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # Pydantic calls this override by keyword. Only explicit settings are authoritative.
        del settings_cls, env_settings, dotenv_settings, file_secret_settings
        return (init_settings,)


class EmbeddingMode(ValueError):
    """The space's stored vectors were not written by the configured kind of embedding."""


def require_embedding_mode(path: Path, *, dimension: int | None) -> None:
    """Keep vectors of different origin apart. *dimension* is the model's, None for hash.

    A model registers its space before it writes and the hash backend registers none, so notes
    without a registered space hold hash vectors. A swap at the same width is caught later, by
    the space's fingerprint.
    """
    with contextlib.closing(sqlite3.connect(path, timeout=0.1)) as conn:
        conn.row_factory = sqlite3.Row
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_schema")}
        space = embedding_spaces.active(conn) if "embedding_spaces" in tables else None
        if dimension is None:
            fits = space is None
        elif space is not None:
            fits = space.dims == dimension
        else:
            notes = "memories" in tables and conn.execute("SELECT 1 FROM memories").fetchone()
            fits = not notes and declared_width(conn, table_name="vec_items") in (None, dimension)
    if not fits:
        raise EmbeddingMode("The space holds vectors of another embedding backend")


def handbook_indexes(
    config: Config,
    spaces: frozenset[str],
    *,
    previous: Mapping[str, HandbookIndex] | None = None,
) -> dict[str, HandbookIndex]:
    """Read every pin again. Prior indexes must use the same embedding and reranker."""
    if not config.handbooks.keys() <= spaces:
        raise ValueError("Handbooks must be assigned to an existing space")
    if config.handbook_reranker is not None and not config.handbooks:
        raise ValueError("A handbook reranker needs handbook sources")
    if not config.handbooks and config.handbook_embedding is None:
        return {}
    if not config.handbooks or config.handbook_embedding is None:
        raise ValueError("Handbook sources and a local embedding model must be configured together")
    if (
        any(not sources for sources in config.handbooks.values())
        or sum(len(source.files) for sources in config.handbooks.values() for source in sources)
        > MAX_FILES
    ):
        raise ValueError(f"Configure between 1 and {MAX_FILES} total handbook files")
    embedder = _handbook_embedder(config.handbook_embedding)
    reranker = reranker_of(config.handbook_reranker)
    indexes = {}
    total = 0
    for space, sources in config.handbooks.items():
        chunks = load_handbooks(sources)
        total += len(chunks)
        if total > MAX_CHUNKS or not chunks:
            raise ValueError("Handbook snapshot is empty or exceeds the total section limit")
        old = previous.get(space) if previous is not None else None
        if old is not None and old.chunks == chunks:
            indexes[space] = old
        else:
            indexes[space] = HandbookIndex(chunks, embedder, reranker)
    return indexes


def reranker_of(model: HandbookEmbedding | None) -> LocalReranker | None:
    return None if model is None else LocalReranker(model.local_endpoint(), model.model)


def _handbook_embedder(model: HandbookEmbedding) -> Embedder:
    return build_embedder(
        StoreSettings(
            embedding_backend="provider",
            embedding_endpoint=model.local_endpoint(),
            embedding_model=model.model,
            # A busy CPU needs seconds for a batch of sections. One that never fits in an attempt
            # would leave the index unbuilt for good.
            embedding_timeout_seconds=SEMANTIC_DEADLINE,
            embedding_retry_budget_seconds=SEMANTIC_DEADLINE,
            embedding_unreachable_budget_seconds=0.5,
            embedding_retry_backoff_seconds=0.1,
        ),
        trust_env=False,
        max_response_bytes=MAX_EMBEDDING_RESPONSE,
    )
