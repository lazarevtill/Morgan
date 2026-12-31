"""Composition root: open the one database and wire the core over it.

``build_memory_context`` is enough for every memory operation (``remember``, ``recall``,
``facts``, ``forget``) and needs no chat model. ``build_app_context`` adds the
chat client for ``ask`` and ``consolidate``. Both share one connection: every store below
lives in the same SQLite file, which is what makes ``forget()`` one transaction.
"""

from __future__ import annotations

import pathlib
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import structlog

from morgan_brain.app.chat import Chat
from morgan_brain.app.strict_context import StrictContextConfig, strict_request
from morgan_brain.config import Settings
from morgan_brain.memory.embedder import Embedder, hash_vector
from morgan_brain.memory.evidence import ScopedEvidenceReader, validate_source_schema
from morgan_brain.memory.gate import MemoryGate
from morgan_brain.memory.knowledge.consolidation import MemoryConsolidator
from morgan_brain.memory.migrations import (
    Step,
    Stores,
    pending,
    require_supported_version,
    stamp_if_new,
    upgrade,
)
from morgan_brain.memory.module import MemoryModule
from morgan_brain.memory.store import erasure, spaces, vectors
from morgan_brain.memory.store.db import open_db, open_readonly, write_transaction
from morgan_brain.memory.store.entities import EntityIndex
from morgan_brain.memory.store.episodic import EpisodicStore
from morgan_brain.memory.store.fts import FtsIndex
from morgan_brain.memory.store.history import SessionHistoryStore
from morgan_brain.memory.store.projects import ProjectStore
from morgan_brain.memory.store.spaces import EmbeddingSpaceStore
from morgan_brain.memory.store.temporal import SqliteTemporalStore
from morgan_brain.memory.store.vectors import SqliteVectorIndex
from morgan_brain.providers.factory import (
    Budget,
    build_chat_client,
    build_embedder,
    build_strict_chat_backend,
)
from morgan_brain.providers.openai_compat import OpenAICompatAdapter

log = structlog.get_logger("composition")

#: The vec0 table ``store/vectors.py`` keeps every vector in: the table of the one space a
#: database has before any second one exists.
_VECTOR_TABLE = "vec_items"


def utcnow() -> datetime:
    return datetime.now(UTC)


def sqlite_path(url: str) -> str:
    """Turn a sqlite:/// URL into a filesystem path; pass through ':memory:'."""
    return url.removeprefix("sqlite:///")


@dataclass
class MemoryContext:
    """Handles for callers that only read and write memory -- no chat model involved."""

    gate: MemoryGate
    conn: sqlite3.Connection
    history: SessionHistoryStore
    embedder: Embedder | None
    settings: Settings


@dataclass
class AppContext(MemoryContext):
    """Everything in ``MemoryContext`` plus the chat model: ``ask`` and ``consolidate``."""

    chat: Chat
    consolidator: MemoryConsolidator
    client: OpenAICompatAdapter


@dataclass
class EvidenceContext:
    """Only the existing source database and its scoped evidence gate."""

    gate: MemoryGate
    conn: sqlite3.Connection


def build_evidence_context(settings: Settings) -> EvidenceContext:
    """Bind source readers without creating, migrating or configuring a model/index."""
    path = sqlite_path(settings.temporal_db_url)
    if path == ":memory:":
        raise ValueError("Evidence reads require an existing database file")
    return open_evidence_context(pathlib.Path(path), busy_timeout_ms=settings.db_busy_timeout_ms)


def bind_evidence_gate(conn: sqlite3.Connection) -> MemoryGate:
    """Validate and bind the evidence reader to a caller-owned read-only connection."""
    require_supported_version(conn)
    validate_source_schema(conn)
    reader = ScopedEvidenceReader(
        EpisodicStore(conn, initialize=False),
        SqliteTemporalStore(conn=conn, initialize=False),
        conn=conn,
    )
    return MemoryGate(evidence_reader=reader)


def open_evidence_context(path: pathlib.Path, *, busy_timeout_ms: int = 1000) -> EvidenceContext:
    """Open an explicit existing source path without reading environment settings or secrets."""
    if not path.is_file():
        raise FileNotFoundError(f"Morgan evidence database does not exist: {path}")
    conn = open_readonly(str(path), busy_timeout_ms=busy_timeout_ms)
    try:
        gate = bind_evidence_gate(conn)
    except BaseException:
        conn.close()
        raise
    return EvidenceContext(gate=gate, conn=conn)


def migration_stores(conn: sqlite3.Connection) -> Stores:
    """The stores a migration step reads and writes, opened over *conn*.

    One place builds them, for the light steps an open runs and for ``morgan migrate``.
    """
    return Stores(episodics=EpisodicStore(conn), entities=EntityIndex(conn))


def build_memory_module(
    conn: sqlite3.Connection,
    *,
    embedder: Embedder | None,
    dim: int,
    clock: Any = utcnow,
    floor_margin: float | None = None,
    query_prefix: str = "",
) -> MemoryModule:
    """Every store over one connection, with the pending light migration steps run.

    A database with none of Morgan's tables is stamped at the code's version first, before
    any store creates one: this code writes it at the latest schema. A heavy step is left for
    ``morgan migrate``; ``build_memory_context`` then opens the gate read-only. Also the seam
    tests use with a small fake embedder.
    """
    is_new = stamp_if_new(conn)
    if is_new:
        with write_transaction(conn):
            erasure.create_schema(conn)
    stores = migration_stores(conn)
    EmbeddingSpaceStore(conn)
    ProjectStore(conn)
    module = MemoryModule(
        embedder=embedder,
        vectors=SqliteVectorIndex(conn, dim=dim),
        temporal=SqliteTemporalStore(conn=conn),
        clock=clock,
        fts=FtsIndex(conn),
        entities=stores.entities,
        episodics=stores.episodics,
        floor_margin=floor_margin,
        query_prefix=query_prefix,
    )
    upgrade(conn, stores)
    return module


def _read_only_reason(remaining: Sequence[Step]) -> str | None:
    """What every write says while steps are left after the light ones ran, or ``None``.

    Steps are left only when the next one is heavy; each is named, because ``morgan migrate``
    runs all of them, light ones queued behind a heavy step included.
    """
    if not remaining:
        return None
    count = f"{len(remaining)} step{'' if len(remaining) == 1 else 's'} pending"
    names = ", ".join(f"{s.number} {s.name}" for s in remaining)
    return f"writes are blocked until `morgan migrate` runs: {count} ({names})"


def register_the_settings_space(conn: sqlite3.Connection, settings: Settings) -> None:
    """Record the settings' model and width as the active space of a database that has none.

    A database write, no embedding: the fingerprint is left ``NULL`` for the first embedding
    call to record, once a sample of the stored vectors shows the model wrote them. The check
    is read again under the write lock, because another process may open the same fresh file
    at once, and a second active space fails on the partial unique index.

    The width recorded must be the vector table's own. The table keeps the width it was created
    at -- an open of a database waiting for ``morgan migrate`` builds every store at the width
    set then, and registers nothing -- so a setting that disagrees with it is refused, and no
    space is registered: recorded, it would pass the space-width check below while every write
    failed on the table.

    Every open of a writable database runs it, and so does ``morgan migrate`` once its wave
    has committed: migration step 6 rebuilds the vector table without registering a space,
    because a step is not given the settings that name the model.
    """
    if spaces.active(conn) is not None:
        return
    with write_transaction(conn):
        if spaces.active(conn) is not None:
            return
        width = vectors.declared_width(conn, table_name=_VECTOR_TABLE)
        if width is not None and width != settings.embedding_dim:
            raise RuntimeError(
                f"the vector table {_VECTOR_TABLE} was created {width} wide but "
                f"MORGAN_EMBEDDING_DIM is {settings.embedding_dim}, so no embedding space was "
                f"registered; set MORGAN_EMBEDDING_DIM={width} if that is the model's width, or "
                "run `morgan reembed` to write every vector again with the configured model"
            )
        space = spaces.register(
            conn,
            model=settings.embedding_model,
            dims=settings.embedding_dim,
            table_name=_VECTOR_TABLE,
            clock=utcnow,
        )
    log.info("embedding-space.registered", space_id=space.id, model=space.model, dims=space.dims)


def space_width_mismatch(space: spaces.EmbeddingSpace | None, settings: Settings) -> str | None:
    """Why a database whose active space is *space* is refused at ``MORGAN_EMBEDDING_DIM``, or
    ``None`` when there is no space or the two widths agree.

    Read from the database, never asked of the model: every vector the space holds is that
    wide, and a query or a write at the settings' width would fail against them. Every memory
    command refuses with these words (``_require_the_space_width``), and ``doctor`` prints them.
    """
    if space is None or space.dims == settings.embedding_dim:
        return None
    return (
        f"embedding space {space.id} ({space.model}) holds {space.dims}-dimensional "
        f"vectors but MORGAN_EMBEDDING_DIM is {settings.embedding_dim}; the two must "
        f"agree (set MORGAN_EMBEDDING_DIM={space.dims}, the width this database was "
        "written at, or run `morgan reembed` if the model was changed on purpose)"
    )


def _require_the_space_width(conn: sqlite3.Connection, settings: Settings) -> None:
    """Refuse a database whose active space is not ``MORGAN_EMBEDDING_DIM`` wide."""
    mismatch = space_width_mismatch(spaces.active(conn), settings)
    if mismatch is not None:
        raise RuntimeError(mismatch)


def _require_the_vector_origin(conn: sqlite3.Connection, settings: Settings) -> None:
    """Refuse to mix hash vectors and a model's in one table, before either is written.

    The hash backend registers no space, so nothing recorded says it wrote a table's vectors.
    It can be recognised: a hash vector is computed again from the memory's text. The model
    side is checked only while no space is active -- registering one over hash vectors would
    label them as the model's -- because an active space is checked by its fingerprint.
    """
    backend = settings.embedding_backend
    space = spaces.active(conn)
    if backend == "none" or (backend == "provider" and space is not None):
        return
    newest = vectors.newest_stored(conn, table_name=_VECTOR_TABLE)
    if newest is None:
        hashed = None
    else:
        text, stored = newest
        again = hash_vector(text, len(stored))
        hashed = all(abs(a - b) < 1e-6 for a, b in zip(again, stored, strict=True))
    if backend == "provider" and hashed:
        raise RuntimeError(
            "this database holds vectors of the hash backend, which mean nothing to an "
            "embedding model; run `morgan reembed` to write them with "
            f"{settings.embedding_model}, or set MORGAN_EMBEDDING_BACKEND back to hash"
        )
    if backend == "hash" and (hashed is False or (hashed is None and space is not None)):
        raise RuntimeError(
            "MORGAN_EMBEDDING_BACKEND is hash, but this database belongs to the embedding "
            f"model {space.model if space is not None else '(unrecorded)'}; hash vectors would "
            "spoil its search. To work without the model server set MORGAN_EMBEDDING_BACKEND to "
            "none: memories are kept and searched by their words"
        )


def build_memory_context(
    settings: Settings,
    *,
    budget: Budget = "interactive",
    trust_env: bool = True,
    max_response_bytes: int | None = None,
) -> MemoryContext:
    """Open the database and wire the memory core over it. Nothing is embedded.

    A writable database with no active embedding space is given the settings' model and
    width; a database waiting for ``morgan migrate`` registers nothing, and neither does the
    hash backend, which no model answers. A space whose width disagrees with the settings is
    refused here, from the database alone. The model is asked only when something is
    embedded, and its first request carries the space's check (``CheckedEmbedder``). *budget*
    is how long a failing embedding call keeps retrying: ``import`` for ``morgan import``,
    ``interactive`` for everything else. *trust_env* and *max_response_bytes* go to the
    embedder: whether it follows the environment's proxies, and the largest reply it reads.
    """
    path = sqlite_path(settings.temporal_db_url)
    if path != ":memory:":
        pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = open_db(path, busy_timeout_ms=settings.db_busy_timeout_ms)
    try:
        embedder = (
            None
            if settings.embedding_backend == "none"
            else build_embedder(
                settings,
                conn=conn,
                budget=budget,
                trust_env=trust_env,
                max_response_bytes=max_response_bytes,
            )
        )
        module = build_memory_module(
            conn,
            embedder=embedder,
            dim=settings.embedding_dim,
            floor_margin=settings.recall_floor_margin,
            query_prefix=settings.query_prefix,
        )
        read_only_reason = _read_only_reason(pending(conn))
        _require_the_vector_origin(conn, settings)
        if read_only_reason is None and settings.embedding_backend == "provider":
            register_the_settings_space(conn, settings)
        if settings.embedding_backend != "none":
            _require_the_space_width(conn, settings)
    except BaseException:
        # A refused open lets go of the file it opened.
        conn.close()
        raise
    return MemoryContext(
        gate=MemoryGate(module, read_only_reason=read_only_reason),
        conn=conn,
        history=SessionHistoryStore(conn, clock=utcnow),
        embedder=embedder,
        settings=settings,
    )


def build_app_context(settings: Settings) -> AppContext:
    strict_config = StrictContextConfig(
        total_tokens=settings.strict_context_tokens,
        output_tokens=settings.strict_context_output_tokens,
        safety_tokens=settings.strict_context_safety_tokens,
    )
    memory = build_memory_context(settings)
    try:
        client = build_chat_client(settings)
        strict_backend = build_strict_chat_backend(
            settings,
            response_format=strict_request(settings.llm_model, strict_config).response_format,
        )
    except BaseException:
        memory.conn.close()
        raise
    return AppContext(
        gate=memory.gate,
        conn=memory.conn,
        history=memory.history,
        embedder=memory.embedder,
        settings=settings,
        client=client,
        chat=Chat(
            gate=memory.gate,
            history=memory.history,
            client=client,
            model=settings.llm_model,
            clock=utcnow,
            strict_backend=strict_backend,
            strict_config=strict_config,
        ),
        consolidator=MemoryConsolidator(
            gate=memory.gate,
            client=client,
            model=settings.llm_model,
            clock=utcnow,
            json_mode=settings.llm_json_mode,
        ),
    )
