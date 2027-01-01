"""``morgan reembed``: write the stored vectors again with the configured embedding model.

The only way a database changes its embedding model, and the way memories stored without a
vector get one. Nothing is searched by the new model before every vector is its own: the
vectors are collected beside the index first, the model is asked for the fingerprint strings
before and after, and one write transaction replaces the index and its embedding space
together. A failure before that transaction leaves the database as it was.

Vectors are collected in a TEMP table of this connection, which SQLite keeps in a private file
and deletes when the connection closes; it holds vectors and ids, never a memory's text.
"""

from __future__ import annotations

import math
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime

import structlog

from morgan_brain.config import Settings
from morgan_brain.memory import fingerprint
from morgan_brain.memory.embedder import Embedder
from morgan_brain.memory.store import erasure, spaces, vectors
from morgan_brain.memory.store.transactions import read_transaction, write_transaction

log = structlog.get_logger("reembed")

_TABLE = "vec_items"
#: Texts per request. Small enough for a CPU server to answer one inside an attempt timeout.
_BATCH = 16

#: Every memory with no staged row: not embedded yet, or stored since the last look.
_UNSTAGED = (
    "SELECT rowid, id, content FROM memories WHERE id NOT IN (SELECT id FROM temp.staged_vectors) "
    "ORDER BY rowid LIMIT ?"
)
_AFTER = (
    "SELECT rowid, id, content FROM memories WHERE rowid > ? AND "
    "id NOT IN (SELECT id FROM temp.staged_vectors) ORDER BY rowid LIMIT ?"
)


@dataclass(frozen=True)
class Reembedded:
    embedded: int
    kept: int
    space: spaces.EmbeddingSpace


async def reembed(
    conn: sqlite3.Connection,
    embedder: Embedder,
    settings: Settings,
    *,
    everything: bool,
    clock: Callable[[], datetime],
) -> Reembedded:
    """Give every memory a vector of the configured model. *embedder* is the unchecked adapter:
    the database may belong to another model, which is the point.

    When the model answering is the one the active space recorded, only memories without a
    vector are embedded; *everything* embeds them all regardless. Another process may store and
    forget meanwhile: what it stored is embedded before the swap, and what it forgot is not
    brought back. Rebuild staging once after erasure. A second interruption or a
    competing space replacement requires an explicit retry.
    """
    model, dims = settings.embedding_model, settings.embedding_dim
    tolerance = settings.embedding_fingerprint_tolerance
    with read_transaction(conn):
        generation = erasure.read_generation(conn)
        current = spaces.active(conn)
    reference = await _strings(embedder, dims)
    keep = (
        not everything
        and current is not None
        and _wrote(current, model, dims, reference, tolerance)
        and vectors.declared_width(conn, table_name=_TABLE) == dims
    )
    _start_staging(conn, keep=keep)
    restarted = False
    while True:
        await _stage_missing(conn, embedder, dims)
        if fingerprint.compare(await _strings(embedder, dims), reference).min_cosine < tolerance:
            raise RuntimeError(
                "the embedding server answered as a different model at the end than at the "
                "start; nothing was changed"
            )
        with write_transaction(conn):
            latest = erasure.read_generation(conn)
            if latest != generation:
                if spaces.active(conn) != current:
                    raise RuntimeError(
                        "Embedding space changed. Check the active model and retry morgan reembed."
                    )
                if restarted:
                    raise RuntimeError(
                        "Maintenance interrupted re-embedding again. Please retry morgan reembed."
                    )
            elif conn.execute(_UNSTAGED, (1,)).fetchone() is not None:
                continue
            else:
                # Stores and recalls prepared before this swap carry the old model's vector.
                erasure.advance_generation(conn)
                if not keep:
                    vectors.recreate(conn, dim=dims)
                embedded = vectors.insert_staged(conn, staged="temp.staged_vectors")
                total = int(conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0])
                if keep and current is not None:
                    space = current
                else:
                    spaces.release_table(conn, _TABLE)
                    space = spaces.register(
                        conn, model=model, dims=dims, table_name=_TABLE, clock=clock
                    )
                    spaces.record_fingerprint(conn, space.id, reference, clock=clock)
                return Reembedded(embedded=embedded, kept=total - embedded, space=space)

        # After forget, an ID can refer to new text or have lost its retained vector.
        generation = latest
        restarted = True
        _start_staging(conn, keep=keep)


def _start_staging(conn: sqlite3.Connection, *, keep: bool) -> None:
    conn.execute("DROP TABLE IF EXISTS temp.staged_vectors")
    conn.execute("CREATE TEMP TABLE staged_vectors (id TEXT PRIMARY KEY, embedding BLOB)")
    if keep:
        # A staged row without a vector: the stored one stays.
        conn.execute(
            "INSERT INTO temp.staged_vectors (id) SELECT m.id FROM vec_meta m "
            "WHERE m.rowid IN (SELECT rowid FROM vec_items)"
        )
        conn.commit()


def _wrote(
    space: spaces.EmbeddingSpace,
    model: str,
    dims: int,
    answered: list[list[float]],
    tolerance: float,
) -> bool:
    """Whether the model that gave *answered* is the one *space* recorded."""
    if space.model != model or space.dims != dims or space.fingerprint is None:
        return False
    recorded = spaces.unpack(space.fingerprint, dims=dims)
    return fingerprint.compare(answered, recorded).min_cosine >= tolerance


async def _stage_missing(conn: sqlite3.Connection, embedder: Embedder, dims: int) -> None:
    done = 0
    after = 0
    expected: tuple[int, int] | None = None
    while True:
        with read_transaction(conn):
            # Forget can recycle rowids. Check other connections and allow only our TEMP inserts.
            version = int(conn.execute("PRAGMA main.data_version").fetchone()[0])
            rows = []
            if expected == (version, conn.total_changes):
                rows = conn.execute(_AFTER, (after, _BATCH)).fetchall()
            if not rows:
                rows = conn.execute(_UNSTAGED, (_BATCH,)).fetchall()
            if not rows:
                return
            after = rows[-1]["rowid"]
            expected = version, conn.total_changes + len(rows)
        try:
            answered = await _embed(embedder, [str(r["content"]) for r in rows], dims)
        except Exception as exc:
            raise RuntimeError(
                f"stopped at memories {rows[0]['id']} to {rows[-1]['id']}; nothing was "
                f"changed: {exc}"
            ) from exc
        conn.executemany(
            "INSERT INTO temp.staged_vectors (id, embedding) VALUES (?, ?)",
            [(r["id"], vectors.pack(v)) for r, v in zip(rows, answered, strict=True)],
        )
        conn.commit()
        done += len(rows)
        log.info("reembed.progress", embedded=done)


async def _strings(embedder: Embedder, dims: int) -> list[list[float]]:
    return await _embed(embedder, list(fingerprint.STRINGS), dims)


async def _embed(embedder: Embedder, texts: list[str], dims: int) -> list[list[float]]:
    """One vector per text, each *dims* wide with a direction; anything else raises."""
    answered = await embedder.embed_batch(texts)
    if len(answered) != len(texts):
        raise ValueError(f"the model answered {len(answered)} vectors for {len(texts)} texts")
    for vector in answered:
        if len(vector) != dims:
            raise ValueError(
                f"the model answers {len(vector)}-dimensional vectors but MORGAN_EMBEDDING_DIM "
                f"is {dims}"
            )
        norm = math.hypot(*vector)
        if not math.isfinite(norm) or norm == 0.0:
            raise ValueError("the model answered a vector with no direction")
    return answered
