"""Durable episodic records -- the rehydration source that in-process dicts used to be.

Every stored ``Memory`` (kind, source, entities, importance -- the full record, not the
subset that used to ride along in a vector-index payload) is persisted here so recall can
rebuild it after a restart or from a second process sharing the same database file.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from typing import TYPE_CHECKING, Any

from morgan_brain.memory.store.tables import Erasure, project_tables
from morgan_brain.memory.store.transactions import write_transaction
from morgan_brain.models import PERSONAL_PROJECT, Entity, Memory, MemoryKind, MemorySource

if TYPE_CHECKING:
    from morgan_brain.memory.revisions import EventCandidates

#: The columns migration step 4 added. ``Memory`` validates each from its stored text.
_PROVENANCE = (
    "origin_kind",
    "client",
    "session_id",
    "cwd",
    "author_id",
    "scope",
    "instruction_like",
    "status",
)


def _entities_json(entities: list[Entity]) -> str:
    return json.dumps([{"name": e.name, "type": e.type} for e in entities])


class EventIdentityConflict(ValueError):
    """An existing event ID was reused with changed assertion identity or content."""

    def __init__(self, fields: list[str]) -> None:
        self.fields = tuple(fields)
        # Never expose the existing owner's content in a collision diagnostic.
        super().__init__("event identity conflict: " + ", ".join(fields))


class EpisodicStore:
    def __init__(self, conn: sqlite3.Connection, *, initialize: bool = True) -> None:
        self._conn = conn
        if not initialize:
            return
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS memories (
                id               TEXT PRIMARY KEY,
                user_id          TEXT NOT NULL,
                -- pre-phase-0 default; kept for fresh/migrated parity, no writer relies on it
                project          TEXT NOT NULL DEFAULT 'default',
                kind             TEXT NOT NULL,
                source           TEXT NOT NULL,
                content          TEXT NOT NULL,
                importance       REAL NOT NULL,
                entities         TEXT NOT NULL,
                created_at       TEXT,
                origin_kind      TEXT NOT NULL DEFAULT 'unknown',
                client           TEXT NOT NULL DEFAULT '',
                session_id       TEXT NOT NULL DEFAULT '',
                cwd              TEXT NOT NULL DEFAULT '',
                author_id        TEXT NOT NULL DEFAULT '',
                scope            TEXT NOT NULL DEFAULT 'private',
                instruction_like INTEGER NOT NULL DEFAULT 0,
                status           TEXT NOT NULL DEFAULT 'stored',
                recorded_at      TEXT,
                revises_event_ids TEXT NOT NULL DEFAULT '[]',
                revision_root_id  TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_memories_user ON memories (user_id);
            """
        )
        conn.commit()
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(memories)")}
        if "revision_root_id" in cols:
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_memories_revision_family "
                "ON memories(user_id, project, revision_root_id)"
            )
            conn.commit()
        if "project" not in cols:
            conn.execute(
                "ALTER TABLE memories ADD COLUMN project TEXT NOT NULL "
                f"DEFAULT '{PERSONAL_PROJECT}'"
            )
            conn.commit()

    def check_replay(self, memory: Memory) -> Memory | None:
        """Return an identical stored assertion, or refuse changed identity.

        Omitted event time/entities reuse stored values. Embeddings and recorded
        time are derived metadata and never authorize replacing an assertion.
        Recheck inside the write transaction after awaited preparation.
        """
        stored = self.get(memory.id)
        if stored is None:
            return None
        fields = [
            name
            for name in (
                "user_id",
                "project",
                "kind",
                "source",
                "content",
                "importance",
                *_PROVENANCE,
                "revises_event_ids",
            )
            if getattr(memory, name) != getattr(stored, name)
        ]
        if memory.created_at is not None and memory.created_at != stored.created_at:
            fields.append("created_at")
        if memory.entities and memory.entities != stored.entities:
            fields.append("entities")
        if fields:
            raise EventIdentityConflict(fields)
        return stored

    def put(self, memory: Memory) -> bool:
        """Insert an immutable assertion; return false for an identical replay."""
        with write_transaction(self._conn):
            if self.check_replay(memory) is not None:
                return False
            self._conn.execute(
                """
                INSERT INTO memories
                    (id, user_id, project, kind, source, content, importance, entities, created_at,
                     origin_kind, client, session_id, cwd, author_id, scope, instruction_like,
                     status, recorded_at, revises_event_ids, revision_root_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    memory.id,
                    memory.user_id,
                    memory.project,
                    memory.kind.value,
                    memory.source.value,
                    memory.content,
                    memory.importance,
                    _entities_json(memory.entities),
                    memory.created_at.isoformat() if memory.created_at else None,
                    memory.origin_kind.value,
                    memory.client,
                    memory.session_id,
                    memory.cwd,
                    memory.author_id,
                    memory.scope.value,
                    int(memory.instruction_like),
                    memory.status.value,
                    memory.recorded_at.isoformat() if memory.recorded_at else None,
                    json.dumps(memory.revises_event_ids),
                    memory.revision_root_id,
                ),
            )
            return True

    def set_entities(self, memory_id: str, entities: list[Entity]) -> None:
        """Rewrite one memory's stored entity list, and nothing else in its row.

        Migration step 1 writes through this rather than ``put``: it runs on databases from
        before step 4, whose ``memories`` lacks the provenance columns ``put`` names. This
        statement names only columns every version of the table has.
        """
        with write_transaction(self._conn):
            self._conn.execute(
                "UPDATE memories SET entities = ? WHERE id = ?",
                (_entities_json(entities), memory_id),
            )

    def get(
        self, memory_id: str, *, user_id: str | None = None, project: str | None = None
    ) -> Memory | None:
        """The memory stored under *memory_id*, or ``None``.

        Reads whatever columns the row has. A database still waiting for migration step 4 has
        no provenance columns, and it opens read-only with its reads answering, so each of
        those fields is taken from the row when present and left to ``Memory``'s default when
        not.
        """
        row = self._conn.execute(
            "SELECT * FROM memories WHERE id = ? "
            "AND (? IS NULL OR user_id = ?) AND (? IS NULL OR project = ?)",
            (memory_id, user_id, user_id, project, project),
        ).fetchone()
        if row is None:
            return None
        # Membership in a Row tests its values, so the column names are taken out first.
        present = set(row.keys())
        provenance: dict[str, Any] = {c: row[c] for c in _PROVENANCE if c in present}
        if "recorded_at" in present:
            provenance["recorded_at"] = (
                datetime.fromisoformat(row["recorded_at"]) if row["recorded_at"] else None
            )
        if "revises_event_ids" in present:
            provenance["revises_event_ids"] = json.loads(row["revises_event_ids"])
        if "revision_root_id" in present:
            provenance["revision_root_id"] = row["revision_root_id"]
        return Memory(
            id=row["id"],
            user_id=row["user_id"],
            project=row["project"],
            kind=MemoryKind(row["kind"]),
            source=MemorySource(row["source"]),
            content=row["content"],
            importance=row["importance"],
            entities=[Entity(**e) for e in json.loads(row["entities"])],
            created_at=datetime.fromisoformat(row["created_at"]) if row["created_at"] else None,
            **provenance,
        )

    def newest_sources(self, candidates: EventCandidates) -> list[str]:
        """The ids among *candidates* a derived fact may rest on, most recent first; a memory
        with no effective time comes last. *candidates* carries the scope and the clock."""
        sql = (
            "SELECT id FROM memories WHERE kind = ? AND source IN (?, ?) "  # noqa: S608 # nosec B608
            f"AND id IN ({candidates.sql}) "
            "ORDER BY morgan_effective_us(created_at) DESC, rowid DESC"
        )
        trusted = (MemorySource.USER_STATED.value, MemorySource.TOOL_OBSERVED.value)
        rows = self._conn.execute(sql, (MemoryKind.EPISODIC.value, *trusted, *candidates.params))
        return [str(r["id"]) for r in rows]

    def ids(self) -> list[str]:
        """Every stored memory's id, across users and projects, in a stable order."""
        return [str(r["id"]) for r in self._conn.execute("SELECT id FROM memories ORDER BY id")]

    def delete(self, ids: list[str]) -> None:
        with write_transaction(self._conn):
            _delete_memories(self._conn, json.dumps(ids))

    def distinct_projects(self, user_id: str) -> list[str]:
        """Return every project *user_id* has data under, across every project-keyed table.

        `memories` alone is not the answer: `facts` and `session_history` are independently
        project-keyed, and `Orchestrator._persist_turn` writes history synchronously while the
        episodic memory is written by the worker off the bus. If the worker is down -- or the
        bounded in-proc queue drops the event -- a project accumulates transcripts with zero
        memory rows. Enumerating from `memories` made `forget --all-projects` skip such a
        project silently while reporting a clean sweep. `store/tables.py::project_tables` is
        the one registry of which tables to check, shared with `MemoryModule.forget`.

        A table name cannot be a bound parameter, so each is interpolated into the SQL text
        rather than bound -- safe here because every name comes from `project_tables`, never
        from a caller: `PROJECT_TABLES` is a module-level constant and its `embedding_spaces`
        additions are table names Morgan itself registered, not query input.
        """
        projects: set[str] = set()
        for table in project_tables(self._conn):
            if not self._table_exists(table):
                continue
            # Table name from the registry above, never from a caller -- see the docstring.
            sql = f"SELECT DISTINCT project FROM {table} WHERE user_id = ?"  # noqa: S608 # nosec B608
            projects.update(r["project"] for r in self._conn.execute(sql, (user_id,)))
        return sorted(projects)

    def _table_exists(self, name: str) -> bool:
        """A table may legitimately be absent -- the CLI opens the database without building
        every store's schema, and `forget()` reports those as skipped rather than failing."""
        row = self._conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name = ?", (name,)
        ).fetchone()
        return row is not None


def _delete_memories(
    conn: sqlite3.Connection,
    memory_ids: str,
    user_id: str | None = None,
    project: str | None = None,
) -> int:
    """The one delete of ``memories``: the rows of the ids in the JSON array *memory_ids*, and
    every row of *user_id* under *project*. Called with ids alone, *user_id* and *project* are
    ``None``, and ``user_id = NULL`` is true of no row, so exactly the ids' rows go."""
    return conn.execute(
        "DELETE FROM memories WHERE id IN (SELECT value FROM json_each(?)) "
        "OR (user_id = ? AND project = ?)",
        (memory_ids, user_id, project),
    ).rowcount


def delete_memories(conn: sqlite3.Connection, erasure: Erasure) -> int:
    """`forget()`'s deleter for ``memories``: the erased memories' rows."""
    return _delete_memories(conn, erasure.memory_ids, erasure.user_id, erasure.project)
