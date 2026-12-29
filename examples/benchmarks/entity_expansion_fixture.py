"""Research-only entity frontier on a fixture-owned ephemeral SQLite database.

No shipping gate/index method, configured data directory, or provider. The
metadata query is restricted to this fresh fixture; payload hydration uses the
ordinary MemoryGate evidence API in the same read transaction. It is not an
application access boundary, general-purpose API, or withdrawal policy.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime

from morgan_brain.composition import build_memory_module
from morgan_brain.memory.gate import MemoryGate
from morgan_brain.memory.revisions import RevisionResolver
from morgan_brain.memory.store.db import open_db
from morgan_brain.memory.store.episodic import EpisodicStore
from morgan_brain.memory.store.transactions import read_transaction
from morgan_brain.models import Memory


@dataclass(frozen=True)
class EntityNeighbor:
    memory: Memory
    seed_ids: tuple[str, ...]
    shared_entity_count: int


class EntityExpansionFixture:
    """One disposable public/synthetic fixture; never attach a real memory DB."""

    def __init__(self, *, clock: Callable[[], datetime] | None = None) -> None:
        self._clock = clock or (lambda: datetime.now(UTC))
        self.conn = open_db(":memory:")
        try:
            self.gate = MemoryGate(
                build_memory_module(self.conn, embedder=None, dim=4, clock=self._clock)
            )
        except BaseException:
            self.conn.close()
            raise

    def close(self) -> None:
        self.conn.close()

    def _validate_fixture(self) -> None:
        # A benchmark-only metadata query must never run on a durable store or
        # an attached database. The fixture owns both this connection and gate.
        if any(
            row[1] not in ("main", "temp") or row[2]
            for row in self.conn.execute("PRAGMA database_list")
        ):
            raise ValueError("entity expansion requires an isolated in-memory fixture")

    def _candidate_hits(
        self,
        resolver: RevisionResolver,
        *,
        user_id: str,
        project: str,
        seed_ids: list[str],
        limit: int,
    ) -> list[tuple[str, tuple[str, ...], int]]:
        # Metadata only: compose the same store-owned candidate predicate as
        # normal ranked indexes; scope and all caller values remain bound.
        candidates = resolver.ranked_candidates(user_id=user_id, project=project)
        sql = "WITH eligible AS MATERIALIZED ("
        sql += candidates.sql
        sql += """), seeds AS MATERIALIZED (
            SELECT id FROM eligible WHERE id IN (SELECT value FROM json_each(?))
        ) """
        params = (*candidates.params, json.dumps(seed_ids))
        count_sql = sql
        count_sql += "SELECT COUNT(*) FROM seeds"
        if self.conn.execute(count_sql, params).fetchone()[0] != len(seed_ids):
            raise ValueError("entity expansion seed unavailable")
        sql += """
            , names AS MATERIALIZED (
                SELECT DISTINCT e.name FROM memory_entities AS e
                JOIN seeds ON seeds.id=e.memory_id
                WHERE e.user_id=? AND e.project=?
                AND length(CAST(e.name AS BLOB)) BETWEEN 1 AND 128
                ORDER BY e.name LIMIT 16
            ), seed_entities AS MATERIALIZED (
                SELECT e.memory_id, e.name FROM memory_entities AS e
                JOIN seeds ON seeds.id=e.memory_id
                JOIN names ON names.name=e.name
                WHERE e.user_id=? AND e.project=?
            )
            SELECT e.memory_id, COUNT(DISTINCT e.name) AS hits,
                   json_group_array(DISTINCT s.memory_id) AS seeds
            FROM memory_entities AS e
            JOIN names ON names.name=e.name
            JOIN seed_entities AS s ON s.name=e.name
            JOIN eligible AS candidate ON candidate.id=e.memory_id
            WHERE e.user_id=? AND e.project=?
            AND e.memory_id NOT IN (SELECT id FROM seeds)
            GROUP BY e.memory_id
            ORDER BY hits DESC, e.memory_id ASC LIMIT ?
            """
        rows = self.conn.execute(
            sql, (*params, user_id, project, user_id, project, user_id, project, limit)
        )
        return [
            (str(row["memory_id"]), tuple(sorted(json.loads(row["seeds"]))), int(row["hits"]))
            for row in rows
        ]

    async def neighbors(
        self,
        *,
        user_id: str,
        project: str,
        seed_ids: list[str],
        limit: int = 2,
        effective_at: datetime | None = None,
    ) -> list[EntityNeighbor]:
        self._validate_fixture()
        if not user_id or not project.strip():
            raise ValueError("entity expansion requires a named scope")
        if (
            not isinstance(seed_ids, list)
            or not 1 <= len(seed_ids) <= 8
            or any(not isinstance(i, str) or not i.strip() or len(i) > 256 for i in seed_ids)
            or len(set(seed_ids)) != len(seed_ids)
        ):
            raise ValueError("entity expansion requires 1 to 8 distinct nonempty IDs")
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 8:
            raise ValueError("entity expansion limit must be 1 to 8")
        if effective_at is not None and effective_at.utcoffset() is None:
            raise ValueError("effective_at must include a timezone")
        cutoff = effective_at or self._clock()
        with read_transaction(self.conn):
            resolver = RevisionResolver(
                EpisodicStore(self.conn, initialize=False), conn=self.conn, at=cutoff
            )
            hits = self._candidate_hits(
                resolver, user_id=user_id, project=project, seed_ids=seed_ids, limit=limit
            )
            if not hits:
                return []
            # Existing exact evidence API hydrates selected IDs in this same
            # fixture snapshot: no direct payload access in the research query.
            evidence = await self.gate.evidence(
                user_id=user_id,
                project=project,
                evidence_ids=[identity for identity, _, _ in hits],
                effective_at=cutoff,
            )
            if evidence.missing_ids or len(evidence.records) != len(hits):
                raise ValueError("entity expansion evidence unavailable")
            result = []
            for (identity, seeds, count), memory in zip(hits, evidence.records, strict=True):
                if memory.id != identity or not resolver.is_leaf(memory):
                    raise ValueError("entity expansion evidence unavailable")
                result.append(EntityNeighbor(memory, seeds, count))
            return result
