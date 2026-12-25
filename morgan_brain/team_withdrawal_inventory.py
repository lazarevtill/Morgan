"""Internal, read-only withdrawal preview over a coherent team DB snapshot.

No ordinary serving gate, provider, content response, command or restore
operation uses this module. The private fenced exact-read experiment reuses its
snapshot inventory helper. The result is private metadata, never a serving authorization or a
lease. A later implementation must fence publication/read/model/restore.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from morgan_brain.memory.evidence import validate_source_schema
from morgan_brain.memory.migrations import code_version
from morgan_brain.memory.store.db import readonly_uri
from morgan_brain.memory.store.episodic import EpisodicStore
from morgan_brain.memory.store.temporal import SqliteTemporalStore
from morgan_brain.memory.store.transactions import read_transaction
from morgan_brain.models import Memory, TemporalFact
from morgan_brain.surfaces.team_storage import TeamStorage
from morgan_brain.team_withdrawal import WithdrawalAnchor, WithdrawalAuthority, WithdrawalConflict
from morgan_brain.team_withdrawal_graph import (
    MAX_RECORDS,
    DependencyInventory,
    WithdrawalClosure,
    review_policy_inventory,
    validated_ids,
)

# Raw rows are materialized by existing stores. This conservative preview budget
# includes indices/page overhead; large spaces require a streaming adapter.
MAX_SNAPSHOT_BYTES = 64 * 1024 * 1024


@dataclass(frozen=True)
class InventoryPreview:
    anchor: WithdrawalAnchor
    closure: WithdrawalClosure
    event_count: int
    fact_count: int
    proposed_ids: tuple[str, ...]


def _verified_path(storage: TeamStorage, space: str, expected: WithdrawalAnchor) -> Path:
    # Unlike TeamStorage.prepare/database, this cannot create/reconstruct authority
    # or storage. Require a known active immutable incarnation.
    storage.verify_root()
    ledger = storage.ledger()
    entry = ledger.spaces.get(space)
    if (
        ledger.deployment != expected.scope.deployment
        or entry is None
        or entry.id != expected.scope.space_id
        or entry.state != "active"
    ):
        raise WithdrawalConflict("Inventory space identity unavailable.")
    path = storage.existing(space)
    if path is None:
        raise WithdrawalConflict("Inventory database unavailable.")
    return path


def _validate_snapshot(conn: sqlite3.Connection, space: str, expected: WithdrawalAnchor) -> None:
    # Check identity again inside the actual source read snapshot, rather than
    # relying solely on an earlier database/registry path check.
    names = [row[0] for row in conn.execute("SELECT space FROM morgan_team_space")]
    identities = [
        tuple(row) for row in conn.execute("SELECT deployment, space_id FROM morgan_team_identity")
    ]
    if names != [space] or identities != [(expected.scope.deployment, expected.scope.space_id)]:
        raise WithdrawalConflict("Inventory database identity differs.")
    if conn.execute("PRAGMA user_version").fetchone()[0] != code_version():
        raise WithdrawalConflict("Inventory requires a fully current source schema.")
    validate_source_schema(conn)
    event_columns = {row["name"] for row in conn.execute("PRAGMA table_info(memories)")}
    fact_columns = {row["name"] for row in conn.execute("PRAGMA table_info(facts)")}
    if not {"recorded_at", "status", "revises_event_ids", "revision_root_id"} <= event_columns:
        raise WithdrawalConflict("Inventory event schema incomplete.")
    if not {"recorded_at", "support_event_ids", "superseded_by"} <= fact_columns:
        raise WithdrawalConflict("Inventory fact schema incomplete.")
    pages = conn.execute("PRAGMA page_count").fetchone()[0]
    page_size = conn.execute("PRAGMA page_size").fetchone()[0]
    if pages * page_size > MAX_SNAPSHOT_BYTES:
        raise WithdrawalConflict("Inventory database exceeds preview budget.")


def _counts(conn: sqlite3.Connection, project: str) -> tuple[int, int]:
    # A team database is one scope. Refuse rather than quietly ignoring foreign
    # source rows or mistaking a scoped subset for the complete inventory.
    events = conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
    facts = conn.execute("SELECT COUNT(*) FROM facts").fetchone()[0]
    if events + facts > MAX_RECORDS:
        raise WithdrawalConflict("Inventory record budget exceeded.")
    event_scope = conn.execute(
        "SELECT COUNT(*) FROM memories WHERE user_id=? AND project=?", ("team", project)
    ).fetchone()[0]
    fact_scope = conn.execute(
        "SELECT COUNT(*) FROM facts WHERE user_id=? AND project=?", ("team", project)
    ).fetchone()[0]
    if event_scope != events or fact_scope != facts:
        raise WithdrawalConflict("Inventory contains foreign source scope.")
    return events, facts


def _events(conn: sqlite3.Connection, project: str) -> list[Memory]:
    store = EpisodicStore(conn, initialize=False)
    records = []
    for row in conn.execute("SELECT id FROM memories ORDER BY id"):
        record = store.get(row[0], user_id="team", project=project)
        if record is None:
            raise WithdrawalConflict("Inventory event unavailable.")
        records.append(record)
    return records


async def _facts(conn: sqlite3.Connection, project: str) -> list[TemporalFact]:
    store = SqliteTemporalStore(conn=conn, initialize=False)
    records = []
    for row in conn.execute("SELECT id FROM facts ORDER BY id"):
        # Existing raw SQLite-only method; no provider or other I/O is awaited.
        record = await store.get_fact(row[0], user_id="team", project=project)
        if record is None:
            raise WithdrawalConflict("Inventory fact unavailable.")
        records.append(record)
    return records


@contextmanager
def _open_source(path: Path) -> Iterator[sqlite3.Connection]:
    with closing(sqlite3.connect(readonly_uri(path), uri=True, timeout=0.1)) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only=ON")
        conn.execute("PRAGMA trusted_schema=OFF")
        yield conn


async def _inventory(
    conn: sqlite3.Connection, space: str, expected: WithdrawalAnchor
) -> DependencyInventory:
    if not conn.in_transaction:
        raise WithdrawalConflict("Inventory requires a source read transaction.")
    _validate_snapshot(conn, space, expected)
    events, facts = _counts(conn, space)
    return DependencyInventory(
        expected.scope, space, _events(conn, space), await _facts(conn, space), events, facts
    )


async def _read_inventory(
    path: Path, space: str, expected: WithdrawalAnchor
) -> DependencyInventory:
    with (
        _open_source(path) as conn,
        read_transaction(conn),
    ):
        return await _inventory(conn, space, expected)


async def inspect_policy(
    storage: TeamStorage,
    space: str,
    authority: WithdrawalAuthority,
    expected: WithdrawalAnchor,
    *,
    proposed: Sequence[str] = (),
) -> InventoryPreview:
    """Compute private metadata only; do not use the result to authorize reads.

    Authority is checked before source access and again after the source snapshot.
    This detects changed decisions while previewing, not a future/in-flight race.
    """
    state = authority.verify(expected=expected)
    proposed_ids = validated_ids(proposed, MAX_RECORDS)
    selected = validated_ids(tuple(state.record_ids | set(proposed_ids)), MAX_RECORDS)
    try:
        path = _verified_path(storage, space, expected)
        before = path.stat()
        inventory = await _read_inventory(path, space, expected)
        closure = review_policy_inventory(inventory, selected)
        after = _verified_path(storage, space, expected).stat()
    except WithdrawalConflict:
        raise
    except (OSError, sqlite3.Error, ValidationError, ValueError, TypeError, RecursionError):
        raise WithdrawalConflict("Inventory snapshot unavailable or invalid.") from None
    if (before.st_dev, before.st_ino) != (after.st_dev, after.st_ino):
        raise WithdrawalConflict("Inventory database replaced during preview.")
    if authority.verify(expected=expected) != state:
        raise WithdrawalConflict("Withdrawal authority changed during preview.")
    return InventoryPreview(
        expected, closure, inventory.event_count, inventory.fact_count, proposed_ids
    )
