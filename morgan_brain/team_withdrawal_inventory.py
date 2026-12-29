"""Internal, read-only declared dependency audit over one coherent team DB snapshot.

The local trusted caller specifies the exact deployment and space incarnation.
This is private operator metadata only, not an access authorization, withdrawal
decision, retained authority, transport lease or restore fence. No ordinary
serving gate, provider, command or model uses this module.
"""

from __future__ import annotations

import json
import os
import sqlite3
import stat
from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from morgan_brain.memory.migrations import code_version
from morgan_brain.memory.store.db import readonly_uri
from morgan_brain.memory.store.episodic import EpisodicStore
from morgan_brain.memory.store.temporal import SqliteTemporalStore
from morgan_brain.memory.store.transactions import read_transaction
from morgan_brain.models import Memory, TemporalFact
from morgan_brain.surfaces.team_storage import LEDGER, TeamStorage, _Ledger, sidecars
from morgan_brain.team_withdrawal_graph import (
    MAX_RECORDS,
    DependencyInventory,
    WithdrawalClosure,
    review_policy_inventory,
    validated_ids,
)
from morgan_brain.team_withdrawal_types import WithdrawalConflict, WithdrawalScope

# Raw rows are materialized by existing stores. This conservative preview budget
# includes indices/page overhead; large spaces require a streaming adapter.
MAX_SNAPSHOT_BYTES = 64 * 1024 * 1024
MAX_REGISTRY_BYTES = 1024 * 1024
MAX_SCHEMA_COLUMNS = 256


@dataclass(frozen=True)
class InventoryPreview:
    scope: WithdrawalScope
    closure: WithdrawalClosure
    event_count: int
    fact_count: int


def _bounded_ledger(storage: TeamStorage) -> _Ledger:
    # Reuse the existing ledger schema, but bound the read even if the file grows
    # after the initial stat. Do not call prepare, ledger reconstruction or writes.
    if os.name != "posix":
        raise WithdrawalConflict("Inventory requires private POSIX storage.")
    path = storage.root / LEDGER
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != os.getuid()
            or info.st_nlink != 1
            or info.st_mode & 0o077
            or info.st_size > MAX_REGISTRY_BYTES
        ):
            raise WithdrawalConflict("Inventory registry is not private or exceeds its budget.")
        raw = stream.read(MAX_REGISTRY_BYTES + 1)
        after = path.lstat()
        if len(raw) > MAX_REGISTRY_BYTES or (info.st_dev, info.st_ino) != (
            after.st_dev,
            after.st_ino,
        ):
            raise WithdrawalConflict("Inventory registry changed or exceeds its budget.")
    return _Ledger.model_validate(json.loads(raw))


def _physical_budget(path: Path) -> None:
    # Check static on-disk size before opening SQLite at all. Include existing
    # sidecars; a concurrent trusted writer may change these between checks.
    size = path.lstat().st_size
    for sidecar in sidecars(path):
        try:
            size += sidecar.lstat().st_size
        except FileNotFoundError:
            continue
    if size > MAX_SNAPSHOT_BYTES:
        raise WithdrawalConflict("Inventory database exceeds preview budget.")


def _verified_path(storage: TeamStorage, space: str, expected: WithdrawalScope) -> Path:
    # TeamStorage.existing opens an identity query before any preview budget.
    # This adapter must validate private files and size before opening content.
    storage.verify_root()
    ledger = _bounded_ledger(storage)
    entry = ledger.spaces.get(space)
    if (
        ledger.deployment != expected.deployment
        or entry is None
        or entry.id != expected.space_id
        or entry.state != "active"
    ):
        raise WithdrawalConflict("Inventory space identity unavailable.")
    path = storage.path(space)
    storage.verify_files(path)
    _physical_budget(path)
    return path


def _logical_budget(conn: sqlite3.Connection) -> None:
    # This must be the first operation in the source read transaction.
    pages = conn.execute("PRAGMA page_count").fetchone()[0]
    page_size = conn.execute("PRAGMA page_size").fetchone()[0]
    if pages < 0 or page_size <= 0 or pages * page_size > MAX_SNAPSHOT_BYTES:
        raise WithdrawalConflict("Inventory database exceeds preview budget.")


def _validate_identity(conn: sqlite3.Connection, space: str, expected: WithdrawalScope) -> None:
    # Compare inside SQLite, materializing at most two Boolean rows per table,
    # never the potentially corrupt raw identity text or an unbounded row list.
    names = [
        tuple(row)
        for row in conn.execute(
            "SELECT space=? FROM morgan_team_space LIMIT 2", (space,)
        ).fetchmany(2)
    ]
    identities = [
        tuple(row)
        for row in conn.execute(
            "SELECT deployment=? AND space_id=? FROM morgan_team_identity LIMIT 2",
            (expected.deployment, expected.space_id),
        ).fetchmany(2)
    ]
    if names != [(1,)] or identities != [(1,)]:
        raise WithdrawalConflict("Inventory database identity differs.")


def _validate_columns(conn: sqlite3.Connection) -> None:
    # Fixed SQL and bounded result sizes. Do not materialize every schema row.
    event_rows = conn.execute("PRAGMA table_info(memories)").fetchmany(MAX_SCHEMA_COLUMNS + 1)
    fact_rows = conn.execute("PRAGMA table_info(facts)").fetchmany(MAX_SCHEMA_COLUMNS + 1)
    if len(event_rows) > MAX_SCHEMA_COLUMNS or len(fact_rows) > MAX_SCHEMA_COLUMNS:
        raise WithdrawalConflict("Inventory source schema exceeds column budget.")
    event_columns = {row["name"] for row in event_rows}
    fact_columns = {row["name"] for row in fact_rows}
    if (
        not {
            "id",
            "user_id",
            "project",
            "kind",
            "source",
            "content",
            "importance",
            "entities",
            "created_at",
            "recorded_at",
            "status",
            "revises_event_ids",
            "revision_root_id",
        }
        <= event_columns
    ):
        raise WithdrawalConflict("Inventory event schema incomplete.")
    if (
        not {
            "id",
            "user_id",
            "project",
            "subject",
            "predicate",
            "object",
            "source",
            "confidence",
            "valid_from",
            "valid_to",
            "superseded_by",
            "last_confirmed",
            "recorded_at",
            "support_event_ids",
        }
        <= fact_columns
    ):
        raise WithdrawalConflict("Inventory fact schema incomplete.")


def _validate_snapshot(conn: sqlite3.Connection, space: str, expected: WithdrawalScope) -> None:
    _logical_budget(conn)
    if conn.execute("PRAGMA user_version").fetchone()[0] != code_version():
        raise WithdrawalConflict("Inventory requires a fully current source schema.")
    tables = {
        row[0]
        for row in conn.execute(
            "SELECT name FROM sqlite_schema WHERE type='table' AND name IN "
            "('morgan_team_space', 'morgan_team_identity', 'memories', 'facts') LIMIT 5"
        ).fetchmany(5)
    }
    if tables != {"morgan_team_space", "morgan_team_identity", "memories", "facts"}:
        raise WithdrawalConflict("Inventory requires the supported source tables.")
    _validate_identity(conn, space, expected)
    _validate_columns(conn)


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
    # Repeat private-file and physical-budget checks immediately before opening.
    # SQLite's own schema processing is not a separately metered allocation.
    TeamStorage.verify_files(path)
    _physical_budget(path)
    with closing(sqlite3.connect(readonly_uri(path), uri=True, timeout=0.1)) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only=ON")
        conn.execute("PRAGMA trusted_schema=OFF")
        yield conn


async def _inventory(
    conn: sqlite3.Connection, space: str, expected: WithdrawalScope
) -> DependencyInventory:
    if not conn.in_transaction:
        raise WithdrawalConflict("Inventory requires a source read transaction.")
    _validate_snapshot(conn, space, expected)
    events, facts = _counts(conn, space)
    return DependencyInventory(
        expected, space, _events(conn, space), await _facts(conn, space), events, facts
    )


async def _read_inventory(path: Path, space: str, expected: WithdrawalScope) -> DependencyInventory:
    with (
        _open_source(path) as conn,
        read_transaction(conn),
    ):
        return await _inventory(conn, space, expected)


def _recheck_identity(
    storage: TeamStorage, space: str, scope: WithdrawalScope, before: os.stat_result
) -> None:
    path = _verified_path(storage, space, scope)
    after = path.stat()
    if (before.st_dev, before.st_ino) != (after.st_dev, after.st_ino):
        raise WithdrawalConflict("Inventory database replaced during preview.")
    # A fresh bounded read rechecks identity after the original snapshot.
    # This narrows the observation window; it is not a restore/transport fence.
    with _open_source(path) as conn, read_transaction(conn):
        _logical_budget(conn)
        _validate_identity(conn, space, scope)


async def inspect_declared_dependencies(
    storage: TeamStorage,
    space: str,
    expected: WithdrawalScope,
    *,
    requested: Sequence[str] = (),
) -> InventoryPreview:
    """Validate declarations and compute a conservative closure, privately.

    The result is for the independently trusted local operator only. It is a
    snapshot observation; it must never authorize serving, publication or
    a state change. No authority is created or reconstructed.
    """
    try:
        scope = WithdrawalScope.model_validate(expected)
    except ValidationError:
        raise WithdrawalConflict("Invalid inventory scope.") from None
    selected = validated_ids(requested, MAX_RECORDS)
    try:
        path = _verified_path(storage, space, scope)
        before = path.stat()
        inventory = await _read_inventory(path, space, scope)
        closure = review_policy_inventory(inventory, selected)
        _recheck_identity(storage, space, scope, before)
    except WithdrawalConflict:
        raise
    except (OSError, sqlite3.Error, ValidationError, ValueError, TypeError, RecursionError):
        raise WithdrawalConflict("Inventory snapshot unavailable or invalid.") from None
    return InventoryPreview(scope, closure, inventory.event_count, inventory.fact_count)
