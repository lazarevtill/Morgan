"""Internal declared dependency audit over one coherent team DB snapshot.

The local trusted caller specifies the exact deployment and space incarnation.
This is private operator metadata only, not an access authorization, withdrawal
decision, retained authority, transport lease or restore fence. No ordinary
serving gate, provider, command or model uses this module. The separate private
reservation path opens an existing database read-write only to reserve SQLite
writers; it does not modify source content.
"""

from __future__ import annotations

import json
import math
import os
import sqlite3
import stat
from collections.abc import AsyncIterator, Iterator, Sequence
from contextlib import asynccontextmanager, closing, contextmanager
from dataclasses import dataclass
from hashlib import sha256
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
    review_closure,
    review_policy_inventory,
    validated_ids,
)
from morgan_brain.team_withdrawal_types import WithdrawalConflict, WithdrawalScope

# Raw rows are materialized by existing stores. This conservative preview budget
# includes indices/page overhead; large spaces require a streaming adapter.
MAX_SNAPSHOT_BYTES = 64 * 1024 * 1024
MAX_REGISTRY_BYTES = 1024 * 1024
MAX_SCHEMA_COLUMNS = 256
# Separate boundaries for the exact logical observation, not physical DB hashing.
SOURCE_SCHEMA_VERSION = 11
MAX_SOURCE_ROW_BYTES = 4 * 1024 * 1024
MAX_SOURCE_DIGEST_BYTES = 64 * 1024 * 1024

# The current source schemas may have different column order after migration.
# Require all and only the reviewed fields, including SQL type and visibility.
_EVENT_TEXT = frozenset(
    [
        "id",
        "user_id",
        "project",
        "kind",
        "source",
        "content",
        "entities",
        "created_at",
        "origin_kind",
        "client",
        "session_id",
        "cwd",
        "author_id",
        "scope",
        "status",
        "recorded_at",
        "revises_event_ids",
        "revision_root_id",
    ]
)
_FACT_TEXT = frozenset(
    [
        "id",
        "user_id",
        "project",
        "subject",
        "predicate",
        "object",
        "source",
        "valid_from",
        "valid_to",
        "superseded_by",
        "last_confirmed",
        "author_id",
        "scope",
        "recorded_at",
        "support_event_ids",
    ]
)
_EVENT_FIELDS = {
    **dict.fromkeys(_EVENT_TEXT, "TEXT"),
    "importance": "REAL",
    "instruction_like": "INTEGER",
}
_FACT_FIELDS = {**dict.fromkeys(_FACT_TEXT, "TEXT"), "confidence": "REAL"}

# Fixed allowlisted SQL over every visible column of source schema v11.
# SQLite's length limit can admit many individually small values in one row.
# CAST AS BLOB measures bytes (not characters or the prefix before NUL),
# including SQLite's textual representation of numeric values, NULL as zero.
_EVENT_OVERSIZE = """
SELECT 1 FROM memories WHERE
    COALESCE(length(CAST(id AS BLOB)), 0)
    + COALESCE(length(CAST(user_id AS BLOB)), 0)
    + COALESCE(length(CAST(project AS BLOB)), 0)
    + COALESCE(length(CAST(kind AS BLOB)), 0)
    + COALESCE(length(CAST(source AS BLOB)), 0)
    + COALESCE(length(CAST(content AS BLOB)), 0)
    + COALESCE(length(CAST(importance AS BLOB)), 0)
    + COALESCE(length(CAST(entities AS BLOB)), 0)
    + COALESCE(length(CAST(created_at AS BLOB)), 0)
    + COALESCE(length(CAST(origin_kind AS BLOB)), 0)
    + COALESCE(length(CAST(client AS BLOB)), 0)
    + COALESCE(length(CAST(session_id AS BLOB)), 0)
    + COALESCE(length(CAST(cwd AS BLOB)), 0)
    + COALESCE(length(CAST(author_id AS BLOB)), 0)
    + COALESCE(length(CAST(scope AS BLOB)), 0)
    + COALESCE(length(CAST(instruction_like AS BLOB)), 0)
    + COALESCE(length(CAST(status AS BLOB)), 0)
    + COALESCE(length(CAST(recorded_at AS BLOB)), 0)
    + COALESCE(length(CAST(revises_event_ids AS BLOB)), 0)
    + COALESCE(length(CAST(revision_root_id AS BLOB)), 0)
    > ? LIMIT 1
"""
_FACT_OVERSIZE = """
SELECT 1 FROM facts WHERE
    COALESCE(length(CAST(id AS BLOB)), 0)
    + COALESCE(length(CAST(user_id AS BLOB)), 0)
    + COALESCE(length(CAST(project AS BLOB)), 0)
    + COALESCE(length(CAST(subject AS BLOB)), 0)
    + COALESCE(length(CAST(predicate AS BLOB)), 0)
    + COALESCE(length(CAST(object AS BLOB)), 0)
    + COALESCE(length(CAST(source AS BLOB)), 0)
    + COALESCE(length(CAST(confidence AS BLOB)), 0)
    + COALESCE(length(CAST(valid_from AS BLOB)), 0)
    + COALESCE(length(CAST(valid_to AS BLOB)), 0)
    + COALESCE(length(CAST(superseded_by AS BLOB)), 0)
    + COALESCE(length(CAST(last_confirmed AS BLOB)), 0)
    + COALESCE(length(CAST(author_id AS BLOB)), 0)
    + COALESCE(length(CAST(scope AS BLOB)), 0)
    + COALESCE(length(CAST(recorded_at AS BLOB)), 0)
    + COALESCE(length(CAST(support_event_ids AS BLOB)), 0)
    > ? LIMIT 1
"""


@dataclass(frozen=True)
class InventoryPreview:
    scope: WithdrawalScope
    closure: WithdrawalClosure
    event_count: int
    fact_count: int


@dataclass(frozen=True)
class SourceObservation:
    """Private affected source identity, not a permit or a monotonic checkpoint."""

    closure: WithdrawalClosure
    content_sha256: str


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
    conn: sqlite3.Connection, space: str, expected: WithdrawalScope, *, exact_source: bool = False
) -> DependencyInventory:
    if not conn.in_transaction:
        raise WithdrawalConflict("Inventory requires a source read transaction.")
    _validate_snapshot(conn, space, expected)
    if exact_source:
        _exact_fields(conn)
    events, facts = _counts(conn, space)
    if exact_source:
        _source_row_budget(conn)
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


def _exact_fields(conn: sqlite3.Connection) -> None:
    if code_version() != SOURCE_SCHEMA_VERSION:
        raise WithdrawalConflict("Unsupported source observation schema version.")
    for rows, expected in (
        (conn.execute("PRAGMA table_xinfo(memories)"), _EVENT_FIELDS),
        (conn.execute("PRAGMA table_xinfo(facts)"), _FACT_FIELDS),
    ):
        columns = rows.fetchmany(MAX_SCHEMA_COLUMNS + 1)
        if (
            len(columns) != len(expected)
            or any(row["hidden"] != 0 for row in columns)
            or {row["name"]: row["type"].upper() for row in columns} != expected
        ):
            raise WithdrawalConflict("Unsupported source observation schema.")


def _source_row_budget(conn: sqlite3.Connection) -> None:
    # The complete scope is needed even for a narrow selection. Check every
    # row before any domain decoder sees source values; only return a marker.
    # The source observation encoding is UTF-8, so refuse other DB encodings.
    if conn.execute("PRAGMA encoding").fetchone()[0] != "UTF-8":
        raise WithdrawalConflict("Unsupported source observation encoding.")
    for query in (_EVENT_OVERSIZE, _FACT_OVERSIZE):
        if conn.execute(query, (MAX_SOURCE_ROW_BYTES,)).fetchone() is not None:
            raise WithdrawalConflict("Source observation row byte budget exceeded.")


def _frame(value: object) -> bytes:
    # JSON scalar values preserve strings (including original serialized JSON
    # fields), NULLs, integer/real distinctions and finite float round trips.
    # Do not accept BLOBs or nonfinite floats masquerading as schema values.
    raw = json.dumps(
        value, sort_keys=True, ensure_ascii=True, allow_nan=False, separators=(",", ":")
    )
    data = raw.encode("ascii")
    return len(data).to_bytes(8, "big") + data


def _valid_scalar(value: object, sql_type: str) -> bool:
    # Native SQLite scalar values only. In Python bool extends int; do not
    # accept it as a numeric value even if a fixture or adapter supplies one.
    if value is None:
        return True
    if isinstance(value, bool):
        return False
    if sql_type == "TEXT":
        return isinstance(value, str)
    if sql_type == "INTEGER":
        return isinstance(value, int)
    if sql_type == "REAL":
        return isinstance(value, (int, float)) and math.isfinite(value)
    return False


def _raw_frame(conn: sqlite3.Connection, identity: str, project: str, *, event: bool) -> bytes:
    query = (
        "SELECT * FROM memories WHERE id=? AND user_id=? AND project=? LIMIT 2"
        if event
        else "SELECT * FROM facts WHERE id=? AND user_id=? AND project=? LIMIT 2"
    )
    rows = conn.execute(query, (identity, "team", project)).fetchmany(2)
    if len(rows) != 1:
        raise WithdrawalConflict("Affected source row unavailable.")
    row = rows[0]
    # Validate dynamic types as SQLite permits malformed rows even with declared
    # affinities. Domain-model coercion/defaults are not an exact observation.
    fields = _EVENT_FIELDS if event else _FACT_FIELDS
    for name, sql_type in fields.items():
        if not _valid_scalar(row[name], sql_type):
            raise WithdrawalConflict("Invalid affected source value.")
    return _frame(["event" if event else "fact", {name: row[name] for name in fields}])


def _content_digest(
    conn: sqlite3.Connection, inventory: DependencyInventory, closure: WithdrawalClosure
) -> str:
    if not conn.in_transaction:
        raise WithdrawalConflict("Source observation requires one read transaction.")
    digest = sha256(b"morgan.withdrawal.content.v1\0")
    header = _frame(
        [
            SOURCE_SCHEMA_VERSION,
            closure.scope.model_dump(mode="json"),
            closure.project,
            closure.preview_sha256,
        ]
    )
    digest.update(header)
    total = len(header)
    event_ids = {row.id for row in inventory.events}
    for identity in closure.affected_ids:
        data = _raw_frame(conn, identity, closure.project, event=identity in event_ids)
        total += len(data)
        if total > MAX_SOURCE_DIGEST_BYTES:
            raise WithdrawalConflict("Source observation digest budget exceeded.")
        digest.update(data)
    return digest.hexdigest()


async def observe_withdrawal_source(
    storage: TeamStorage,
    space: str,
    expected: WithdrawalScope,
    *,
    requested: Sequence[str],
) -> SourceObservation:
    """Bind declared closure and exact affected event/fact SQL values privately.

    Requires an independently trusted local operator; no caller authority,
    serving fence, disclosure, append or restore protection is established.
    """
    selected = validated_ids(requested, MAX_RECORDS)
    if not selected:
        raise WithdrawalConflict("Requested dependency record unavailable.")
    try:
        scope = WithdrawalScope.model_validate(expected)
        path = _verified_path(storage, space, scope)
        before = path.stat()
        with _open_source(path) as conn, read_transaction(conn):
            conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, MAX_SOURCE_ROW_BYTES)
            # The exact path validates page/identity/schema, complete scope
            # and aggregate row bytes before materializing any domain records.
            inventory = await _inventory(conn, space, scope, exact_source=True)
            closure = review_closure(inventory, selected)
            digest = _content_digest(conn, inventory, closure)
        _recheck_identity(storage, space, scope, before)
    except WithdrawalConflict:
        raise
    except (OSError, sqlite3.Error, ValidationError, ValueError, TypeError, RecursionError):
        raise WithdrawalConflict("Source observation unavailable or invalid.") from None
    return SourceObservation(closure, digest)


async def revalidate_withdrawal_source(
    storage: TeamStorage, space: str, reviewed: SourceObservation
) -> SourceObservation:
    """Re-observe exact selected content; cannot authenticate a review or hold a fence."""
    if not isinstance(reviewed, SourceObservation) or not isinstance(
        reviewed.closure, WithdrawalClosure
    ):
        raise WithdrawalConflict("Source observation unavailable or invalid.")
    current = await observe_withdrawal_source(
        storage, space, reviewed.closure.scope, requested=reviewed.closure.requested_ids
    )
    if current != reviewed:
        raise WithdrawalConflict("Reviewed source observation changed.")
    return current


@contextmanager
def _open_reserved_source(path: Path) -> Iterator[sqlite3.Connection]:
    # Do not open a source with a known rollback journal read-write: SQLite
    # could otherwise try to recover it rather than only reserve it.
    TeamStorage.verify_files(path)
    _physical_budget(path)
    if os.path.lexists(path.with_name(path.name + "-journal")):
        raise WithdrawalConflict("Source rollback journal requires operator reconciliation.")
    with closing(
        sqlite3.connect(path.resolve().as_uri() + "?mode=rw", uri=True, timeout=0.1)
    ) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA trusted_schema=OFF")
        conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, MAX_SOURCE_ROW_BYTES)
        # Acquire reservation before reading rows, then forbid source writes
        # through this private connection as well.
        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.execute("PRAGMA query_only=ON")
            if conn.execute("PRAGMA query_only").fetchone()[0] != 1:
                raise WithdrawalConflict("Source reservation is not query-only.")
            yield conn
        finally:
            conn.rollback()


@asynccontextmanager
async def _reserved_source(
    storage: TeamStorage,
    space: str,
    expected: WithdrawalScope,
    *,
    requested: Sequence[str],
) -> AsyncIterator[tuple[SourceObservation, tuple[int, int]]]:
    """Private cooperative SQLite writer reservation, never a service or restore fence.

    Open an existing source only, refuse known rollback journals, and do not set
    journal mode or write source content. SQLite may manage WAL sidecars. The
    caller must prove offline stop/drain independently; only SQLite writers on
    this same file are serialized here.
    """
    selected = validated_ids(requested, MAX_RECORDS)
    if not selected:
        raise WithdrawalConflict("Requested dependency record unavailable.")
    try:
        scope = WithdrawalScope.model_validate(expected)
        path = _verified_path(storage, space, scope)
        before = path.stat()
        with _open_reserved_source(path) as conn:
            # No external I/O awaits while reserved; these store reads are
            # SQLite-only, and the coordinator's other operations are synchronous.
            inventory = await _inventory(conn, space, scope, exact_source=True)
            closure = review_closure(inventory, selected)
            reviewed = SourceObservation(closure, _content_digest(conn, inventory, closure))
            _recheck_identity(storage, space, scope, before)
            yield reviewed, (before.st_dev, before.st_ino)
            # A restore can still replace the pathname. Do not return success
            # if the check detects this, even after the other store's durable
            # operation; that state requires reconciliation.
            _recheck_identity(storage, space, scope, before)
    except WithdrawalConflict:
        raise
    except (OSError, sqlite3.Error, ValidationError, ValueError, TypeError, RecursionError):
        raise WithdrawalConflict("Source reservation unavailable or invalid.") from None
