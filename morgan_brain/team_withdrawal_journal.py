"""Private SQLite withdrawal journal experiment, not an authority or serving gate.

The independently trusted local operator must coordinate one offline writer and
retain checkpoints outside journal/content rollback. No agent or runtime uses
this module, and no source observation or service admission is proved here.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import sqlite3
import stat
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from pydantic import ValidationError

from morgan_brain.memory.store.transactions import read_transaction, write_transaction
from morgan_brain.team_withdrawal_checkpoint import (
    MAX_RECEIPTS,
    Anchor,
    JournalObservation,
    RetainedCheckpoint,
    ReviewedIntent,
)
from morgan_brain.team_withdrawal_types import WithdrawalConflict, WithdrawalScope

MAX_JOURNAL_BYTES = 4 * 1024 * 1024
MAX_ENTRY_BYTES = 2048
_APP_ID = 0x4D57444A
_DB = "journal.db"
_NONCE = re.compile(r"^[0-9a-f]{32}$")
_IDENTITY_DDL = (
    "CREATE TABLE identity (singleton INTEGER PRIMARY KEY CHECK(singleton=1), "
    "deployment TEXT NOT NULL, space_id TEXT NOT NULL, nonce TEXT NOT NULL) STRICT"
)
_ENTRY_DDL = "CREATE TABLE entries (generation INTEGER PRIMARY KEY, intent TEXT NOT NULL) STRICT"
_SCHEMA = {("table", "identity", _IDENTITY_DDL), ("table", "entries", _ENTRY_DDL)}


def _refuse() -> WithdrawalConflict:
    return WithdrawalConflict("Private withdrawal journal unavailable or inconsistent.")


def _canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
        "ascii"
    )


def _digest(domain: bytes, value: object) -> str:
    return sha256(domain + b"\0" + _canonical(value)).hexdigest()


def _genesis(scope: WithdrawalScope, nonce: str) -> Anchor:
    return Anchor(
        generation=0,
        head=_digest(
            b"morgan.withdrawal.journal.genesis.v1", [scope.model_dump(mode="json"), nonce]
        ),
    )


def _next(intent: ReviewedIntent) -> Anchor:
    return Anchor(
        generation=intent.prior.generation + 1,
        head=_digest(
            b"morgan.withdrawal.journal.entry.v1",
            intent.model_dump(mode="json", exclude={"next_anchor"}),
        ),
    )


@dataclass(frozen=True)
class _State:
    observation: JournalObservation
    entries: tuple[ReviewedIntent, ...]


def _private(info: os.stat_result, *, directory: bool = False) -> None:
    kind = stat.S_ISDIR if directory else stat.S_ISREG
    if not kind(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise _refuse()
    if not directory and info.st_nlink != 1:
        raise _refuse()


def _same(first: os.stat_result, second: os.stat_result) -> bool:
    return (first.st_dev, first.st_ino) == (second.st_dev, second.st_ino)


def _root_info(root: Path) -> os.stat_result:
    if os.name != "posix" or not root.is_absolute() or root.parent.resolve() != root.parent:
        raise _refuse()
    info = root.lstat()
    _private(info, directory=True)
    return info


def _file_info(root: Path, *, new_empty: bool = False) -> os.stat_result:
    path = root / _DB
    info = path.lstat()
    _private(info)
    if info.st_size > MAX_JOURNAL_BYTES:
        raise _refuse()
    # Do not open a hot or ambiguous journal and let SQLite implicitly recover it.
    if any(os.path.lexists(str(path) + suffix) for suffix in ("-journal", "-wal", "-shm")):
        raise _refuse()
    # A cleanly closed WAL database may have no sidecars until opened; refuse
    # its header before SQLite can create them. Only explicit provisioning may
    # inspect a newly created empty file.
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        opened = os.fstat(fd)
        _private(opened)
        if not _same(info, opened) or opened.st_size > MAX_JOURNAL_BYTES:
            raise _refuse()
        header = os.read(fd, 100)
        if new_empty:
            if opened.st_size != 0 or header:
                raise _refuse()
        elif (
            len(header) != 100
            or header[:16] != b"SQLite format 3\x00"
            or header[18:20] != b"\x01\x01"
        ):
            raise _refuse()
    finally:
        os.close(fd)
    if not _same(info, path.lstat()):
        raise _refuse()
    return info


def _verify_identity(root: Path, directory: os.stat_result, database: os.stat_result) -> None:
    if not _same(directory, _root_info(root)) or not _same(database, _file_info(root)):
        raise _refuse()


def _flush(root: Path, directory: os.stat_result, database: os.stat_result) -> None:
    _verify_identity(root, directory, database)
    root_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        if not _same(directory, os.fstat(root_fd)):
            raise _refuse()
        fd = os.open(_DB, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=root_fd)
        try:
            info = os.fstat(fd)
            _private(info)
            if not _same(database, info):
                raise _refuse()
            os.fsync(fd)
        finally:
            os.close(fd)
        os.fsync(root_fd)
    finally:
        os.close(root_fd)
    _verify_identity(root, directory, database)


def _budget(conn: sqlite3.Connection) -> None:
    pages = conn.execute("PRAGMA page_count").fetchone()[0]
    size = conn.execute("PRAGMA page_size").fetchone()[0]
    if pages < 0 or size <= 0 or pages * size > MAX_JOURNAL_BYTES:
        raise _refuse()


def _schema(conn: sqlite3.Connection) -> None:
    _budget(conn)
    if conn.execute("PRAGMA application_id").fetchone()[0] != _APP_ID:
        raise _refuse()
    if conn.execute("PRAGMA user_version").fetchone()[0] != 1:
        raise _refuse()
    if conn.execute("PRAGMA journal_mode").fetchone()[0] != "delete":
        raise _refuse()
    rows = conn.execute("SELECT type,name,sql FROM sqlite_schema LIMIT 3").fetchmany(3)
    if len(rows) != 2 or set(rows) != _SCHEMA:
        raise _refuse()


def _initial(conn: sqlite3.Connection, scope: WithdrawalScope) -> Anchor:
    if conn.execute("SELECT COUNT(*) FROM identity").fetchone()[0] != 1:
        raise _refuse()
    if (
        conn.execute(
            "SELECT 1 FROM identity WHERE length(CAST(deployment AS BLOB))!=32 "
            "OR length(CAST(space_id AS BLOB))!=32 OR length(CAST(nonce AS BLOB))!=32 LIMIT 1"
        ).fetchone()
        is not None
    ):
        raise _refuse()
    rows = conn.execute(
        "SELECT deployment=?,space_id=?,nonce FROM identity WHERE singleton=1 LIMIT 2",
        (scope.deployment, scope.space_id),
    ).fetchmany(2)
    if len(rows) != 1 or rows[0][:2] != (1, 1):
        raise _refuse()
    nonce = rows[0][2]
    if not isinstance(nonce, str) or not _NONCE.fullmatch(nonce):
        raise _refuse()
    return _genesis(scope, nonce)


def _entry_bytes(intent: ReviewedIntent) -> bytes:
    data = _canonical(intent.model_dump(mode="json"))
    if len(data) > MAX_ENTRY_BYTES:
        raise _refuse()
    return data


def _read(conn: sqlite3.Connection, scope: WithdrawalScope) -> _State:
    if not conn.in_transaction:
        raise _refuse()
    _schema(conn)
    anchor = _initial(conn, scope)
    count = conn.execute("SELECT COUNT(*) FROM entries").fetchone()[0]
    if count > MAX_RECEIPTS:
        raise _refuse()
    if (
        conn.execute(
            "SELECT 1 FROM entries WHERE typeof(intent)!='text' "
            "OR length(CAST(intent AS BLOB))>? LIMIT 1",
            (MAX_ENTRY_BYTES,),
        ).fetchone()
        is not None
    ):
        raise _refuse()
    entries = []
    receipts = set()
    for generation, raw in conn.execute(
        "SELECT generation,intent FROM entries ORDER BY generation"
    ):
        intent = ReviewedIntent.model_validate_json(raw)
        if _entry_bytes(intent) != raw.encode("ascii"):
            raise _refuse()
        if (
            intent.scope != scope
            or intent.prior != anchor
            or intent.next_anchor != _next(intent)
            or generation != intent.next_anchor.generation
            or intent.receipt_id in receipts
        ):
            raise _refuse()
        entries.append(intent)
        receipts.add(intent.receipt_id)
        anchor = intent.next_anchor
    if len(entries) != count:
        raise _refuse()
    return _State(JournalObservation(scope=scope, anchor=anchor), tuple(entries))


def _pending(checkpoint: RetainedCheckpoint, intent: ReviewedIntent) -> None:
    entry = checkpoint.inspect(intent.scope)
    if (
        entry.retired
        or entry.current != intent.prior
        or entry.pending is None
        or entry.pending.phase != "prepared"
        or entry.pending.intent != intent
    ):
        raise _refuse()


class PrivateWithdrawalJournal:
    """One explicit journal incarnation for an independently known space."""

    def __init__(self, root: Path, scope: WithdrawalScope) -> None:
        self._root = root
        self._scope = WithdrawalScope.model_validate(scope)
        self.observe()

    @classmethod
    def provision(cls, root: Path, scope: WithdrawalScope) -> PrivateWithdrawalJournal:
        """Create only a NEW private journal; never infer recovery or enrollment."""
        try:
            scope = WithdrawalScope.model_validate(scope)
            if os.name != "posix" or not root.is_absolute() or root.parent.resolve() != root.parent:
                raise _refuse()
            root.mkdir(mode=0o700)
            directory = _root_info(root)
            path = root / _DB
            os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600))
            database = _file_info(root, new_empty=True)
            with closing(sqlite3.connect(path.as_uri() + "?mode=rw", uri=True, timeout=0)) as conn:
                conn.execute("PRAGMA journal_mode=DELETE")
                conn.execute("PRAGMA synchronous=EXTRA")
                with write_transaction(conn):
                    conn.execute("PRAGMA application_id=1297564746")  # 0x4D57444A
                    conn.execute("PRAGMA user_version=1")
                    conn.execute(_IDENTITY_DDL)
                    conn.execute(_ENTRY_DDL)
                    conn.execute(
                        "INSERT INTO identity VALUES (1,?,?,?)",
                        (scope.deployment, scope.space_id, secrets.token_hex(16)),
                    )
            _flush(root, directory, database)
            parent = os.open(root.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            try:
                os.fsync(parent)
            finally:
                os.close(parent)
            return cls(root, scope)
        except (OSError, sqlite3.Error, ValueError, TypeError, ValidationError, RecursionError):
            raise _refuse() from None

    @contextmanager
    def _connect(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        try:
            directory = _root_info(self._root)
            database = _file_info(self._root)
            uri = (self._root / _DB).as_uri() + ("?mode=rw" if write else "?mode=ro")
            with closing(sqlite3.connect(uri, uri=True, timeout=0)) as conn:
                conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, MAX_ENTRY_BYTES)
                conn.execute("PRAGMA trusted_schema=OFF")
                if write:
                    conn.execute("PRAGMA synchronous=EXTRA")
                    if conn.execute("PRAGMA synchronous").fetchone()[0] != 3:
                        raise _refuse()
                else:
                    conn.execute("PRAGMA query_only=ON")
                yield conn
            if write:
                _flush(self._root, directory, database)
            else:
                _verify_identity(self._root, directory, database)
        except (OSError, sqlite3.Error, ValueError, TypeError, ValidationError, RecursionError):
            raise _refuse() from None

    def _state(self) -> _State:
        with self._connect() as conn, read_transaction(conn):
            return _read(conn, self._scope)

    def observe(self) -> JournalObservation:
        """Recompute the actual bounded chain; no proof of current policy by itself."""
        return self._state().observation

    def verify_committed(self, intent: ReviewedIntent) -> JournalObservation:
        """Private operator read-only proof of the exact last committed journal intent."""
        try:
            intent = ReviewedIntent.model_validate(intent)
            if intent.scope != self._scope or intent.next_anchor != _next(intent):
                raise _refuse()
            state = self._state()
            if state.observation.anchor != intent.next_anchor or state.entries[-1:] != (intent,):
                raise _refuse()
        except (OSError, sqlite3.Error, ValueError, TypeError, ValidationError, RecursionError):
            raise _refuse() from None
        return state.observation

    def plan(
        self, *, receipt_id: str, record_id: str, declaration_sha256: str, content_sha256: str
    ) -> ReviewedIntent:
        """Bind an externally reviewed source's metadata to the verified actual prior."""
        state = self._state()
        prior = state.observation.anchor
        if prior.generation >= MAX_RECEIPTS or any(
            entry.receipt_id == receipt_id for entry in state.entries
        ):
            raise _refuse()
        try:
            intent = ReviewedIntent(
                scope=self._scope,
                receipt_id=receipt_id,
                record_id=record_id,
                declaration_sha256=declaration_sha256,
                content_sha256=content_sha256,
                prior=prior,
                next_anchor=Anchor(generation=prior.generation + 1, head="0" * 64),
            )
            return ReviewedIntent.model_validate(
                intent.model_copy(update={"next_anchor": _next(intent)})
            )
        except (ValueError, TypeError, ValidationError, RecursionError):
            raise _refuse() from None

    def append(self, intent: ReviewedIntent, checkpoint: RetainedCheckpoint) -> JournalObservation:
        """Append only an exact retained prepared intent; no source or admission verification."""
        try:
            intent = ReviewedIntent.model_validate(intent)
            if intent.scope != self._scope or intent.next_anchor != _next(intent):
                raise _refuse()
            with self._connect(write=True) as conn, write_transaction(conn):
                state = _read(conn, self._scope)
                _pending(checkpoint, intent)
                if state.observation.anchor == intent.prior:
                    if len(state.entries) >= MAX_RECEIPTS or any(
                        item.receipt_id == intent.receipt_id for item in state.entries
                    ):
                        raise _refuse()
                    conn.execute(
                        "INSERT INTO entries VALUES (?,?)",
                        (intent.next_anchor.generation, _entry_bytes(intent).decode("ascii")),
                    )
                    _budget(conn)
                elif state.observation.anchor != intent.next_anchor or state.entries[-1:] != (
                    intent,
                ):
                    raise _refuse()
                _pending(checkpoint, intent)
            observation = self.observe()
            if observation.anchor != intent.next_anchor:
                raise _refuse()
            _pending(checkpoint, intent)
        except (OSError, sqlite3.Error, ValueError, TypeError, ValidationError, RecursionError):
            raise _refuse() from None
        return observation
