"""Internal, operator-private monotonic withdrawal decisions (not a disclosure gate).

An independent trusted caller must retain the latest scoped anchor outside this
database. No CLI, agent tool or memory reader uses this store. A recorded
decision does not yet change disclosure; see docs/decisions/team-item-withdrawal.md.
"""

from __future__ import annotations

import json
import os
import sqlite3
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from morgan_brain.memory.store.transactions import read_transaction, write_transaction

_APP_ID = 0x4D574452  # MWDR; not a note or observation journal.
_ID = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_.:-]{1,128}$")]
_SCOPE_ID = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{32}$")]
_DIGEST = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]


class WithdrawalConflict(ValueError):
    """The authority or independently retained checkpoint cannot be verified."""


class _Strict(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        frozen=True,
        hide_input_in_errors=True,
        revalidate_instances="always",
    )


class WithdrawalScope(_Strict):
    deployment: _SCOPE_ID
    space_id: _SCOPE_ID


class WithdrawalAnchor(_Strict):
    scope: WithdrawalScope
    generation: int = Field(ge=0)
    head: _DIGEST


class WithdrawalDecision(_Strict):
    """Exact operator-reviewed intent; no remembered content or authority from text."""

    scope: WithdrawalScope
    receipt_id: _ID
    record_id: _ID
    preview_sha256: _DIGEST


class _Entry(_Strict):
    generation: int = Field(gt=0)
    previous: _DIGEST
    decision: WithdrawalDecision


@dataclass(frozen=True)
class WithdrawalAppend:
    """Prospective checkpoint: caller must retain it independently before any use."""

    next_anchor: WithdrawalAnchor
    replayed: bool


@dataclass(frozen=True)
class WithdrawalState:
    anchor: WithdrawalAnchor
    record_ids: frozenset[str]


def _digest(domain: bytes, value: BaseModel) -> str:
    data = json.dumps(value.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return sha256(domain + b"\0" + data.encode("utf-8")).hexdigest()


def genesis(scope: WithdrawalScope) -> WithdrawalAnchor:
    """A new incarnation's explicit enrollment anchor, not a recovery default."""
    return WithdrawalAnchor(
        scope=scope, generation=0, head=_digest(b"morgan.withdrawal.genesis.v1", scope)
    )


def _next(scope: WithdrawalScope, entry: _Entry) -> WithdrawalAnchor:
    return WithdrawalAnchor(
        scope=scope,
        generation=entry.generation,
        head=_digest(b"morgan.withdrawal.entry.v1", entry),
    )


def _private_regular(path: Path) -> None:
    info = path.lstat()
    if (
        not stat.S_ISREG(info.st_mode)
        or info.st_uid != os.getuid()
        or info.st_nlink != 1
        or info.st_mode & 0o077
    ):
        raise WithdrawalConflict("Withdrawal authority requires private regular files.")


def _private_parent(path: Path) -> None:
    if os.name != "posix" or not path.is_absolute() or path.parent != path.parent.resolve():
        raise WithdrawalConflict("Withdrawal authority requires an absolute private POSIX path.")
    info = path.parent.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise WithdrawalConflict("Withdrawal authority directory must be private.")


def _existing(path: Path) -> None:
    _private_parent(path)
    _private_regular(path)
    for suffix in ("-journal", "-wal", "-shm"):
        sidecar = path.with_name(path.name + suffix)
        if os.path.lexists(sidecar):
            _private_regular(sidecar)


def _connect(path: Path) -> sqlite3.Connection:
    """Open existing only; a missing or replaced path cannot create an empty database."""
    _existing(path)
    uri = path.as_uri() + "?mode=rw"
    conn = sqlite3.connect(uri, uri=True, timeout=5)
    try:
        conn.execute("PRAGMA trusted_schema=OFF")
        conn.execute("PRAGMA synchronous=FULL")
    except BaseException:
        conn.close()
        raise
    return conn


class WithdrawalAuthority:
    """One incarnation-specific authority database. All operations require an anchor.

    Enrollment must be explicitly authorized by the caller. This internal store
    cannot verify event existence, preview contents, operator identity or independent
    checkpoint persistence; those remain mandatory integration gates.
    """

    def __init__(self, path: Path, scope: WithdrawalScope) -> None:
        self._scope = WithdrawalScope.model_validate(scope)
        self._path = path
        self._fenced = False
        try:
            _existing(path)
            info = path.stat()
            self._identity = (info.st_dev, info.st_ino)
            self._conn = _connect(path)
        except (OSError, sqlite3.Error):
            raise WithdrawalConflict("Withdrawal authority unavailable.") from None
        try:
            with read_transaction(self._conn):
                self._verify_schema()
        except (OSError, sqlite3.Error, ValidationError, WithdrawalConflict):
            self._conn.close()
            raise WithdrawalConflict("Withdrawal authority invalid or foreign.") from None

    @classmethod
    def enroll(cls, path: Path, *, initial: WithdrawalAnchor) -> WithdrawalAuthority:
        """Explicitly create a fresh authority; never call for a lost or old incarnation."""
        initial = WithdrawalAnchor.model_validate(initial)
        if initial != genesis(initial.scope):
            raise WithdrawalConflict("Enrollment requires an explicit genesis anchor.")
        try:
            _private_parent(path)
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            os.close(fd)
            conn = _connect(path)
            try:
                with write_transaction(conn):
                    conn.execute("CREATE TABLE authority_scope (scope TEXT NOT NULL)")
                    conn.execute(
                        "INSERT INTO authority_scope VALUES (?)", (initial.scope.model_dump_json(),)
                    )
                    conn.execute(
                        "CREATE TABLE decisions (generation INTEGER PRIMARY KEY, "
                        "receipt_id TEXT UNIQUE NOT NULL, entry TEXT NOT NULL, "
                        "digest TEXT NOT NULL)"
                    )
                    conn.execute("PRAGMA application_id=0x4D574452")
                    conn.execute("PRAGMA user_version=1")
            finally:
                conn.close()
            # A missing directory entry after a crash is detected by the retained anchor.
            parent_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(parent_fd)
            finally:
                os.close(parent_fd)
        except (OSError, sqlite3.Error):
            raise WithdrawalConflict("Withdrawal authority enrollment failed.") from None
        return cls(path, initial.scope)

    def close(self) -> None:
        if self._fenced:
            raise WithdrawalConflict("Withdrawal authority fence is held.")
        self._conn.close()

    @contextmanager
    def hold(self, *, expected: WithdrawalAnchor) -> Iterator[WithdrawalState]:
        """Serialize a short, local SQLite-only operation against authority appends.

        Not an external-response lease. No provider, network or real asynchronous
        I/O may execute inside this context; keep ordinary service integration off.
        """
        if self._fenced or self._conn.in_transaction:
            raise WithdrawalConflict("Withdrawal authority fence is held.")
        try:
            with write_transaction(self._conn):
                self._fenced = True
                try:
                    state = self.verify(expected=expected)
                    yield state
                    if self.verify(expected=expected) != state:
                        raise WithdrawalConflict("Withdrawal authority changed inside fence.")
                finally:
                    self._fenced = False
        except sqlite3.Error:
            raise WithdrawalConflict("Withdrawal authority fence unavailable.") from None

    def _verify_schema(self) -> None:
        _existing(self._path)
        info = self._path.stat()
        if (info.st_dev, info.st_ino) != self._identity:
            raise WithdrawalConflict("Withdrawal authority file changed.")
        if (
            self._conn.execute("PRAGMA application_id").fetchone()[0] != _APP_ID
            or self._conn.execute("PRAGMA user_version").fetchone()[0] != 1
        ):
            raise WithdrawalConflict("Withdrawal authority format is unavailable.")
        objects = self._conn.execute(
            "SELECT type,name FROM sqlite_schema WHERE name NOT LIKE 'sqlite_%'"
        ).fetchall()
        if set(objects) != {("table", "authority_scope"), ("table", "decisions")}:
            raise WithdrawalConflict("Withdrawal authority schema changed.")
        rows = self._conn.execute("SELECT scope FROM authority_scope").fetchall()
        if len(rows) != 1 or WithdrawalScope.model_validate_json(rows[0][0]) != self._scope:
            raise WithdrawalConflict("Withdrawal authority scope differs.")

    def _chain(self) -> tuple[WithdrawalState, dict[str, _Entry]]:
        """Verify every entry and retain no source text; called inside one transaction."""
        self._verify_schema()
        anchor = genesis(self._scope)
        entries: dict[str, _Entry] = {}
        record_ids: set[str] = set()
        for generation, receipt, raw, digest in self._conn.execute(
            "SELECT generation,receipt_id,entry,digest FROM decisions ORDER BY generation"
        ):
            entry = _Entry.model_validate_json(raw)
            if (
                raw != entry.model_dump_json()
                or entry.generation != anchor.generation + 1
                or generation != entry.generation
                or receipt != entry.decision.receipt_id
                or receipt in entries
            ):
                raise WithdrawalConflict("Withdrawal authority entry is inconsistent.")
            if entry.decision.scope != self._scope or entry.previous != anchor.head:
                raise WithdrawalConflict("Withdrawal authority chain is inconsistent.")
            anchor = _next(self._scope, entry)
            if digest != anchor.head:
                raise WithdrawalConflict("Withdrawal authority digest differs.")
            entries[receipt] = entry
            record_ids.add(entry.decision.record_id)
        return WithdrawalState(anchor, frozenset(record_ids)), entries

    def verify(self, *, expected: WithdrawalAnchor) -> WithdrawalState:
        """Ordinary authority read requires the exact retained current anchor."""
        try:
            expected = WithdrawalAnchor.model_validate(expected)
            if expected.scope != self._scope:
                raise WithdrawalConflict("Withdrawal authority scope differs.")
            with read_transaction(self._conn):
                state, _ = self._chain()
                if state.anchor != expected:
                    raise WithdrawalConflict("Withdrawal authority anchor differs.")
                return state
        except (OSError, sqlite3.Error, ValidationError):
            raise WithdrawalConflict("Withdrawal authority invalid.") from None

    def append(
        self, decision: WithdrawalDecision, *, expected: WithdrawalAnchor
    ) -> WithdrawalAppend:
        """Exact replay may reconcile the immediately preceding unacknowledged append."""
        if self._fenced:
            raise WithdrawalConflict("Withdrawal authority fence is held.")
        try:
            decision = WithdrawalDecision.model_validate(decision)
            expected = WithdrawalAnchor.model_validate(expected)
            if decision.scope != self._scope or expected.scope != self._scope:
                raise WithdrawalConflict("Withdrawal authority scope differs.")
            with write_transaction(self._conn):
                state, entries = self._chain()
                if (prior := entries.get(decision.receipt_id)) is not None:
                    return self._replay(prior, decision, expected, state.anchor)
                if state.anchor != expected:
                    raise WithdrawalConflict("Withdrawal authority anchor differs.")
                entry = _Entry(
                    generation=expected.generation + 1, previous=expected.head, decision=decision
                )
                anchor = _next(self._scope, entry)
                self._conn.execute(
                    "INSERT INTO decisions(generation,receipt_id,entry,digest) VALUES(?,?,?,?)",
                    (entry.generation, decision.receipt_id, entry.model_dump_json(), anchor.head),
                )
                return WithdrawalAppend(anchor, False)
        except (OSError, sqlite3.Error, ValidationError):
            raise WithdrawalConflict("Withdrawal authority invalid.") from None

    @staticmethod
    def _replay(
        prior: _Entry,
        decision: WithdrawalDecision,
        expected: WithdrawalAnchor,
        actual: WithdrawalAnchor,
    ) -> WithdrawalAppend:
        if prior.decision != decision:
            raise WithdrawalConflict("Withdrawal receipt differs.")
        # The only stale anchor accepted is the exact predecessor of the last decision
        # being replayed. The caller still needs to persist the returned anchor.
        if expected != actual and not (
            prior.generation == actual.generation
            and expected.generation + 1 == prior.generation
            and expected.head == prior.previous
        ):
            raise WithdrawalConflict("Withdrawal authority anchor differs.")
        return WithdrawalAppend(actual, True)
