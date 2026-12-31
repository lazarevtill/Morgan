"""Where team spaces are kept, and the proof that a database is the one that belongs there.

``spaces.json`` in the data directory records the deployment and every space it has had. Each
database carries the same deployment and space identity, and so does every copy of it.
"""

from __future__ import annotations

import contextlib
import json
import os
import sqlite3
import stat
from collections.abc import Iterator
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import Field

from morgan_brain.memory.store.db import prepare_readonly, readonly_uri
from morgan_brain.memory.store.transactions import read_transaction
from morgan_brain.posix_locks import fcntl
from morgan_brain.surfaces.team_config import SLUG, Strict

MARKER = ".morgan-team-v1"
MARKER_CONTENT = "morgan team memory v1\n"
LEDGER = "spaces.json"


class SpaceRefused(ValueError):
    """The database of a space is absent, retired, or not the recorded one."""


class _Space(Strict):
    id: str = Field(pattern=r"^[0-9a-f]{32}$")
    state: Literal["active", "retired"] = "active"


class _Ledger(Strict):
    version: Literal[1] = 1
    deployment: str = Field(pattern=r"^[0-9a-f]{32}$")
    spaces: dict[str, _Space] = Field(default_factory=dict)


@dataclass(frozen=True)
class Identity:
    deployment: str
    space_id: str


def private_directory(path: Path) -> None:
    path.mkdir(mode=0o700, exist_ok=True)
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError("Team data directories must be owned by the service and private")


def _private_file(path: Path) -> None:
    info = path.lstat()
    if (
        not stat.S_ISREG(info.st_mode)
        or info.st_uid != os.getuid()
        or info.st_nlink != 1
        or info.st_mode & 0o077
    ):
        raise ValueError("Team storage requires owner-only regular files with no links")


def _create_file(path: Path) -> None:
    os.close(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))


def sidecars(database: Path) -> list[Path]:
    return [database.with_name(database.name + suffix) for suffix in ("-wal", "-shm", "-journal")]


def _identity(conn: sqlite3.Connection, space: str) -> Identity | None:
    """The identity recorded in a database of *space*; ``None`` if it has none or is empty."""
    tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_schema WHERE type = 'table'")}
    if "morgan_team_space" not in tables:
        if tables:
            raise SpaceRefused("Refusing an unrecognized team database")
        return None
    if [tuple(row) for row in conn.execute("SELECT space FROM morgan_team_space")] != [(space,)]:
        raise SpaceRefused("Team database belongs to another space")
    if "morgan_team_identity" not in tables:
        return None
    rows = conn.execute("SELECT deployment, space_id FROM morgan_team_identity").fetchall()
    if len(rows) != 1:
        raise SpaceRefused("Team database has no single identity")
    return Identity(*rows[0])


def read_identity(path: Path, space: str) -> Identity | None:
    with contextlib.closing(sqlite3.connect(readonly_uri(path), uri=True, timeout=0.1)) as conn:
        return _identity(conn, space)


def _stamp(path: Path, space: str, identity: Identity) -> Identity:
    """Bind a new database, or one written before identities, unless another process has."""
    with contextlib.closing(sqlite3.connect(path, timeout=0.1)) as conn:
        conn.execute("BEGIN IMMEDIATE")
        if (found := _identity(conn, space)) is not None:
            return found
        conn.execute("CREATE TABLE IF NOT EXISTS morgan_team_space (space TEXT NOT NULL)")
        if not conn.execute("SELECT 1 FROM morgan_team_space").fetchone():
            conn.execute("INSERT INTO morgan_team_space VALUES (?)", (space,))
        conn.execute(
            "CREATE TABLE morgan_team_identity (deployment TEXT NOT NULL, space_id TEXT NOT NULL)"
        )
        conn.execute(
            "INSERT INTO morgan_team_identity VALUES (?, ?)",
            (identity.deployment, identity.space_id),
        )
        conn.commit()
    return identity


class TeamStorage:
    """The data directory of one deployment. Reads its record anew for every operation, so an
    operator command takes effect in a running service."""

    def __init__(self, root: Path) -> None:
        self.root = root

    @classmethod
    def prepare(cls, root: Path, spaces: frozenset[str]) -> TeamStorage:
        """Open the directory, or start a new one, and refuse a retired space."""
        private_directory(root)
        marker = root / MARKER
        if not os.path.lexists(marker):
            if any(root.iterdir()):
                raise ValueError("Use a new, empty data directory for team memory")
            _create_file(marker)
            marker.write_text(MARKER_CONTENT, encoding="utf-8", newline="\n")
        storage = cls(root)
        storage.verify_root()
        if not os.path.lexists(root / LEDGER):
            with storage._locked():
                if not os.path.lexists(root / LEDGER):
                    storage._write(storage._first_ledger(spaces))
        if retired := spaces & storage.retired():
            raise SpaceRefused(f"Retired spaces are configured: {', '.join(sorted(retired))}")
        return storage

    def verify_root(self) -> None:
        marker = self.root / MARKER
        _private_file(marker)
        with marker.open(encoding="utf-8") as source:
            if source.read(len(MARKER_CONTENT) + 1) != MARKER_CONTENT:
                raise ValueError("Unrecognized team data directory")

    def _first_ledger(self, spaces: frozenset[str]) -> _Ledger:
        """Databases that already carry an identity were restored without their record: a
        configured space with no database is then a lost one, not a new one."""
        found = (path.parent.name for path in self.root.glob("*/morgan.db"))
        present = {space for space in found if SLUG.fullmatch(space)}
        known: dict[str, Identity] = {}
        for space in present:
            with contextlib.suppress(ValueError, OSError, sqlite3.Error):  # Refused when opened.
                _private_file(self.path(space))
                if (identity := read_identity(self.path(space), space)) is not None:
                    known[space] = identity
        deployments = {identity.deployment for identity in known.values()}
        if len(deployments) > 1:
            raise SpaceRefused("The data directory holds databases of several deployments")
        if not deployments:
            return _Ledger(deployment=uuid4().hex)
        lost = {space: _Space(id=uuid4().hex) for space in spaces - present}
        return _Ledger(
            deployment=deployments.pop(),
            spaces=lost | {space: _Space(id=found.space_id) for space, found in known.items()},
        )

    def path(self, space: str) -> Path:
        if not SLUG.fullmatch(space):
            raise SpaceRefused("Invalid space name")
        return self.root / space / "morgan.db"

    def ledger(self) -> _Ledger:
        path = self.root / LEDGER
        _private_file(path)
        return _Ledger.model_validate(json.loads(path.read_text(encoding="utf-8")))

    def _write(self, ledger: _Ledger) -> None:
        partial = self.root / f"{LEDGER}.partial"
        partial.unlink(missing_ok=True)
        _create_file(partial)
        with partial.open("w", encoding="utf-8") as target:
            target.write(ledger.model_dump_json(indent=2))
            target.flush()
            os.fsync(target.fileno())
        os.replace(partial, self.root / LEDGER)

    @contextlib.contextmanager
    def _locked(self) -> Iterator[None]:
        with (self.root / MARKER).open(encoding="utf-8") as marker:
            fcntl.flock(marker, fcntl.LOCK_EX)
            yield

    def record(self, space: str, entry: _Space) -> None:
        with self._locked():
            ledger = self.ledger()
            ledger.spaces[space] = entry
            self._write(ledger)

    def retired(self) -> set[str]:
        return {name for name, entry in self.ledger().spaces.items() if entry.state == "retired"}

    def database(self, space: str) -> Path:
        """The verified database of *space*, created only if the space was never recorded."""
        ledger = self.ledger()
        entry = ledger.spaces.get(space)
        path = self.path(space)
        if entry is not None:
            if entry.state == "retired":
                raise SpaceRefused("The space is retired")
            if not os.path.lexists(path):
                raise SpaceRefused("The recorded database of the space is missing")
        private_directory(path.parent)
        # Pre-create the database before SQLite mode/sidecar handling. Fail closed on
        # imported symlinks, hard links and foreign files, even in the private data root.
        with contextlib.suppress(FileExistsError):
            _create_file(path)
        self.verify_files(path)
        identity = read_identity(path, space)
        if entry is None:
            wanted = Identity(ledger.deployment, uuid4().hex)
            identity = identity or _stamp(path, space, wanted)
        self.require(ledger, space, identity)
        if entry is None and identity is not None:
            self.record(space, _Space(id=identity.space_id))
        return path

    def existing(self, space: str) -> Path | None:
        """The verified database of *space*, or None before its first use. Changes nothing."""
        with self._existing(space) as active:
            return active[0] if active else None

    @contextlib.contextmanager
    def _existing(self, space: str) -> Iterator[tuple[Path, sqlite3.Connection] | None]:
        """Hold the snapshot used to verify the space identity until the reader finishes."""
        ledger = self.ledger() if os.path.lexists(self.root / LEDGER) else None
        entry = ledger.spaces.get(space) if ledger else None
        path = self.path(space)
        if entry is not None and entry.state == "retired":
            raise SpaceRefused("The space is retired")
        if not os.path.lexists(path):
            if entry is not None:
                raise SpaceRefused("The recorded database of the space is missing")
            yield None
            return
        self.verify_files(path)
        with (
            contextlib.closing(
                sqlite3.connect(readonly_uri(path), uri=True, timeout=0.1, check_same_thread=False)
            ) as conn,
            read_transaction(conn),
        ):
            identity = _identity(conn, space)
            if ledger is not None and (entry is not None or identity is not None):
                self.require(ledger, space, identity)
            yield path, conn

    def evidence_namespace(self, conn: sqlite3.Connection, space: str) -> str:
        """Return an opaque namespace from the same open evidence snapshot, not caller IDs."""
        ledger = self.ledger()
        entry = ledger.spaces.get(space)
        if entry is None or entry.state != "active":
            raise SpaceRefused("Space identity unavailable")
        identity = _identity(conn, space)
        self.require(ledger, space, identity)
        if identity is None:
            raise SpaceRefused("Space identity unavailable")
        namespace = f"morgan.evidence.namespace.v1:{identity.deployment}:{identity.space_id}"
        return sha256(namespace.encode("ascii")).hexdigest()

    def inspect(self, space: str) -> str:
        """``ready`` or ``new``, or the refusal its first request would meet. Changes nothing."""
        path = self.existing(space)
        if path is None:
            return "new"
        with contextlib.closing(sqlite3.connect(readonly_uri(path), uri=True)) as conn:
            if conn.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                raise SpaceRefused("The database of the space is damaged")
        return "ready"

    @contextlib.contextmanager
    def evidence_snapshot(self, space: str) -> Iterator[sqlite3.Connection | None]:
        """Yield a read-only snapshot or None for a new or provisioned-empty space.

        Offline provisioning creates only identity tables. Identity and privacy are
        checked first; the scan of the whole file stays in ``inspect``, because this
        runs on every request. A partial or otherwise unfamiliar schema must reach the
        full reader and fail closed, not be treated as an empty space.
        """
        with self._existing(space) as active:
            if active is None:
                yield None
                return
            _, conn = active
            schema = set(conn.execute("SELECT type,name FROM sqlite_schema"))
            if (
                schema == {("table", "morgan_team_space"), ("table", "morgan_team_identity")}
                and conn.execute("PRAGMA user_version").fetchone()[0] == 0
                and conn.execute("PRAGMA application_id").fetchone()[0] == 0
            ):
                yield None
                return
            prepare_readonly(conn)
            yield conn

    @staticmethod
    def verify_files(path: Path) -> None:
        _private_file(path)
        for sidecar in sidecars(path):
            with contextlib.suppress(FileNotFoundError):  # SQLite may checkpoint concurrently.
                _private_file(sidecar)

    @staticmethod
    def require(ledger: _Ledger, space: str, identity: Identity | None) -> None:
        """Refuse a database or copy that is not the recorded *space* of this deployment."""
        entry = ledger.spaces.get(space)
        if identity is None or identity.deployment != ledger.deployment:
            raise SpaceRefused("The database does not belong to this deployment")
        if entry is not None and identity.space_id != entry.id:
            raise SpaceRefused("The database belongs to an earlier space of this name")

    def create(self, space: str) -> Path:
        """Start an empty space: a name never used here, or one whose data was retired."""
        entry = self.ledger().spaces.get(space)
        if entry is not None and entry.state == "active":
            raise SpaceRefused("The space already exists")
        path = self.path(space)
        if any(map(os.path.lexists, (path, *sidecars(path)))):
            raise SpaceRefused("Files of an earlier space of this name are still present")
        private_directory(path.parent)
        _create_file(path)
        fresh = _Space(id=uuid4().hex)
        _stamp(path, space, Identity(self.ledger().deployment, fresh.id))
        self.record(space, fresh)
        return path

    def retire(self, space: str) -> None:
        """Refuse the space from now on. Its files are the caller's to erase."""
        entry = self.ledger().spaces[space]
        self.record(space, _Space(id=entry.id, state="retired"))
