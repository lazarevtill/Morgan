"""Operator-owned, tamper-evident observation journal; no agent tool or network access.

An operator must retain the latest head outside this file to detect a rewritten or
truncated chain. A principal that controls both file and anchor can rewrite history.
This records explicit human/application observations, never authorizes their effects.
"""

from __future__ import annotations

import json
import os
import sqlite3
import stat
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, StringConstraints

from morgan_brain.memory.store.transactions import read_transaction, write_transaction

GENESIS = "0" * 64
_APP_ID = 0x4D415544  # MAUD, unrelated to the memory or task database.
_ID = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_.:-]{1,128}$")]
_DIGEST = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]


class AuditConflict(ValueError):
    """An externally tracked head or stable receipt did not match."""


class AuditObservation(BaseModel):
    """A minimal operator observation; never include note text, keys or prompts."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, hide_input_in_errors=True)
    receipt_id: _ID
    space: _ID
    memory_id: _ID
    observer: _ID
    observation_sha256: _DIGEST
    disposition: Literal["observed", "reviewed", "withheld"]


class AuditEntry(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    sequence: int
    previous: _DIGEST
    recorded_at: str
    observation: AuditObservation

    def digest(self) -> str:
        canonical = json.dumps(
            self.model_dump(mode="json"), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return sha256(b"morgan.team.audit.v1\0" + canonical).hexdigest()


def _private_path(path: Path) -> None:
    if os.name != "posix":
        raise ValueError("The audit journal requires an operator-private POSIX directory.")
    if not path.is_absolute() or path.parent != path.parent.resolve():
        raise ValueError("Choose an absolute audit path without symlink parents.")
    parent = path.parent.stat()
    if not stat.S_ISDIR(parent.st_mode) or parent.st_uid != os.getuid() or parent.st_mode & 0o077:
        raise ValueError("The audit directory must be operator-owned and private.")
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        pass
    else:
        os.close(fd)
    info = path.lstat()
    if (
        not stat.S_ISREG(info.st_mode)
        or info.st_uid != os.getuid()
        or info.st_nlink != 1
        or info.st_mode & 0o077
    ):
        raise ValueError("The audit file must be operator-owned, private and unlinked.")


@dataclass(frozen=True)
class AuditAppendResult:
    receipt_sha256: str
    head_sha256: str
    replayed: bool


class AuditJournal:
    """Append-only API, transactional head fencing, independently anchored verification."""

    def __init__(self, path: Path) -> None:
        _private_path(path)
        self._conn = sqlite3.connect(path, timeout=5)
        try:
            self._initialize()
            self._conn.execute("PRAGMA synchronous=FULL")
        except BaseException:
            self._conn.close()
            raise

    def _initialize(self) -> None:
        with write_transaction(self._conn):
            app = self._conn.execute("PRAGMA application_id").fetchone()[0]
            version = self._conn.execute("PRAGMA user_version").fetchone()[0]
            tables = self._conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
            if app == 0 and version == 0 and not tables:
                self._conn.execute(
                    "CREATE TABLE audit_entries (sequence INTEGER PRIMARY KEY, "
                    "receipt_id TEXT UNIQUE NOT NULL, entry TEXT NOT NULL, "
                    "digest TEXT NOT NULL)"
                )
                self._conn.execute("PRAGMA application_id=0x4D415544")
                self._conn.execute("PRAGMA user_version=1")
            elif app != _APP_ID or version != 1 or tables != [("audit_entries",)]:
                raise ValueError("Refusing a foreign or unsupported audit journal.")

    def close(self) -> None:
        self._conn.close()

    def _tail(self) -> tuple[int, str]:
        row = self._conn.execute(
            "SELECT sequence,digest FROM audit_entries ORDER BY sequence DESC LIMIT 1"
        ).fetchone()
        return (0, GENESIS) if row is None else (int(row[0]), str(row[1]))

    def append(self, observation: AuditObservation, *, expected_head: str) -> AuditAppendResult:
        """Record one explicit observation and distinguish a replay from the current head."""
        with write_transaction(self._conn):
            prior = self._conn.execute(
                "SELECT entry,digest FROM audit_entries WHERE receipt_id=?",
                (observation.receipt_id,),
            ).fetchone()
            sequence, previous = self._tail()
            if prior is not None:
                existing = AuditEntry.model_validate_json(prior[0])
                if existing.observation != observation or existing.digest() != prior[1]:
                    raise AuditConflict("Receipt changed or is inconsistent.")
                # A lost acknowledgement of the latest append can be recovered from its
                # old anchor; historical replays need the current independently kept head.
                if expected_head != previous and not (
                    prior[1] == previous and existing.previous == expected_head
                ):
                    raise AuditConflict("Audit head changed; verify the retained anchor.")
                return AuditAppendResult(str(prior[1]), previous, True)
            if previous != expected_head:
                raise AuditConflict("Audit head changed; verify the independently retained anchor.")
            entry = AuditEntry(
                sequence=sequence + 1,
                previous=previous,
                recorded_at=datetime.now(UTC).isoformat(),
                observation=observation,
            )
            digest = entry.digest()
            self._conn.execute(
                "INSERT INTO audit_entries(sequence,receipt_id,entry,digest) VALUES(?,?,?,?)",
                (entry.sequence, observation.receipt_id, entry.model_dump_json(), digest),
            )
            return AuditAppendResult(digest, digest, False)

    def verify(self, *, expected_head: str) -> int:
        """Check the complete chain against an independently kept exact current anchor."""
        with read_transaction(self._conn):
            previous, count = GENESIS, 0
            for seq, receipt, raw, digest in self._conn.execute(
                "SELECT sequence,receipt_id,entry,digest FROM audit_entries ORDER BY sequence"
            ):
                entry = AuditEntry.model_validate_json(raw)
                count += 1
                if (
                    count != seq
                    or count != entry.sequence
                    or entry.observation.receipt_id != receipt
                    or entry.previous != previous
                    or entry.digest() != digest
                ):
                    raise AuditConflict("Audit chain is inconsistent.")
                previous = digest
            if previous != expected_head:
                raise AuditConflict("Audit head differs from the independently retained anchor.")
            return count
