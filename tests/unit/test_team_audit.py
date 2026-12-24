from __future__ import annotations

import os
import sqlite3
from pathlib import Path

import pytest

from morgan_brain.team_audit import GENESIS, AuditConflict, AuditJournal, AuditObservation

pytestmark = pytest.mark.skipif(os.name != "posix", reason="operator-private POSIX audit path")


def record(receipt: str, digest: str = "a" * 64) -> AuditObservation:
    return AuditObservation(
        receipt_id=receipt,
        space="platform",
        memory_id="note-1",
        observer="reviewer",
        observation_sha256=digest,
        disposition="observed",
    )


def test_append_replay_and_independent_head(tmp_path: Path) -> None:
    path = tmp_path / "audit.db"
    journal = AuditJournal(path)
    try:
        assert journal.verify(expected_head=GENESIS) == 0
        first = journal.append(record("one"), expected_head=GENESIS).head_sha256
        assert journal.append(record("one"), expected_head=GENESIS).head_sha256 == first
        with pytest.raises(AuditConflict):
            journal.append(record("one", "b" * 64), expected_head=first)
        with pytest.raises(AuditConflict):
            journal.append(record("two"), expected_head=GENESIS)
        second = journal.append(record("two"), expected_head=first).head_sha256
        assert journal.verify(expected_head=second) == 2
        with pytest.raises(AuditConflict):
            journal.verify(expected_head=first)
    finally:
        journal.close()
    reopened = AuditJournal(path)
    try:
        assert reopened.verify(expected_head=second) == 2
        assert reopened.append(record("two"), expected_head=first).head_sha256 == second
        old = reopened.append(record("one"), expected_head=second)
        assert old.receipt_sha256 == first and old.head_sha256 == second and old.replayed
    finally:
        reopened.close()


def test_detect_rewrite_and_truncation_against_retained_head(tmp_path: Path) -> None:
    path = tmp_path / "audit.db"
    journal = AuditJournal(path)
    first = journal.append(record("one"), expected_head=GENESIS).head_sha256
    second = journal.append(record("two"), expected_head=first).head_sha256
    journal.close()
    with sqlite3.connect(path) as conn:
        conn.execute("DELETE FROM audit_entries WHERE sequence=2")
    journal = AuditJournal(path)
    try:
        with pytest.raises(AuditConflict):
            journal.verify(expected_head=second)
        assert journal.verify(expected_head=first) == 1
    finally:
        journal.close()
    with sqlite3.connect(path) as conn:
        conn.execute("UPDATE audit_entries SET digest=? WHERE sequence=1", ("f" * 64,))
    journal = AuditJournal(path)
    try:
        with pytest.raises(AuditConflict):
            journal.verify(expected_head="f" * 64)
    finally:
        journal.close()


def test_refuse_foreign_and_nonprivate_files(tmp_path: Path) -> None:
    foreign = tmp_path / "foreign.db"
    with sqlite3.connect(foreign) as conn:
        conn.execute("CREATE TABLE unrelated(x)")
    foreign.chmod(0o600)
    with pytest.raises(ValueError, match="foreign"):
        AuditJournal(foreign)
    insecure = tmp_path / "public.db"
    insecure.touch()
    insecure.chmod(0o644)
    with pytest.raises(ValueError, match="private"):
        AuditJournal(insecure)


def test_two_writers_cannot_append_from_same_anchor(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor

    path = tmp_path / "audit.db"
    AuditJournal(path).close()

    def attempt(receipt: str) -> str | None:
        journal = AuditJournal(path)
        try:
            return journal.append(record(receipt), expected_head=GENESIS).head_sha256
        except AuditConflict:
            return None
        finally:
            journal.close()

    with ThreadPoolExecutor(max_workers=2) as workers:
        results = list(workers.map(attempt, ("one", "two")))
    (head,) = [value for value in results if value is not None]
    journal = AuditJournal(path)
    try:
        assert journal.verify(expected_head=head) == 1
    finally:
        journal.close()
