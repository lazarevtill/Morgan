"""Internal authority only; no withdrawal API or memory disclosure change."""

from __future__ import annotations

import os
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from pydantic import ValidationError

from morgan_brain.team_withdrawal import (
    WithdrawalAnchor,
    WithdrawalAuthority,
    WithdrawalConflict,
    WithdrawalDecision,
    WithdrawalScope,
    genesis,
)

pytestmark = pytest.mark.skipif(os.name != "posix", reason="operator-private POSIX path")
SCOPE = WithdrawalScope(deployment="a" * 32, space_id="b" * 32)
OTHER = WithdrawalScope(deployment="a" * 32, space_id="c" * 32)
START = genesis(SCOPE)


def decision(receipt: str, record: str = "record-a") -> WithdrawalDecision:
    return WithdrawalDecision(
        scope=SCOPE, receipt_id=receipt, record_id=record, preview_sha256="d" * 64
    )


def test_exact_replay_and_independent_anchor(tmp_path: Path) -> None:
    path = tmp_path / "authority.db"
    with closing(WithdrawalAuthority.enroll(path, initial=START)) as journal:
        assert journal.verify(expected=START).record_ids == frozenset()
        first = journal.append(decision("one"), expected=START)
        assert not first.replayed and first.next_anchor.generation == 1
        # Commit alone is not an independently retained checkpoint.
        with pytest.raises(WithdrawalConflict):
            journal.verify(expected=START)
        with pytest.raises(WithdrawalConflict):
            journal.append(decision("two"), expected=START)

    # Lost acknowledgement: exact receipt and exact predecessor can reconcile.
    with closing(WithdrawalAuthority(path, SCOPE)) as journal:
        recovered = journal.append(decision("one"), expected=START)
        assert recovered.replayed and recovered.next_anchor == first.next_anchor
        retained = first.next_anchor
        assert journal.verify(expected=retained).record_ids == {"record-a"}
        with pytest.raises(WithdrawalConflict):
            journal.append(decision("one", "other-record"), expected=retained)
        second = journal.append(decision("two", "record-b"), expected=retained)
        assert second.next_anchor.generation == 2
        with pytest.raises(WithdrawalConflict):
            journal.append(decision("one"), expected=START)
        old = journal.append(decision("one"), expected=second.next_anchor)
        assert old.replayed and old.next_anchor == second.next_anchor
        assert journal.verify(expected=second.next_anchor).record_ids == {"record-a", "record-b"}
        with pytest.raises(WithdrawalConflict):
            journal.verify(expected=retained)
        with pytest.raises(WithdrawalConflict):
            journal.verify(
                expected=WithdrawalAnchor(scope=SCOPE, generation=1, head=old.next_anchor.head)
            )


def test_old_snapshot_and_missing_authority_refused_without_modifying_content(
    tmp_path: Path,
) -> None:
    path = tmp_path / "authority.db"
    # Use a wholly independent synthetic content SQLite file; never open it through authority.
    content = tmp_path / "notes.db"
    with closing(sqlite3.connect(content)) as conn:
        conn.execute("CREATE TABLE notes (id TEXT, text TEXT)")
        conn.execute("INSERT INTO notes VALUES (?,?)", ("record-a", "ordinary fictional notes"))
        conn.commit()
    original = content.read_bytes()
    with closing(WithdrawalAuthority.enroll(path, initial=START)) as journal:
        first = journal.append(decision("one"), expected=START).next_anchor
    copy = tmp_path / "saved-policy.db"
    shutil.copyfile(path, copy)
    copy.chmod(0o600)
    with closing(WithdrawalAuthority(path, SCOPE)) as journal:
        latest = journal.append(decision("two", "record-b"), expected=first).next_anchor
    shutil.copyfile(copy, path)
    with closing(WithdrawalAuthority(path, SCOPE)) as journal:
        with pytest.raises(WithdrawalConflict):
            journal.verify(expected=latest)
        with pytest.raises(WithdrawalConflict):
            journal.append(decision("three"), expected=latest)
    path.unlink()
    with pytest.raises(WithdrawalConflict):
        WithdrawalAuthority(path, SCOPE)
    assert not path.exists()
    assert content.read_bytes() == original


def test_foreign_scope_and_bad_enrollment(tmp_path: Path) -> None:
    path = tmp_path / "authority.db"
    with closing(WithdrawalAuthority.enroll(path, initial=START)) as journal:
        with pytest.raises(WithdrawalConflict):
            journal.verify(expected=genesis(OTHER))
        with pytest.raises(WithdrawalConflict):
            journal.append(decision("one").model_copy(update={"scope": OTHER}), expected=START)
    with pytest.raises(WithdrawalConflict):
        WithdrawalAuthority(path, OTHER)
    with pytest.raises(WithdrawalConflict):
        WithdrawalAuthority.enroll(path, initial=START)
    assert not (tmp_path / "bad.db").exists()
    with pytest.raises(WithdrawalConflict):
        WithdrawalAuthority.enroll(
            tmp_path / "bad.db", initial=WithdrawalAnchor(scope=SCOPE, generation=1, head="e" * 64)
        )
    with pytest.raises(ValidationError):
        decision("one", "invalid record id")


def test_malformed_decision_content_is_not_exposed(tmp_path: Path) -> None:
    path = tmp_path / "authority.db"
    with closing(WithdrawalAuthority.enroll(path, initial=START)) as journal:
        retained = journal.append(decision("one"), expected=START).next_anchor
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("UPDATE decisions SET entry=?", ("malformed fixture",))
        conn.commit()
    with closing(WithdrawalAuthority(path, SCOPE)) as journal:
        with pytest.raises(WithdrawalConflict, match="authority invalid") as error:
            journal.verify(expected=retained)
        assert "malformed fixture" not in str(error.value)
        with pytest.raises(WithdrawalConflict):
            journal.append(decision("two"), expected=retained)


def test_foreign_database_is_never_initialized(tmp_path: Path) -> None:
    path = tmp_path / "foreign.db"
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("CREATE TABLE unrelated(value TEXT)")
        conn.commit()
    path.chmod(0o600)
    before = path.read_bytes()
    with pytest.raises(WithdrawalConflict):
        WithdrawalAuthority(path, SCOPE)
    assert path.read_bytes() == before


def test_state_is_fenced_between_independent_connections(tmp_path: Path) -> None:
    path = tmp_path / "authority.db"
    with (
        closing(WithdrawalAuthority.enroll(path, initial=START)) as one,
        closing(WithdrawalAuthority(path, SCOPE)) as two,
    ):
        retained = one.append(decision("one"), expected=START).next_anchor
        with pytest.raises(WithdrawalConflict):
            two.append(decision("two"), expected=START)
        with pytest.raises(WithdrawalConflict):
            two.append(
                decision("two").model_copy(update={"record_id": "bad id"}), expected=retained
            )
        assert two.verify(expected=retained).record_ids == {"record-a"}
        second = two.append(decision("two", "record-b"), expected=retained).next_anchor
        assert one.verify(expected=second).record_ids == {"record-a", "record-b"}


def test_fence_blocks_reentry_and_an_independent_authority_writer(tmp_path: Path) -> None:
    path = tmp_path / "authority.db"
    with (
        closing(WithdrawalAuthority.enroll(path, initial=START)) as first,
        closing(WithdrawalAuthority(path, SCOPE)) as second,
    ):
        # A short wait budget on the synthetic second connection demonstrates
        # BEGIN IMMEDIATE serialization without a timing-sensitive thread test.
        second._conn.execute("PRAGMA busy_timeout=20")
        with first.hold(expected=START) as state:
            assert state.record_ids == frozenset()
            with pytest.raises(WithdrawalConflict):
                first.append(decision("one"), expected=START)
            with pytest.raises(WithdrawalConflict), first.hold(expected=START):
                pass
            with pytest.raises(WithdrawalConflict):
                second.append(decision("one"), expected=START)
            assert first.verify(expected=START) == state
        retained = second.append(decision("one"), expected=START).next_anchor
        assert first.verify(expected=retained).record_ids == {"record-a"}
        with pytest.raises(WithdrawalConflict), first.hold(expected=START):
            pass
