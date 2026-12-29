"""Disposable SQLite journal and independent retained checkpoint fixtures only."""

from __future__ import annotations

import os
import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pytest

from morgan_brain import team_withdrawal_journal as journal
from morgan_brain.team_withdrawal_checkpoint import RetainedCheckpoint
from morgan_brain.team_withdrawal_types import WithdrawalConflict, WithdrawalScope

pytestmark = pytest.mark.skipif(os.name != "posix", reason="private POSIX journal")
A = WithdrawalScope(deployment="a" * 32, space_id="b" * 32)
B = WithdrawalScope(deployment="a" * 32, space_id="c" * 32)


def provision(tmp_path: Path):
    j = journal.PrivateWithdrawalJournal.provision(tmp_path / "journal", A)
    c = RetainedCheckpoint.provision(tmp_path / "checkpoint", A.deployment)
    c.enroll(A, initial=j.observe())
    return j, c


def plan(j: journal.PrivateWithdrawalJournal, receipt: str = "first"):
    return j.plan(
        receipt_id=receipt,
        record_id="record",
        declaration_sha256="d" * 64,
        content_sha256="e" * 64,
    )


def test_real_journal_prepared_append_and_exact_replay(tmp_path: Path):
    j, c = provision(tmp_path)
    initial = j.observe()
    intent = plan(j)
    assert intent == plan(j)
    assert intent.prior == initial.anchor
    with pytest.raises(WithdrawalConflict):
        j.append(intent, c)
    c.prepare(intent, observed=initial)
    next_observation = j.append(intent, c)
    assert next_observation == j.observe()
    assert next_observation.anchor == intent.next_anchor
    assert j.append(intent, c) == next_observation
    with pytest.raises(WithdrawalConflict):
        j.append(intent.model_copy(update={"content_sha256": "f" * 64}), c)
    c.advance(intent, observed=j.observe())
    c.acknowledge(intent, observed=j.observe())
    assert c.verify(A, observed=j.observe()) == intent.next_anchor
    with pytest.raises(WithdrawalConflict):
        j.append(intent, c)
    with pytest.raises(WithdrawalConflict):
        plan(j)
    second = plan(j, "second")
    assert second.prior == intent.next_anchor
    c.prepare(second, observed=j.observe())
    assert j.append(second, c).anchor == second.next_anchor


def test_reinitialized_same_scope_and_foreign_scope_do_not_match(tmp_path: Path):
    j, c = provision(tmp_path)
    replacement = journal.PrivateWithdrawalJournal.provision(tmp_path / "new", A)
    assert replacement.observe() != j.observe()
    with pytest.raises(WithdrawalConflict):
        c.verify(A, observed=replacement.observe())
    with pytest.raises(WithdrawalConflict):
        journal.PrivateWithdrawalJournal(tmp_path / "journal", B)
    with pytest.raises(WithdrawalConflict):
        journal.PrivateWithdrawalJournal.provision(tmp_path / "journal", A)
    assert c.verify(A, observed=j.observe()) == j.observe().anchor


def test_one_domain_restore_checkpoint_refuses_previous_journal(tmp_path: Path):
    j, c = provision(tmp_path)
    db = tmp_path / "journal" / "journal.db"
    backup = tmp_path / "before.db"
    shutil.copyfile(db, backup)
    intent = plan(j)
    c.prepare(intent, observed=j.observe())
    j.append(intent, c)
    c.advance(intent, observed=j.observe())
    c.acknowledge(intent, observed=j.observe())
    shutil.copyfile(backup, db)
    assert j.observe().anchor == intent.prior
    with pytest.raises(WithdrawalConflict):
        c.verify(A, observed=j.observe())
    with pytest.raises(WithdrawalConflict):
        j.append(intent, c)


def test_missing_tampered_and_sidecar_fail_closed(tmp_path: Path):
    j, c = provision(tmp_path)
    db = tmp_path / "journal" / "journal.db"
    intent = plan(j)
    c.prepare(intent, observed=j.observe())
    j.append(intent, c)
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("UPDATE entries SET intent=?", ("{}",))
        conn.commit()
    with pytest.raises(WithdrawalConflict):
        j.observe()
    with pytest.raises(WithdrawalConflict):
        j.append(intent, c)
    db.unlink()
    with pytest.raises(WithdrawalConflict):
        j.observe()
    assert not db.exists()


def test_existing_sidecar_refuses_without_recovery(tmp_path: Path):
    j, _ = provision(tmp_path)
    sidecar = tmp_path / "journal" / "journal.db-journal"
    sidecar.write_bytes(b"unverified fixture")
    sidecar.chmod(0o600)
    with pytest.raises(WithdrawalConflict):
        j.observe()
    assert sidecar.read_bytes() == b"unverified fixture"


def test_logical_chain_tamper_and_duplicate_receipt_refuse(tmp_path: Path):
    j, c = provision(tmp_path)
    db = tmp_path / "journal" / "journal.db"
    first = plan(j)
    c.prepare(first, observed=j.observe())
    j.append(first, c)
    c.advance(first, observed=j.observe())
    c.acknowledge(first, observed=j.observe())
    second = plan(j, "second")
    c.prepare(second, observed=j.observe())
    j.append(second, c)
    # Even a syntactically valid recomputed chain must not duplicate a receipt.
    bad = second.model_copy(update={"receipt_id": first.receipt_id})
    bad = bad.model_copy(update={"next_anchor": journal._next(bad)})
    with closing(sqlite3.connect(db)) as conn:
        conn.execute(
            "UPDATE entries SET intent=? WHERE generation=2", (journal._entry_bytes(bad).decode(),)
        )
        conn.commit()
    with pytest.raises(WithdrawalConflict):
        j.observe()
    # Whitespace must not be normalized silently.
    with closing(sqlite3.connect(db)) as conn:
        conn.execute(
            "UPDATE entries SET intent=? WHERE generation=2",
            (" " + journal._entry_bytes(second).decode(),),
        )
        conn.commit()
    with pytest.raises(WithdrawalConflict):
        j.observe()


def test_recomputed_but_different_chain_disagrees_with_checkpoint(tmp_path: Path):
    j, c = provision(tmp_path)
    db = tmp_path / "journal" / "journal.db"
    first = plan(j)
    c.prepare(first, observed=j.observe())
    j.append(first, c)
    c.advance(first, observed=j.observe())
    c.acknowledge(first, observed=j.observe())
    # A private filesystem owner can recompute a valid alternative journal;
    # the independently retained current anchor is what detects this.
    altered = first.model_copy(update={"content_sha256": "f" * 64})
    altered = altered.model_copy(update={"next_anchor": journal._next(altered)})
    with closing(sqlite3.connect(db)) as conn:
        conn.execute(
            "UPDATE entries SET intent=? WHERE generation=1",
            (journal._entry_bytes(altered).decode(),),
        )
        conn.commit()
    observed = j.observe()
    assert observed.anchor == altered.next_anchor
    with pytest.raises(WithdrawalConflict):
        c.verify(A, observed=observed)


def test_bound_and_schema_refuse_without_implicit_repair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    j, _ = provision(tmp_path)
    db = tmp_path / "journal" / "journal.db"
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("CREATE TABLE unexpected (data TEXT)")
        conn.commit()
    with pytest.raises(WithdrawalConflict):
        j.observe()
    with db.open("r+b") as f:
        f.truncate(journal.MAX_JOURNAL_BYTES + 1)

    def must_not_open(*args: object, **kwargs: object):
        raise AssertionError("Physical budget must refuse before opening SQLite")

    monkeypatch.setattr(journal.sqlite3, "connect", must_not_open)
    with pytest.raises(WithdrawalConflict):
        j.observe()


def test_wal_mode_refuses_before_open_and_does_not_create_sidecars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    j, _ = provision(tmp_path)
    db = tmp_path / "journal" / "journal.db"
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal"
    assert not any(Path(str(db) + suffix).exists() for suffix in ("-wal", "-shm"))

    def must_not_open(*args: object, **kwargs: object):
        raise AssertionError("WAL header must refuse before SQLite side effects")

    monkeypatch.setattr(journal.sqlite3, "connect", must_not_open)
    with pytest.raises(WithdrawalConflict):
        j.observe()
    assert not any(Path(str(db) + suffix).exists() for suffix in ("-wal", "-shm"))


def test_lost_ack_after_commit_recovers_exact_prepared_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    j, c = provision(tmp_path)
    intent = plan(j)
    c.prepare(intent, observed=j.observe())

    def fail_after_commit(*args: object) -> None:
        raise OSError("synthetic directory flush failure")

    with monkeypatch.context() as m:
        m.setattr(journal, "_flush", fail_after_commit)
        with pytest.raises(WithdrawalConflict):
            j.append(intent, c)
    assert c.inspect(A).pending is not None
    assert j.observe().anchor == intent.next_anchor
    assert j.append(intent, c).anchor == intent.next_anchor
    c.advance(intent, observed=j.observe())
    c.acknowledge(intent, observed=j.observe())
    assert c.verify(A, observed=j.observe()) == intent.next_anchor


@pytest.mark.parametrize("after_commit", [False, True])
def test_process_exit_cutpoints_do_not_infer_recovery(tmp_path: Path, after_commit: bool):
    j, c = provision(tmp_path)
    intent = plan(j)
    c.prepare(intent, observed=j.observe())
    script = """
import os,sys
from pathlib import Path
from morgan_brain import team_withdrawal_journal as journal
from morgan_brain.team_withdrawal_checkpoint import RetainedCheckpoint, ReviewedIntent
from morgan_brain.team_withdrawal_types import WithdrawalScope
root=Path(sys.argv[1])
scope=WithdrawalScope(deployment="a"*32,space_id="b"*32)
j=journal.PrivateWithdrawalJournal(root/"journal",scope)
c=RetainedCheckpoint(root/"checkpoint",scope.deployment)
intent=ReviewedIntent.model_validate_json(sys.argv[2])
if sys.argv[3]=="after":
    def crash(*args): os._exit(73)
    journal._flush=crash
else:
    budget=journal._budget
    calls=0
    def check(conn):
        global calls
        calls+=1
        if calls==2: os._exit(73)
        budget(conn)
    journal._budget=check
j.append(intent,c)
"""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            str(tmp_path),
            intent.model_dump_json(),
            "after" if after_commit else "before",
        ],
        check=False,
        timeout=15,
    )
    assert result.returncode == 73
    assert c.inspect(A).pending is not None
    sidecar = tmp_path / "journal" / "journal.db-journal"
    if after_commit:
        assert not sidecar.exists()
        assert j.observe().anchor == intent.next_anchor
        assert j.append(intent, c).anchor == intent.next_anchor
    else:
        # Never open the hot rollback journal to infer an uncommitted append.
        assert sidecar.exists()
        before = sidecar.read_bytes()
        with pytest.raises(WithdrawalConflict):
            j.observe()
        with pytest.raises(WithdrawalConflict):
            j.append(intent, c)
        assert sidecar.read_bytes() == before


def test_prepared_but_forged_next_anchor_is_not_appendable(tmp_path: Path):
    j, c = provision(tmp_path)
    original = j.observe()
    intent = plan(j)
    forged = intent.model_copy(
        update={"next_anchor": intent.next_anchor.model_copy(update={"head": "f" * 64})}
    )
    c.prepare(forged, observed=original)
    with pytest.raises(WithdrawalConflict):
        j.append(forged, c)
    assert j.observe() == original
    assert c.inspect(A).pending is not None


def test_two_spaces_and_old_checkpoint_cannot_authorize_more(tmp_path: Path):
    j, c = provision(tmp_path)
    other = journal.PrivateWithdrawalJournal.provision(tmp_path / "other", B)
    initial_other = other.observe()
    c.enroll(B, initial=initial_other)
    retained = tmp_path / "checkpoint" / "retained.json"
    backup = retained.read_bytes()
    a = plan(j)
    c.prepare(a, observed=j.observe())
    with pytest.raises(WithdrawalConflict):
        other.append(a, c)
    j.append(a, c)
    c.advance(a, observed=j.observe())
    c.acknowledge(a, observed=j.observe())
    assert c.verify(B, observed=other.observe()) == initial_other.anchor
    retained.write_bytes(backup)
    with pytest.raises(WithdrawalConflict):
        c.verify(A, observed=j.observe())
    assert c.verify(B, observed=other.observe()) == initial_other.anchor


def test_entry_and_identity_budget_precedes_parsing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    j, c = provision(tmp_path)
    db = tmp_path / "journal" / "journal.db"
    intent = plan(j)
    c.prepare(intent, observed=j.observe())
    j.append(intent, c)
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("UPDATE entries SET intent=?", ("x" * (journal.MAX_ENTRY_BYTES + 1),))
        conn.commit()

    def must_not_parse(*args: object, **kwargs: object):
        raise AssertionError("Entry byte budget must precede JSON parsing")

    monkeypatch.setattr(journal.ReviewedIntent, "model_validate_json", must_not_parse)
    with pytest.raises(WithdrawalConflict):
        j.observe()
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("UPDATE identity SET nonce=?", ("x" * 64,))
        conn.commit()
    with pytest.raises(WithdrawalConflict):
        j.observe()


def test_write_lock_refuses_then_exact_retry_succeeds(tmp_path: Path):
    j, c = provision(tmp_path)
    db = tmp_path / "journal" / "journal.db"
    intent = plan(j)
    c.prepare(intent, observed=j.observe())
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("BEGIN IMMEDIATE")
        with pytest.raises(WithdrawalConflict):
            j.append(intent, c)
        conn.rollback()
    assert j.append(intent, c).anchor == intent.next_anchor


def test_symlink_fifo_and_link_refusal(tmp_path: Path):
    j, _ = provision(tmp_path)
    db = tmp_path / "journal" / "journal.db"
    backup = tmp_path / "copy.db"
    db.rename(backup)
    db.symlink_to(backup)
    with pytest.raises(WithdrawalConflict):
        j.observe()
    db.unlink()
    os.mkfifo(db, 0o600)
    with pytest.raises(WithdrawalConflict):
        j.observe()
    db.unlink()
    os.link(backup, db)
    with pytest.raises(WithdrawalConflict):
        j.observe()
    db.unlink()
    backup.rename(db)
    assert j.observe().anchor.generation == 0


def test_entry_count_cap_refuses_without_truncation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    j, c = provision(tmp_path)
    first = plan(j)
    c.prepare(first, observed=j.observe())
    j.append(first, c)
    c.advance(first, observed=j.observe())
    c.acknowledge(first, observed=j.observe())
    second = plan(j, "second")
    monkeypatch.setattr(journal, "MAX_RECEIPTS", 1)
    with pytest.raises(WithdrawalConflict):
        plan(j, "second")
    assert j.observe().anchor == first.next_anchor
    # A pending intent that was reviewed before a tighter local cap may never
    # grow the journal beyond that cap.
    c.prepare(second, observed=j.observe())
    with pytest.raises(WithdrawalConflict):
        j.append(second, c)
    assert j.observe().anchor == first.next_anchor


def test_logical_budget_precedes_schema_rows(monkeypatch: pytest.MonkeyPatch):
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.execute("CREATE TABLE oversized (value BLOB)")
        conn.execute("INSERT INTO oversized VALUES (zeroblob(65536))")
        conn.commit()
        statements: list[str] = []
        conn.set_trace_callback(statements.append)
        monkeypatch.setattr(journal, "MAX_JOURNAL_BYTES", 4096)
        with pytest.raises(WithdrawalConflict):
            journal._schema(conn)
        assert [statement.lower() for statement in statements] == [
            "pragma page_count",
            "pragma page_size",
        ]
