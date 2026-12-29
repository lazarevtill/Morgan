"""Disposable team content, private journal and retained checkpoint integration."""

from __future__ import annotations

import asyncio
import os
import sqlite3
import sys
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest

from morgan_brain import team_source_bound_journal as bound
from morgan_brain import team_withdrawal_inventory as inventory
from morgan_brain.memory.embedder import FakeEmbedder
from morgan_brain.surfaces.team_storage import TeamStorage
from morgan_brain.team_withdrawal_checkpoint import RetainedCheckpoint
from morgan_brain.team_withdrawal_journal import PrivateWithdrawalJournal
from morgan_brain.team_withdrawal_types import WithdrawalConflict, WithdrawalScope
from tests.unit.test_team_withdrawal_inventory import Fixture, note
from tests.unit.test_team_withdrawal_inventory import team as source_fixture

team = source_fixture

pytestmark = pytest.mark.skipif(os.name != "posix", reason="private POSIX team deployment")


def stack(team: Fixture, tmp_path: Path):
    journal = PrivateWithdrawalJournal.provision(tmp_path / "journal", team.scope)
    checkpoint = RetainedCheckpoint.provision(tmp_path / "checkpoint", team.scope.deployment)
    checkpoint.enroll(team.scope, initial=journal.observe())
    coordinator = bound.SourceBoundJournal(
        team.storage, "platform", team.scope, journal, checkpoint
    )
    return coordinator, journal, checkpoint


def contents(team: Fixture):
    return team.conn.execute("SELECT id,content FROM memories ORDER BY id").fetchall()


async def test_actual_source_preview_prepare_append_and_replay(
    team: Fixture, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    coordinator, journal, checkpoint = stack(team, tmp_path)

    async def no_embed(*args, **kwargs):
        raise AssertionError("Source binding never embeds")

    monkeypatch.setattr(FakeEmbedder, "embed", no_embed)
    before = contents(team)
    initial = journal.observe()
    changes = team.conn.total_changes
    preview = await coordinator.preview(receipt_id="review", record_id="source")
    assert set(preview.source.closure.affected_ids) == {"source", "derived", "fact"}
    assert "unrelated" not in preview.source.closure.affected_ids
    assert preview.intent.declaration_sha256 == preview.source.closure.preview_sha256
    assert preview.intent.content_sha256 == preview.source.content_sha256
    assert preview.intent.prior == initial.anchor
    assert "Fictional" not in repr(preview)
    with pytest.raises(WithdrawalConflict):
        await coordinator.append(preview)
    receipt = await coordinator.prepare(preview)
    assert receipt.phase == "prepared"
    assert await coordinator.prepare(preview) == receipt
    observed = await coordinator.append(preview)
    assert observed.anchor == preview.intent.next_anchor
    assert await coordinator.append(preview) == observed
    assert await coordinator.prepare(preview) == receipt
    assert checkpoint.inspect(team.scope).pending.intent == preview.intent
    assert checkpoint.inspect(team.scope).current == initial.anchor
    assert contents(team) == before and team.conn.total_changes == changes
    assert (await team.gate.get("unrelated", user_id="team")).content == "Fictional planning note"
    # The coordinator never advances/acknowledges or changes serving eligibility.
    assert await team.gate.get("source", user_id="team") is not None


async def test_stale_content_and_declarations_refuse_before_prepare(team: Fixture, tmp_path: Path):
    coordinator, journal, checkpoint = stack(team, tmp_path)
    initial = journal.observe()
    first = await coordinator.preview(receipt_id="review", record_id="source")
    team.conn.execute("UPDATE memories SET content=? WHERE id=?", ("changed source", "source"))
    team.conn.commit()
    with pytest.raises(WithdrawalConflict):
        await coordinator.prepare(first)
    assert checkpoint.inspect(team.scope).pending is None
    second = await coordinator.preview(receipt_id="review", record_id="source")
    await team.gate.store(note("new-unrelated"))
    with pytest.raises(WithdrawalConflict):
        await coordinator.prepare(second)
    assert checkpoint.inspect(team.scope).pending is None and journal.observe() == initial


async def test_stale_after_prepare_leaves_pending_not_append(team: Fixture, tmp_path: Path):
    coordinator, journal, checkpoint = stack(team, tmp_path)
    preview = await coordinator.preview(receipt_id="review", record_id="source")
    await coordinator.prepare(preview)
    team.conn.execute("UPDATE facts SET object=? WHERE id=?", ("changed dependent", "fact"))
    team.conn.commit()
    changed = await inventory.observe_withdrawal_source(
        team.storage, "platform", team.scope, requested=["source"]
    )
    assert changed.closure == preview.source.closure
    assert changed.content_sha256 != preview.source.content_sha256
    with pytest.raises(WithdrawalConflict):
        await coordinator.append(preview)
    assert journal.observe().anchor == preview.intent.prior
    assert checkpoint.inspect(team.scope).pending.intent == preview.intent
    with pytest.raises(WithdrawalConflict):
        await coordinator.preview(receipt_id="second", record_id="unrelated")


async def test_forged_intent_and_source_refuse_without_reservation(team: Fixture, tmp_path: Path):
    coordinator, journal, checkpoint = stack(team, tmp_path)
    preview = await coordinator.preview(receipt_id="review", record_id="source")
    tampered = [
        replace(
            preview, intent=preview.intent.model_copy(update={"next_anchor": preview.intent.prior})
        ),
        replace(preview, source=replace(preview.source, content_sha256="a" * 64)),
        replace(
            preview,
            source=replace(
                preview.source, closure=replace(preview.source.closure, affected_ids=("source",))
            ),
        ),
        replace(preview, intent=preview.intent.model_copy(update={"record_id": "unrelated"})),
        replace(preview, file_identity=(0, 0)),
    ]
    for altered in tampered:
        with pytest.raises(WithdrawalConflict):
            await coordinator.prepare(altered)
    assert journal.observe().anchor == preview.intent.prior
    assert checkpoint.inspect(team.scope).pending is None


async def test_writer_reservation_held_across_prepare_and_append(
    team: Fixture, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    coordinator, journal, checkpoint = stack(team, tmp_path)
    preview = await coordinator.preview(receipt_id="review", record_id="source")
    attempted = []
    real_prepare = checkpoint.prepare
    real_append = journal.append

    def competing_writer():
        with (
            closing(sqlite3.connect(team.path, timeout=0)) as other,
            pytest.raises(sqlite3.OperationalError, match="locked"),
        ):
            other.execute("BEGIN IMMEDIATE")
        # WAL readers remain available. This is intentionally NOT a serving fence.
        with closing(sqlite3.connect(team.path, timeout=0)) as reader:
            assert reader.execute("SELECT COUNT(*) FROM memories").fetchone()[0] > 0
        attempted.append("blocked")

    def prepare(*args, **kwargs):
        competing_writer()
        return real_prepare(*args, **kwargs)

    def append(*args, **kwargs):
        competing_writer()
        return real_append(*args, **kwargs)

    monkeypatch.setattr(checkpoint, "prepare", prepare)
    monkeypatch.setattr(journal, "append", append)
    await coordinator.prepare(preview)
    await coordinator.append(preview)
    assert attempted == ["blocked", "blocked"]
    # Caller receives control only after the reservation has been released.
    team.conn.execute("BEGIN IMMEDIATE")
    team.conn.rollback()


async def test_busy_source_refuses_without_prepare(team: Fixture, tmp_path: Path):
    coordinator, journal, checkpoint = stack(team, tmp_path)
    preview = await coordinator.preview(receipt_id="review", record_id="source")
    team.conn.execute("BEGIN IMMEDIATE")
    try:
        with pytest.raises(WithdrawalConflict):
            await coordinator.prepare(preview)
    finally:
        team.conn.rollback()
    assert checkpoint.inspect(team.scope).pending is None
    assert journal.observe().anchor == preview.intent.prior
    await coordinator.prepare(preview)


async def test_rollback_or_replacement_of_source_refuses_even_same_logical_observation(
    team: Fixture, tmp_path: Path
):
    coordinator, journal, checkpoint = stack(team, tmp_path)
    preview = await coordinator.preview(receipt_id="review", record_id="source")
    await coordinator.prepare(preview)
    copied = team.path.with_suffix(".replacement")
    with closing(sqlite3.connect(copied)) as target:
        team.conn.backup(target)
    copied.chmod(0o600)
    # Close the fixture's connection to make a coherent synthetic DB replacement.
    team.conn.close()
    os.replace(copied, team.path)
    current = await inventory.observe_withdrawal_source(
        team.storage, "platform", team.scope, requested=["source"]
    )
    assert current == preview.source
    with pytest.raises(WithdrawalConflict):
        await coordinator.append(preview)
    assert journal.observe().anchor == preview.intent.prior
    assert checkpoint.inspect(team.scope).pending.intent == preview.intent


async def test_error_after_prepare_releases_source_and_preserves_pending(
    team: Fixture, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    coordinator, journal, checkpoint = stack(team, tmp_path)
    preview = await coordinator.preview(receipt_id="review", record_id="source")
    real_prepare = checkpoint.prepare

    def fail(*args, **kwargs):
        real_prepare(*args, **kwargs)
        raise WithdrawalConflict("synthetic post-prepare interruption")

    monkeypatch.setattr(checkpoint, "prepare", fail)
    with pytest.raises(WithdrawalConflict):
        await coordinator.prepare(preview)
    team.conn.execute("BEGIN IMMEDIATE")
    team.conn.rollback()
    assert checkpoint.inspect(team.scope).pending.intent == preview.intent
    assert journal.observe().anchor == preview.intent.prior
    monkeypatch.setattr(checkpoint, "prepare", real_prepare)
    assert (await coordinator.prepare(preview)).phase == "prepared"
    assert (await coordinator.append(preview)).anchor == preview.intent.next_anchor


async def test_foreign_source_and_journal_scope_refuse(team: Fixture, tmp_path: Path):
    coordinator, journal, checkpoint = stack(team, tmp_path)
    initial = journal.observe()
    preview = await coordinator.preview(receipt_id="review", record_id="source")
    foreign_storage = TeamStorage.prepare(tmp_path / "foreign", frozenset({"platform"}))
    foreign_storage.database("platform")
    other = bound.SourceBoundJournal(foreign_storage, "platform", team.scope, journal, checkpoint)
    with pytest.raises(WithdrawalConflict):
        await other.prepare(preview)
    foreign_scope = WithdrawalScope(deployment=team.scope.deployment, space_id="f" * 32)
    foreign_journal = PrivateWithdrawalJournal.provision(
        tmp_path / "foreign-journal", foreign_scope
    )
    wrong = bound.SourceBoundJournal(
        team.storage, "platform", team.scope, foreign_journal, checkpoint
    )
    with pytest.raises(WithdrawalConflict):
        await wrong.preview(receipt_id="review", record_id="source")
    assert journal.observe() == initial
    assert checkpoint.inspect(team.scope).pending is None


async def test_unrelated_text_change_does_not_expand_reviewed_closure(
    team: Fixture, tmp_path: Path
):
    coordinator, _journal, checkpoint = stack(team, tmp_path)
    preview = await coordinator.preview(receipt_id="review", record_id="source")
    team.conn.execute("UPDATE memories SET content=? WHERE id=?", ("other prose", "unrelated"))
    team.conn.commit()
    assert (await coordinator.prepare(preview)).phase == "prepared"
    assert (await coordinator.append(preview)).anchor == preview.intent.next_anchor
    assert checkpoint.inspect(team.scope).pending.intent == preview.intent
    assert (await team.gate.get("unrelated", user_id="team")).content == "other prose"


async def test_missing_and_known_rollback_sidecar_refuse_without_creating_source(
    team: Fixture, tmp_path: Path
):
    coordinator, journal, checkpoint = stack(team, tmp_path)
    initial = journal.observe()
    rollback = team.path.with_name(team.path.name + "-journal")
    rollback.write_bytes(b"synthetic marker")
    rollback.chmod(0o600)
    with pytest.raises(WithdrawalConflict):
        await coordinator.preview(receipt_id="review", record_id="source")
    assert rollback.read_bytes() == b"synthetic marker"
    rollback.unlink()
    team.conn.close()
    team.path.unlink()
    with pytest.raises(WithdrawalConflict):
        await coordinator.preview(receipt_id="review", record_id="source")
    assert not team.path.exists()
    assert journal.observe() == initial and checkpoint.inspect(team.scope).pending is None


async def test_observation_uses_reserved_query_only_connection(
    team: Fixture, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    coordinator, _, _ = stack(team, tmp_path)
    actual_inventory = inventory._inventory
    actual_digest = inventory._content_digest
    connections = []

    async def inspect(conn, *args, **kwargs):
        assert conn.in_transaction
        assert conn.execute("PRAGMA query_only").fetchone()[0] == 1
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            conn.execute("UPDATE memories SET content=content WHERE id='source'")
        connections.append(conn)
        return await actual_inventory(conn, *args, **kwargs)

    def digest(conn, *args, **kwargs):
        assert conn is connections[-1] and conn.in_transaction
        return actual_digest(conn, *args, **kwargs)

    monkeypatch.setattr(inventory, "_inventory", inspect)
    monkeypatch.setattr(inventory, "_content_digest", digest)
    preview = await coordinator.preview(receipt_id="review", record_id="source")
    await coordinator.prepare(preview)
    await coordinator.append(preview)
    assert len(connections) == 3


@pytest.mark.parametrize("cut", ["prepare", "append"])
async def test_process_exit_releases_source_reservation_and_preserves_exact_pending(
    team: Fixture, tmp_path: Path, cut: str
):
    coordinator, journal, checkpoint = stack(team, tmp_path)
    preview = await coordinator.preview(receipt_id="review", record_id="source")
    # This separate process exits while the coordinator still owns its source
    # reservation, after the selected independent durable boundary.
    code = """
import asyncio, os, sys
from pathlib import Path
from morgan_brain.surfaces.team_storage import TeamStorage
from morgan_brain.team_source_bound_journal import SourceBoundJournal
from morgan_brain.team_withdrawal_checkpoint import RetainedCheckpoint
from morgan_brain.team_withdrawal_journal import PrivateWithdrawalJournal
from morgan_brain.team_withdrawal_types import WithdrawalScope

async def main():
    base, root, deployment, space_id, cut = sys.argv[1:]
    scope = WithdrawalScope(deployment=deployment, space_id=space_id)
    journal = PrivateWithdrawalJournal(Path(base) / "journal", scope)
    checkpoint = RetainedCheckpoint(Path(base) / "checkpoint", deployment)
    coordinator = SourceBoundJournal(
        TeamStorage(Path(root)), "platform", scope, journal, checkpoint
    )
    preview = await coordinator.preview(receipt_id="review", record_id="source")
    if cut == "prepare":
        original = checkpoint.prepare
        def interrupted(*a, **kw):
            original(*a, **kw)
            os._exit(47)
        checkpoint.prepare = interrupted
        await coordinator.prepare(preview)
    else:
        await coordinator.prepare(preview)
        original = journal.append
        def interrupted(*a, **kw):
            original(*a, **kw)
            os._exit(48)
        journal.append = interrupted
        await coordinator.append(preview)
    raise AssertionError("cutpoint not reached")

asyncio.run(main())
"""
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        code,
        str(tmp_path),
        str(team.storage.root),
        team.scope.deployment,
        team.scope.space_id,
        cut,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        await asyncio.wait_for(process.wait(), timeout=10)
    except TimeoutError:
        process.kill()
        await process.wait()
        raise
    assert process.returncode == (47 if cut == "prepare" else 48)
    team.conn.execute("BEGIN IMMEDIATE")
    team.conn.rollback()
    assert checkpoint.inspect(team.scope).pending.intent == preview.intent
    assert journal.observe().anchor == (
        preview.intent.prior if cut == "prepare" else preview.intent.next_anchor
    )
    assert (await coordinator.append(preview)).anchor == preview.intent.next_anchor
    assert checkpoint.inspect(team.scope).current == preview.intent.prior


async def test_uncertain_identity_after_committed_append_retains_pending(
    team: Fixture, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    coordinator, journal, checkpoint = stack(team, tmp_path)
    preview = await coordinator.preview(receipt_id="review", record_id="source")
    await coordinator.prepare(preview)
    ledger = team.storage.root / "spaces.json"
    saved = ledger.read_bytes()
    append = journal.append

    def commit_then_remove_identity(*args, **kwargs):
        observed = append(*args, **kwargs)
        ledger.unlink()
        return observed

    monkeypatch.setattr(journal, "append", commit_then_remove_identity)
    try:
        with pytest.raises(WithdrawalConflict):
            await coordinator.append(preview)
        assert not ledger.exists()
        assert journal.observe().anchor == preview.intent.next_anchor
        assert checkpoint.inspect(team.scope).pending.intent == preview.intent
        assert checkpoint.inspect(team.scope).current == preview.intent.prior
        team.conn.execute("BEGIN IMMEDIATE")
        team.conn.rollback()
    finally:
        ledger.write_bytes(saved)
        ledger.chmod(0o600)


async def test_prepare_after_append_requires_exact_source_and_retained_pending(
    team: Fixture, tmp_path: Path
):
    coordinator, journal, checkpoint = stack(team, tmp_path)
    initial = journal.observe()
    missing_pending = RetainedCheckpoint.provision(tmp_path / "stale", team.scope.deployment)
    missing_pending.enroll(team.scope, initial=initial)
    preview = await coordinator.preview(receipt_id="review", record_id="source")
    alternate = journal.plan(
        receipt_id="alternate-receipt",
        record_id=preview.intent.record_id,
        declaration_sha256=preview.intent.declaration_sha256,
        content_sha256=preview.intent.content_sha256,
    )
    receipt = await coordinator.prepare(preview)
    observed = await coordinator.append(preview)
    assert await coordinator.prepare(preview) == receipt

    stale = bound.SourceBoundJournal(team.storage, "platform", team.scope, journal, missing_pending)
    with pytest.raises(WithdrawalConflict):
        await stale.prepare(preview)
    assert missing_pending.inspect(team.scope).pending is None
    missing_pending.prepare(alternate, observed=initial)
    with pytest.raises(WithdrawalConflict):
        await stale.prepare(preview)
    assert missing_pending.inspect(team.scope).pending.intent == alternate
    for changed in (
        {"receipt_id": "other-receipt"},
        {"prior": preview.intent.next_anchor},
        {"content_sha256": "b" * 64},
    ):
        forged = replace(preview, intent=preview.intent.model_copy(update=changed))
        with pytest.raises(WithdrawalConflict):
            await coordinator.prepare(forged)
    assert checkpoint.inspect(team.scope).pending.intent == preview.intent
    assert journal.observe() == observed

    team.conn.execute("UPDATE facts SET object=? WHERE id=?", ("changed after append", "fact"))
    team.conn.commit()
    with pytest.raises(WithdrawalConflict):
        await coordinator.prepare(preview)
    assert checkpoint.inspect(team.scope).current == initial.anchor
    assert checkpoint.inspect(team.scope).pending.intent == preview.intent
    assert journal.observe() == observed


async def test_prepare_after_append_does_not_reopen_advanced_or_acknowledged_receipt(
    team: Fixture, tmp_path: Path
):
    coordinator, journal, checkpoint = stack(team, tmp_path)
    preview = await coordinator.preview(receipt_id="review", record_id="source")
    await coordinator.prepare(preview)
    observed = await coordinator.append(preview)
    checkpoint.advance(preview.intent, observed=observed)
    with pytest.raises(WithdrawalConflict):
        await coordinator.prepare(preview)
    assert checkpoint.inspect(team.scope).pending.phase == "advanced"
    checkpoint.acknowledge(preview.intent, observed=observed)
    with pytest.raises(WithdrawalConflict):
        await coordinator.prepare(preview)
    assert checkpoint.inspect(team.scope).pending is None
    assert checkpoint.inspect(team.scope).current == observed.anchor
    assert journal.observe() == observed


async def test_prepare_refuses_different_retained_intent_with_copied_committed_anchor(
    team: Fixture, tmp_path: Path
):
    coordinator, journal, checkpoint = stack(team, tmp_path)
    initial = journal.observe()
    preview = await coordinator.preview(receipt_id="review", record_id="source")
    await coordinator.prepare(preview)
    observed = await coordinator.append(preview)
    original_before = checkpoint.inspect(team.scope)
    alternate = RetainedCheckpoint.provision(tmp_path / "alternate", team.scope.deployment)
    alternate.enroll(team.scope, initial=initial)
    forged = replace(preview, intent=preview.intent.model_copy(update={"receipt_id": "forged"}))
    alternate.prepare(forged.intent, observed=initial)
    retained_before = alternate.inspect(team.scope)
    stale = bound.SourceBoundJournal(team.storage, "platform", team.scope, journal, alternate)
    with pytest.raises(WithdrawalConflict):
        await stale.prepare(forged)
    assert alternate.inspect(team.scope) == retained_before
    with pytest.raises(WithdrawalConflict):
        await stale.append(forged)
    assert alternate.inspect(team.scope) == retained_before
    assert journal.observe() == observed
    assert checkpoint.inspect(team.scope) == original_before
