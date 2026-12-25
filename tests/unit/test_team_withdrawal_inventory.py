"""Read-only operator preview of real synthetic team SQLite source snapshots."""

from __future__ import annotations

import os
import sqlite3
from collections.abc import AsyncIterator
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pytest

from morgan_brain import team_withdrawal_inventory as adapter
from morgan_brain.composition import build_memory_module
from morgan_brain.memory.embedder import FakeEmbedder
from morgan_brain.memory.gate import MemoryGate
from morgan_brain.memory.store.db import open_db
from morgan_brain.models import Memory, MemorySource, Scope, TemporalFact
from morgan_brain.surfaces.team_storage import TeamStorage
from morgan_brain.team_artifacts import TeamArtifact
from morgan_brain.team_withdrawal import (
    WithdrawalAnchor,
    WithdrawalAuthority,
    WithdrawalConflict,
    WithdrawalDecision,
    WithdrawalScope,
    genesis,
)

pytestmark = pytest.mark.skipif(os.name != "posix", reason="private POSIX team deployment")
NOW = datetime(2026, 11, 1, tzinfo=UTC)


def note(identity: str, content: str = "Fictional planning note") -> Memory:
    return Memory(
        id=identity,
        user_id="team",
        project="platform",
        content=content,
        source=MemorySource.USER_STATED,
        scope=Scope.SHARED,
        author_id="fixture",
        created_at=NOW,
    )


@dataclass
class Fixture:
    storage: TeamStorage
    path: Path
    gate: MemoryGate
    conn: sqlite3.Connection
    authority: WithdrawalAuthority
    initial: WithdrawalAnchor

    def decide(self, record: str, expected: WithdrawalAnchor) -> WithdrawalAnchor:
        return self.authority.append(
            WithdrawalDecision(
                scope=expected.scope, receipt_id=record, record_id=record, preview_sha256="c" * 64
            ),
            expected=expected,
        ).next_anchor


@pytest.fixture
async def team(tmp_path: Path) -> AsyncIterator[Fixture]:
    storage = TeamStorage.prepare(tmp_path / "team", frozenset({"platform"}))
    path = storage.database("platform")
    ledger = storage.ledger()
    initial = genesis(
        WithdrawalScope(deployment=ledger.deployment, space_id=ledger.spaces["platform"].id)
    )
    conn = open_db(str(path))
    gate = MemoryGate(
        build_memory_module(conn, embedder=FakeEmbedder(dim=4), dim=4, clock=lambda: NOW)
    )
    await gate.store(note("source"))
    await gate.store(
        note(
            "derived",
            TeamArtifact(
                kind="distill",
                title="Planning",
                text="Fictional summary",
                origin="fixture",
                source_ids=["source"],
            ).encode(),
        )
    )
    await gate.store(note("unrelated"))
    await gate.upsert_fact(
        TemporalFact(
            id="fact",
            user_id="team",
            project="platform",
            subject="fictional",
            predicate="status",
            object="ready",
            source=MemorySource.AGENT_INFERRED,
            support_event_ids=["source"],
        )
    )
    private = tmp_path / "authority"
    private.mkdir(mode=0o700)
    authority = WithdrawalAuthority.enroll(private / "policy.db", initial=initial)
    try:
        yield Fixture(storage, path, gate, conn, authority, initial)
    finally:
        authority.close()
        conn.close()


async def test_verified_preview_is_metadata_only_and_content_unchanged(team: Fixture) -> None:
    before = team.path.read_bytes()
    changes = team.conn.total_changes
    empty = await adapter.inspect_policy(team.storage, "platform", team.authority, team.initial)
    assert empty.closure.affected_ids == ()
    assert (empty.event_count, empty.fact_count) == (3, 1)
    proposed = await adapter.inspect_policy(
        team.storage, "platform", team.authority, team.initial, proposed=("source",)
    )
    assert proposed.proposed_ids == ("source",)
    assert set(proposed.closure.affected_ids) == {"source", "derived", "fact"}
    retained = team.decide("source", team.initial)
    current = await adapter.inspect_policy(team.storage, "platform", team.authority, retained)
    assert current.proposed_ids == () and current.closure == proposed.closure
    assert "Fictional summary" not in repr(current)
    assert team.path.read_bytes() == before
    assert team.conn.total_changes == changes


async def test_stale_anchor_denies_before_opening_content(
    team: Fixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    team.decide("source", team.initial)

    def must_not_open(*args: object) -> Path:
        raise AssertionError("Content storage must not be consulted")

    monkeypatch.setattr(adapter, "_verified_path", must_not_open)
    with pytest.raises(WithdrawalConflict, match="anchor differs"):
        await adapter.inspect_policy(team.storage, "platform", team.authority, team.initial)


async def test_missing_registry_and_foreign_scope_refuse_without_rows(
    team: Fixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    def must_not_read(*args: object) -> list[Memory]:
        raise AssertionError("Content source rows must not be consulted")

    monkeypatch.setattr(adapter, "_events", must_not_read)
    with pytest.raises(WithdrawalConflict, match="identity unavailable"):
        await adapter.inspect_policy(team.storage, "sales", team.authority, team.initial)
    ledger_path = team.storage.root / "spaces.json"
    saved = ledger_path.read_bytes()
    ledger_path.unlink()
    try:
        with pytest.raises(WithdrawalConflict):
            await adapter.inspect_policy(team.storage, "platform", team.authority, team.initial)
        assert not ledger_path.exists()
    finally:
        ledger_path.write_bytes(saved)
        ledger_path.chmod(0o600)


async def test_missing_current_source_and_foreign_source_row_refuse(team: Fixture) -> None:
    retained = team.decide("not-in-current-snapshot", team.initial)
    with pytest.raises(WithdrawalConflict, match="Requested dependency record unavailable"):
        await adapter.inspect_policy(team.storage, "platform", team.authority, retained)
    # Ordinary synthetic fixtures: a team DB cannot be treated as a complete
    # scope by silently dropping records of a different project.
    await team.gate.store(note("foreign").model_copy(update={"project": "sales"}))
    with pytest.raises(WithdrawalConflict, match="foreign source scope"):
        await adapter.inspect_policy(team.storage, "platform", team.authority, retained)


async def test_counts_and_rows_use_one_sqlite_snapshot(
    team: Fixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = adapter._facts

    async def insert_during_inventory(conn: sqlite3.Connection, project: str) -> list[TemporalFact]:
        await team.gate.store(note("late"))
        return await original(conn, project)

    monkeypatch.setattr(adapter, "_facts", insert_during_inventory)
    old = await adapter.inspect_policy(team.storage, "platform", team.authority, team.initial)
    assert (old.event_count, old.fact_count) == (3, 1)
    monkeypatch.setattr(adapter, "_facts", original)
    new = await adapter.inspect_policy(team.storage, "platform", team.authority, team.initial)
    assert (new.event_count, new.fact_count) == (4, 1)
    assert new.closure.inventory_sha256 != old.closure.inventory_sha256


async def test_changed_authority_after_snapshot_refuses_preview(
    team: Fixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = adapter._facts

    async def decide_during_inventory(conn: sqlite3.Connection, project: str) -> list[TemporalFact]:
        team.decide("source", team.initial)
        return await original(conn, project)

    monkeypatch.setattr(adapter, "_facts", decide_during_inventory)
    with pytest.raises(WithdrawalConflict, match="anchor differs"):
        await adapter.inspect_policy(team.storage, "platform", team.authority, team.initial)


async def test_schema_budget_and_uninitialized_database_refuse(
    team: Fixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(adapter, "MAX_SNAPSHOT_BYTES", 1)
    with pytest.raises(WithdrawalConflict, match="preview budget"):
        await adapter.inspect_policy(team.storage, "platform", team.authority, team.initial)
    monkeypatch.setattr(adapter, "MAX_SNAPSHOT_BYTES", 64 * 1024 * 1024)
    team.conn.execute("PRAGMA user_version=0")
    with pytest.raises(WithdrawalConflict, match="current source schema"):
        await adapter.inspect_policy(team.storage, "platform", team.authority, team.initial)
    assert team.conn.execute("PRAGMA user_version").fetchone()[0] == 0


async def test_restored_older_matching_source_requires_all_retained_ids(team: Fixture) -> None:
    snapshot = team.path.parent / "prior.db"
    with closing(sqlite3.connect(snapshot)) as copy:
        team.conn.backup(copy)
    await team.gate.store(note("later"))
    retained = team.decide("later", team.initial)
    ready = await adapter.inspect_policy(team.storage, "platform", team.authority, retained)
    assert ready.closure.affected_ids == ("later",)
    # Restore a matching older synthetic content snapshot, not the authority.
    with closing(sqlite3.connect(snapshot)) as copy:
        copy.backup(team.conn)
    with pytest.raises(WithdrawalConflict, match="Requested dependency record unavailable"):
        await adapter.inspect_policy(team.storage, "platform", team.authority, retained)
    assert team.authority.verify(expected=retained).record_ids == {"later"}


async def test_invalid_selection_denies_before_content_and_no_model_work(
    team: Fixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    def must_not_open(*args: object) -> Path:
        raise AssertionError("Content storage must not be consulted")

    async def must_not_embed(*args: object) -> list[float]:
        raise AssertionError("Preview must not embed")

    monkeypatch.setattr(adapter, "_verified_path", must_not_open)
    monkeypatch.setattr(FakeEmbedder, "embed", must_not_embed)
    with pytest.raises(WithdrawalConflict, match="dependency identities"):
        await adapter.inspect_policy(
            team.storage, "platform", team.authority, team.initial, proposed=("bad id",)
        )
    monkeypatch.undo()
    monkeypatch.setattr(FakeEmbedder, "embed", must_not_embed)
    current = await adapter.inspect_policy(team.storage, "platform", team.authority, team.initial)
    assert current.closure.affected_ids == ()


async def test_fenced_exact_read_all_or_nothing_and_historical(
    team: Fixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    from morgan_brain import team_withdrawal_fence as fenced

    corrected = note("corrected", "Fictional new statement").model_copy(
        update={"revises_event_ids": ["source"]}
    )
    await team.gate.store(corrected)
    retained = team.decide("source", team.initial)

    async def no_model(*args: object) -> list[float]:
        raise AssertionError("A private exact read must not embed")

    monkeypatch.setattr(FakeEmbedder, "embed", no_model)
    allowed = await fenced.local_exact_read(
        team.storage,
        fenced.LocalExactRead("platform", ("unrelated",), NOW),
        team.authority,
        retained,
    )
    assert [row.id for row in allowed.records] == ["unrelated"]
    before = team.conn.total_changes

    async def forbidden(*args: object) -> None:
        raise AssertionError("Refused exact evidence must not materialize")

    monkeypatch.setattr(fenced, "_materialize", forbidden)
    for ids in (
        ("source",),
        ("corrected",),
        ("derived",),
        ("fact",),
        ("unrelated", "source"),
        ("unknown",),
        ("unrelated", "unknown"),
    ):
        with pytest.raises(WithdrawalConflict, match="Exact evidence unavailable"):
            await fenced.local_exact_read(
                team.storage,
                fenced.LocalExactRead("platform", ids, NOW),
                team.authority,
                retained,
            )
    assert team.conn.total_changes == before


async def test_fenced_authority_denial_precedes_source_access(
    team: Fixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    from morgan_brain import team_withdrawal_fence as fenced

    team.decide("source", team.initial)

    def forbidden(*args: object) -> None:
        raise AssertionError("Stale authority must never consult content")

    monkeypatch.setattr(fenced, "_verified_path", forbidden)
    with pytest.raises(WithdrawalConflict, match="anchor differs"):
        await fenced.local_exact_read(
            team.storage,
            fenced.LocalExactRead("platform", ("unrelated",)),
            team.authority,
            team.initial,
        )


async def test_fenced_read_refuses_concurrent_source_commit(
    team: Fixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    from morgan_brain import team_withdrawal_fence as fenced
    from morgan_brain.memory.gate import EvidenceResult

    original = fenced._materialize

    async def commit_after_read(
        conn: sqlite3.Connection, request: fenced.LocalExactRead, selected: tuple[str, ...]
    ) -> EvidenceResult:
        result = await original(conn, request, selected)
        await team.gate.store(note("later"))
        return result

    monkeypatch.setattr(fenced, "_materialize", commit_after_read)
    with pytest.raises(WithdrawalConflict, match="source changed"):
        await fenced.local_exact_read(
            team.storage,
            fenced.LocalExactRead("platform", ("unrelated",)),
            team.authority,
            team.initial,
        )


async def test_fenced_read_refuses_source_replacement_using_real_restore(
    team: Fixture, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from morgan_brain import team_withdrawal_fence as fenced
    from morgan_brain.memory import snapshot
    from morgan_brain.memory.gate import EvidenceResult

    copies = tmp_path / "copies"
    copies.mkdir(mode=0o700)
    taken = snapshot.take(str(team.path), into=copies, reason="fixture", clock=lambda: NOW)
    await team.gate.store(note("later"))
    team.conn.close()
    before = team.path.stat().st_ino
    original = fenced._materialize
    did_restore = False

    async def restore_after_read(
        conn: sqlite3.Connection, request: fenced.LocalExactRead, selected: tuple[str, ...]
    ) -> EvidenceResult:
        nonlocal did_restore
        result = await original(conn, request, selected)
        previous_mask = os.umask(0o077)
        try:
            snapshot.restore(str(team.path), source=taken.path, into=copies, clock=lambda: NOW)
        finally:
            os.umask(previous_mask)
        did_restore = True
        return result

    monkeypatch.setattr(fenced, "_materialize", restore_after_read)
    with pytest.raises(WithdrawalConflict):
        await fenced.local_exact_read(
            team.storage,
            fenced.LocalExactRead("platform", ("unrelated",)),
            team.authority,
            team.initial,
        )
    assert did_restore
    assert team.path.stat().st_ino != before
    assert team.authority.verify(expected=team.initial).record_ids == frozenset()
