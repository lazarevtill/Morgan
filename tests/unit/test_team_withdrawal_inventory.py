"""Private declared dependency audit against synthetic team SQLite snapshots."""

from __future__ import annotations

import os
import sqlite3
import stat
from collections.abc import AsyncIterator
from contextlib import closing, contextmanager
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
from morgan_brain.team_withdrawal_types import WithdrawalConflict, WithdrawalScope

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
    scope: WithdrawalScope

    async def inspect(self, *requested: str) -> adapter.InventoryPreview:
        return await adapter.inspect_declared_dependencies(
            self.storage, "platform", self.scope, requested=requested
        )


@pytest.fixture
async def team(tmp_path: Path) -> AsyncIterator[Fixture]:
    storage = TeamStorage.prepare(tmp_path / "team", frozenset({"platform"}))
    path = storage.database("platform")
    ledger = storage.ledger()
    scope = WithdrawalScope(deployment=ledger.deployment, space_id=ledger.spaces["platform"].id)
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
    try:
        yield Fixture(storage, path, gate, conn, scope)
    finally:
        conn.close()


async def test_verified_audit_is_metadata_only_and_leaves_content_unchanged(
    team: Fixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def must_not_embed(*args: object) -> list[float]:
        raise AssertionError("Dependency audit must not embed")

    monkeypatch.setattr(FakeEmbedder, "embed", must_not_embed)
    before = team.path.read_bytes()
    registry = (team.storage.root / "spaces.json").read_bytes()
    changes = team.conn.total_changes
    empty = await team.inspect()
    assert empty.closure.affected_ids == ()
    assert (empty.event_count, empty.fact_count) == (3, 1)
    result = await team.inspect("source")
    assert result.scope == team.scope
    assert result.closure.requested_ids == ("source",)
    assert set(result.closure.affected_ids) == {"source", "derived", "fact"}
    assert result.closure.inventory_sha256 == empty.closure.inventory_sha256
    assert "Fictional summary" not in repr(result)
    assert "Fictional planning note" not in repr(result)
    assert team.path.read_bytes() == before
    assert (team.storage.root / "spaces.json").read_bytes() == registry
    assert team.conn.total_changes == changes


async def test_missing_registry_and_foreign_identity_refuse_before_source_rows(
    team: Fixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    def must_not_read(*args: object) -> list[Memory]:
        raise AssertionError("Content source rows must not be consulted")

    monkeypatch.setattr(adapter, "_events", must_not_read)
    with pytest.raises(WithdrawalConflict, match="identity unavailable"):
        await adapter.inspect_declared_dependencies(team.storage, "sales", team.scope)
    foreign = WithdrawalScope(deployment="a" * 32, space_id="b" * 32)
    with pytest.raises(WithdrawalConflict, match="identity unavailable"):
        await adapter.inspect_declared_dependencies(team.storage, "platform", foreign)
    ledger_path = team.storage.root / "spaces.json"
    saved = ledger_path.read_bytes()
    ledger_path.unlink()
    try:
        with pytest.raises(WithdrawalConflict):
            await team.inspect()
        assert not ledger_path.exists()
    finally:
        ledger_path.write_bytes(saved)
        ledger_path.chmod(0o600)


async def test_invalid_selection_refuses_before_opening_source(
    team: Fixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    def must_not_open(*args: object) -> Path:
        raise AssertionError("Source storage must not be consulted")

    monkeypatch.setattr(adapter, "_verified_path", must_not_open)
    with pytest.raises(WithdrawalConflict, match="dependency identities"):
        await team.inspect("bad id")


async def test_missing_requested_or_foreign_record_refuses_complete_inventory(
    team: Fixture,
) -> None:
    with pytest.raises(WithdrawalConflict, match="Requested dependency record unavailable"):
        await team.inspect("not-in-snapshot")
    await team.gate.store(note("foreign").model_copy(update={"project": "sales"}))
    with pytest.raises(WithdrawalConflict, match="foreign source scope"):
        await team.inspect()


async def test_empty_selection_still_validates_declared_graph(team: Fixture) -> None:
    await team.gate.store(
        note(
            "broken",
            TeamArtifact(
                kind="distill",
                title="Invalid declaration",
                text="Fictional summary",
                origin="fixture",
                source_ids=["missing"],
            ).encode(),
        )
    )
    with pytest.raises(WithdrawalConflict, match="dependency missing"):
        await team.inspect()


async def test_counts_and_rows_use_one_sqlite_snapshot(
    team: Fixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = adapter._facts

    async def insert_during_inventory(conn: sqlite3.Connection, project: str) -> list[TemporalFact]:
        await team.gate.store(note("late"))
        return await original(conn, project)

    monkeypatch.setattr(adapter, "_facts", insert_during_inventory)
    old = await team.inspect()
    assert (old.event_count, old.fact_count) == (3, 1)
    monkeypatch.setattr(adapter, "_facts", original)
    new = await team.inspect()
    assert (new.event_count, new.fact_count) == (4, 1)
    assert new.closure.inventory_sha256 != old.closure.inventory_sha256


async def test_schema_and_budget_refuse_without_migration(
    team: Fixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(adapter, "MAX_SNAPSHOT_BYTES", 1)
    with pytest.raises(WithdrawalConflict, match="preview budget"):
        await team.inspect()
    monkeypatch.setattr(adapter, "MAX_SNAPSHOT_BYTES", 64 * 1024 * 1024)
    team.conn.execute("PRAGMA user_version=0")
    with pytest.raises(WithdrawalConflict, match="current source schema"):
        await team.inspect()
    assert team.conn.execute("PRAGMA user_version").fetchone()[0] == 0


async def test_missing_or_uninitialized_space_is_not_created(tmp_path: Path) -> None:
    storage = TeamStorage.prepare(tmp_path / "team", frozenset({"platform"}))
    ledger = storage.ledger()
    absent = WithdrawalScope(deployment=ledger.deployment, space_id="a" * 32)
    path = storage.path("platform")
    with pytest.raises(WithdrawalConflict, match="identity unavailable"):
        await adapter.inspect_declared_dependencies(storage, "platform", absent)
    assert not path.exists()
    # Explicit operator provisioning is a separate action, not done by the audit.
    storage.database("platform")
    ledger = storage.ledger()
    bound = WithdrawalScope(deployment=ledger.deployment, space_id=ledger.spaces["platform"].id)
    with pytest.raises(WithdrawalConflict, match="current source schema"):
        await adapter.inspect_declared_dependencies(storage, "platform", bound)
    assert path.exists()


async def test_old_restored_snapshot_is_not_a_monotonic_authority(team: Fixture) -> None:
    snapshot = team.path.parent / "prior.db"
    with closing(sqlite3.connect(snapshot)) as copy:
        team.conn.backup(copy)
    await team.gate.store(note("later"))
    ready = await team.inspect("later")
    assert ready.closure.affected_ids == ("later",)
    # A local audit sees the restored content, not an independent policy epoch.
    with closing(sqlite3.connect(snapshot)) as copy:
        copy.backup(team.conn)
    with pytest.raises(WithdrawalConflict, match="Requested dependency record unavailable"):
        await team.inspect("later")
    assert (await team.inspect()).event_count == 3


async def test_same_identity_source_replacement_during_audit_is_refused(
    team: Fixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = adapter._read_inventory

    async def replace_during_audit(path: Path, space: str, expected: WithdrawalScope):
        inventory = await original(path, space, expected)
        replacement = path.parent / "replacement.db"
        with closing(sqlite3.connect(replacement)) as copy:
            team.conn.backup(copy)
        replacement.chmod(0o600)
        # Same deliberately matching content and identity, different inode.
        os.replace(replacement, path)
        return inventory

    monkeypatch.setattr(adapter, "_read_inventory", replace_during_audit)
    with pytest.raises(WithdrawalConflict, match="replaced during preview"):
        await team.inspect()


async def test_raw_invalid_declaration_refuses_without_repair(team: Fixture) -> None:
    # A disposable corrupt fixture, not an application write path.
    team.conn.execute(
        "UPDATE memories SET revises_event_ids=? WHERE id=?", ("invalid-json", "source")
    )
    team.conn.commit()
    with pytest.raises(WithdrawalConflict, match="snapshot unavailable or invalid"):
        await team.inspect()
    row = team.conn.execute(
        "SELECT revises_event_ids FROM memories WHERE id=?", ("source",)
    ).fetchone()
    assert row[0] == "invalid-json"


async def test_record_limit_applies_to_complete_snapshot(
    team: Fixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(adapter, "MAX_RECORDS", 1)
    with pytest.raises(WithdrawalConflict, match="record budget"):
        await team.inspect()


async def test_oversized_corrupt_identity_stops_before_opening_sqlite(
    team: Fixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = [team.path, *adapter.sidecars(team.path)]
    original_bytes = sum(path.stat().st_size for path in paths if path.exists())
    team.conn.execute("UPDATE morgan_team_identity SET deployment=?", ("x" * 1024 * 1024,))
    team.conn.commit()
    cap = original_bytes + 4096
    assert sum(path.stat().st_size for path in paths if path.exists()) > cap
    monkeypatch.setattr(adapter, "MAX_SNAPSHOT_BYTES", cap)

    def must_not_open(*args: object) -> None:
        raise AssertionError("Oversized source must not be opened")

    monkeypatch.setattr(adapter, "_open_source", must_not_open)
    monkeypatch.setattr(TeamStorage, "existing", must_not_open)
    with pytest.raises(WithdrawalConflict, match="preview budget"):
        await team.inspect()


def test_logical_budget_precedes_any_identity_or_schema_query(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scope = WithdrawalScope(deployment="a" * 32, space_id="b" * 32)
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.execute("CREATE TABLE oversized (content BLOB)")
        conn.execute("INSERT INTO oversized VALUES (zeroblob(65536))")
        conn.commit()
        statements: list[str] = []
        conn.set_trace_callback(statements.append)
        monkeypatch.setattr(adapter, "MAX_SNAPSHOT_BYTES", 4096)
        with pytest.raises(WithdrawalConflict, match="preview budget"):
            adapter._validate_snapshot(conn, "platform", scope)
        assert [statement.lower() for statement in statements] == [
            "pragma page_count",
            "pragma page_size",
        ]


async def test_corrupt_identity_cardinality_is_bounded(
    team: Fixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    team.conn.executemany(
        "INSERT INTO morgan_team_identity VALUES (?, ?)",
        [(team.scope.deployment, team.scope.space_id)] * 100,
    )
    team.conn.commit()
    statements: list[str] = []
    original = adapter._open_source

    @contextmanager
    def trace_source(path: Path):
        with original(path) as conn:
            conn.set_trace_callback(statements.append)
            yield conn

    monkeypatch.setattr(adapter, "_open_source", trace_source)
    with pytest.raises(WithdrawalConflict, match="identity differs"):
        await team.inspect()
    identity_queries = [
        statement.lower()
        for statement in statements
        if "from morgan_team_identity" in statement.lower()
    ]
    assert len(identity_queries) == 1 and "limit 2" in identity_queries[0]


async def test_source_schema_column_budget_precedes_materialization(
    team: Fixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(adapter, "MAX_SCHEMA_COLUMNS", 1)

    def must_not_read(*args: object) -> list[Memory]:
        raise AssertionError("Oversized schema must not materialize source rows")

    monkeypatch.setattr(adapter, "_events", must_not_read)
    with pytest.raises(WithdrawalConflict, match="column budget"):
        await team.inspect()


async def test_oversized_registry_is_not_read_unbounded(
    team: Fixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = team.storage.root / "spaces.json"
    original = ledger.read_bytes()
    monkeypatch.setattr(adapter, "MAX_REGISTRY_BYTES", len(original) - 1)

    def must_not_open(*args: object) -> None:
        raise AssertionError("Oversized registry must not open content")

    monkeypatch.setattr(adapter, "_open_source", must_not_open)
    with pytest.raises(WithdrawalConflict, match=r"registry.*budget"):
        await team.inspect()
    assert ledger.read_bytes() == original


async def test_nonregular_registry_refuses_without_blocking(
    team: Fixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = team.storage.root / "spaces.json"
    saved = ledger.read_bytes()
    ledger.unlink()
    os.mkfifo(ledger, 0o600)
    original = os.open
    observed: list[int] = []

    def safe_open(path, flags, *args, **kwargs):
        if os.fspath(path) == str(ledger):
            # Never attempt a FIFO open without O_NONBLOCK, even when this
            # regression is run against the old implementation.
            if not flags & os.O_NONBLOCK:
                raise AssertionError("Registry open could block on a FIFO")
            observed.append(flags)
        return original(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", safe_open)
    try:
        with pytest.raises(WithdrawalConflict, match="registry is not private"):
            await team.inspect()
        assert len(observed) == 1 and observed[0] & os.O_NOFOLLOW
        assert stat.S_ISFIFO(ledger.lstat().st_mode)
    finally:
        monkeypatch.undo()
        ledger.unlink()
        ledger.write_bytes(saved)
        ledger.chmod(0o600)
