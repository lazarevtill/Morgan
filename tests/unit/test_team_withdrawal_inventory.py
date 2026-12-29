"""Private declared dependency audit against synthetic team SQLite snapshots."""

from __future__ import annotations

import os
import re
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


async def observe(team: Fixture, *requested: str) -> adapter.SourceObservation:
    return await adapter.observe_withdrawal_source(
        team.storage, "platform", team.scope, requested=requested
    )


async def test_source_observation_binds_affected_contents_and_not_unrelated_text(
    team: Fixture, monkeypatch: pytest.MonkeyPatch
):
    async def must_not_embed(*args: object) -> list[float]:
        raise AssertionError("Source observation must not embed")

    monkeypatch.setattr(FakeEmbedder, "embed", must_not_embed)
    unchanged_file = team.path.read_bytes()
    unchanged_changes = team.conn.total_changes
    original = await observe(team, "source")
    assert set(original.closure.affected_ids) == {"source", "derived", "fact"}
    assert len(original.content_sha256) == 64
    assert original == await observe(team, "source")
    assert "Fictional" not in repr(original)
    assert team.path.read_bytes() == unchanged_file
    assert team.conn.total_changes == unchanged_changes
    assert await observe(team, "source", "fact") == await observe(team, "fact", "source")
    prior_normalized = adapter.EpisodicStore(team.conn, initialize=False).get("source")
    for query, params in (
        ("UPDATE memories SET content=? WHERE id=?", ("changed unrelated", "unrelated")),
        ("UPDATE memories SET entities=? WHERE id=?", ("[ ]", "source")),
        ("UPDATE facts SET object=? WHERE id=?", ("changed dependent fact", "fact")),
    ):
        before = await observe(team, "source")
        team.conn.execute(query, params)
        team.conn.commit()
        after = await observe(team, "source")
        assert after.closure == before.closure
        if params[-1] == "unrelated":
            assert after.content_sha256 == before.content_sha256
        else:
            assert after.content_sha256 != before.content_sha256
        if params[-1] == "source":
            assert (
                adapter.EpisodicStore(team.conn, initialize=False).get("source") == prior_normalized
            )


async def test_source_observation_uses_one_snapshot_across_graph_and_raw_values(
    team: Fixture, monkeypatch: pytest.MonkeyPatch
):
    old = await observe(team, "source")
    facts = adapter._facts

    async def change_during_read(conn: sqlite3.Connection, project: str):
        team.conn.execute("UPDATE memories SET content=? WHERE id=?", ("next", "source"))
        team.conn.commit()
        return await facts(conn, project)

    monkeypatch.setattr(adapter, "_facts", change_during_read)
    assert old == await observe(team, "source")
    monkeypatch.setattr(adapter, "_facts", facts)
    new = await observe(team, "source")
    assert new.closure == old.closure
    assert new.content_sha256 != old.content_sha256


async def test_source_observation_restore_recreates_old_observation_not_authority(team: Fixture):
    old = await observe(team, "source")
    snapshot = team.path.parent / "content-copy.db"
    with closing(sqlite3.connect(snapshot)) as copy:
        team.conn.backup(copy)
    team.conn.execute("UPDATE memories SET content=? WHERE id=?", ("new", "source"))
    team.conn.commit()
    new = await observe(team, "source")
    assert new.content_sha256 != old.content_sha256
    with closing(sqlite3.connect(snapshot)) as copy:
        copy.backup(team.conn)
    assert old == await observe(team, "source")
    assert new != await observe(team, "source")
    with pytest.raises(WithdrawalConflict, match="observation changed"):
        await adapter.revalidate_withdrawal_source(team.storage, "platform", new)


async def test_source_observation_refuses_empty_foreign_unknown_schema_and_large_rows(
    team: Fixture, monkeypatch: pytest.MonkeyPatch
):
    with pytest.raises(WithdrawalConflict):
        await observe(team)
    with pytest.raises(WithdrawalConflict):
        await observe(team, "missing")
    foreign = WithdrawalScope(deployment="a" * 32, space_id="b" * 32)
    with pytest.raises(WithdrawalConflict):
        await adapter.observe_withdrawal_source(
            team.storage, "platform", foreign, requested=("source",)
        )
    monkeypatch.setattr(adapter, "MAX_SOURCE_ROW_BYTES", 4096)
    team.conn.execute("UPDATE memories SET content=? WHERE id=?", ("x" * 8192, "source"))
    team.conn.commit()
    with pytest.raises(WithdrawalConflict):
        await observe(team, "source")
    team.conn.execute("UPDATE memories SET content=? WHERE id=?", ("ok", "source"))
    team.conn.execute("ALTER TABLE memories ADD COLUMN unreviewed TEXT")
    team.conn.commit()
    with pytest.raises(WithdrawalConflict, match="schema"):
        await observe(team, "source")


async def test_source_revalidation_refuses_stale_and_wrong_space(team: Fixture):
    old = await observe(team, "source")
    assert await adapter.revalidate_withdrawal_source(team.storage, "platform", old) == old
    updated = TeamArtifact(
        kind="distill",
        title="Planning",
        text="Different dependent content",
        origin="fixture",
        source_ids=["source"],
    ).encode()
    team.conn.execute("UPDATE memories SET content=? WHERE id=?", (updated, "derived"))
    team.conn.commit()
    new = await observe(team, "source")
    assert new.closure == old.closure
    assert new.content_sha256 != old.content_sha256
    with pytest.raises(WithdrawalConflict, match="observation changed"):
        await adapter.revalidate_withdrawal_source(team.storage, "platform", old)
    with pytest.raises(WithdrawalConflict):
        await adapter.revalidate_withdrawal_source(team.storage, "sales", new)
    assert await adapter.revalidate_withdrawal_source(team.storage, "platform", new) == new


async def test_foreign_row_is_refused_and_independent_space_is_unaffected(
    team: Fixture, tmp_path: Path
):
    reviewed = await observe(team, "source")
    separate_path = team.storage.database("sales")
    other_id = team.storage.ledger().spaces["sales"].id
    other_scope = WithdrawalScope(deployment=team.scope.deployment, space_id=other_id)
    with closing(open_db(str(separate_path))) as conn:
        module = build_memory_module(conn, embedder=FakeEmbedder(dim=4), dim=4, clock=lambda: NOW)
        await MemoryGate(module).store(
            note("source", "Sales content").model_copy(update={"project": "sales"})
        )
    another = await adapter.observe_withdrawal_source(
        team.storage, "sales", other_scope, requested=("source",)
    )
    assert another.content_sha256 != reviewed.content_sha256
    with pytest.raises(WithdrawalConflict):
        await adapter.revalidate_withdrawal_source(team.storage, "sales", reviewed)
    separate = TeamStorage.prepare(tmp_path / "separate", frozenset({"platform"}))
    separate_path = separate.database("platform")
    with closing(open_db(str(separate_path))) as conn:
        module = build_memory_module(conn, embedder=FakeEmbedder(dim=4), dim=4, clock=lambda: NOW)
        await MemoryGate(module).store(note("source", "Independent content"))
    # Same slug and record id are not the reviewed incarnation.
    with pytest.raises(WithdrawalConflict):
        await adapter.revalidate_withdrawal_source(separate, "platform", reviewed)
    assert (
        await adapter.revalidate_withdrawal_source(team.storage, "platform", reviewed) == reviewed
    )
    team.conn.execute("UPDATE memories SET project=? WHERE id=?", ("foreign", "unrelated"))
    team.conn.commit()
    with pytest.raises(WithdrawalConflict, match="foreign source scope"):
        await observe(team, "source")


async def test_source_digest_cap_and_unknown_schema_do_not_return_partial_identity(
    team: Fixture, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(adapter, "MAX_SOURCE_DIGEST_BYTES", 1)
    with pytest.raises(WithdrawalConflict, match="digest budget"):
        await observe(team, "source")
    monkeypatch.undo()
    team.conn.execute("ALTER TABLE memories ADD COLUMN unreviewed TEXT")
    team.conn.commit()

    def must_not_read(*args: object) -> list[Memory]:
        raise AssertionError("Schema must be reviewed before materializing payloads")

    monkeypatch.setattr(adapter, "_events", must_not_read)
    with pytest.raises(WithdrawalConflict, match="schema"):
        await observe(team, "source")


@pytest.mark.parametrize(
    ("value", "sql_type", "expected"),
    [
        (None, "TEXT", True),
        ("note", "TEXT", True),
        (b"note", "TEXT", False),
        (1, "TEXT", False),
        (1, "INTEGER", True),
        (1.0, "INTEGER", False),
        (True, "INTEGER", False),
        (False, "REAL", False),
        (1, "REAL", True),
        (-0.0, "REAL", True),
        (1.25, "REAL", True),
        (float("inf"), "REAL", False),
        (float("-inf"), "REAL", False),
        (float("nan"), "REAL", False),
        (1, "BLOB", False),
    ],
)
def test_exact_source_sql_scalar_validation(value: object, sql_type: str, expected: bool):
    assert adapter._valid_scalar(value, sql_type) is expected


async def test_source_observation_refuses_malformed_sql_scalar(team: Fixture):
    team.conn.execute("UPDATE memories SET client=? WHERE id=?", (b"bytes client", "source"))
    team.conn.commit()
    with pytest.raises(WithdrawalConflict, match="Invalid affected source value"):
        await observe(team, "source")


async def test_source_observation_refuses_multiple_sub_limit_fields_before_loader(
    team: Fixture, monkeypatch: pytest.MonkeyPatch
):
    # Actual regression: SQLite accepts each 3 MiB field under its 4 MiB limit,
    # while the aggregate exceeds the stated per-row budget.
    team.conn.execute(
        "UPDATE memories SET content=?,client=? WHERE id=?",
        ("a" * (3 * 1024 * 1024), "b" * (3 * 1024 * 1024), "source"),
    )
    team.conn.commit()

    def must_not_read(*args: object) -> list[Memory]:
        raise AssertionError("Over-budget aggregate must not reach source loader")

    monkeypatch.setattr(adapter, "_events", must_not_read)
    with pytest.raises(WithdrawalConflict, match="row byte budget"):
        await observe(team, "source")


async def test_source_observation_checks_unrelated_event_and_fact_rows(
    team: Fixture, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(adapter, "MAX_SOURCE_ROW_BYTES", 8192)
    # This unrelated row is needed to establish complete declarations, even
    # though its raw content would not appear in the affected digest.
    for update, restore in (
        (
            (
                "UPDATE memories SET content=?,client=? WHERE id=?",
                ("x" * 5000, "y" * 5000, "unrelated"),
            ),
            (
                "UPDATE memories SET content=?,client=? WHERE id=?",
                ("Fictional planning note", "", "unrelated"),
            ),
        ),
        (
            ("UPDATE facts SET subject=?,object=? WHERE id=?", ("x" * 5000, "y" * 5000, "fact")),
            ("UPDATE facts SET subject=?,object=? WHERE id=?", ("fictional", "ready", "fact")),
        ),
    ):
        team.conn.execute(*update)
        team.conn.commit()

        def must_not_read(*args: object) -> list[Memory]:
            raise AssertionError("Over-budget source scope must not reach any loader")

        with monkeypatch.context() as m:
            m.setattr(adapter, "_events", must_not_read)
            with pytest.raises(WithdrawalConflict, match="row byte budget"):
                await observe(team, "source")
        team.conn.execute(*restore)
        team.conn.commit()
    assert await observe(team, "source")


async def test_source_observation_bounds_utf8_bytes_with_embedded_nulls(
    team: Fixture, monkeypatch: pytest.MonkeyPatch
):
    cap = 8192
    monkeypatch.setattr(adapter, "MAX_SOURCE_ROW_BYTES", cap)
    # Compute all existing non-payload scalar bytes independently. SQLite's
    # canonical text conversion of the two numeric fields is explicit.
    row = dict(team.conn.execute("SELECT * FROM memories WHERE id='source'").fetchone())
    ordinary = sum(
        len(v.encode("utf-8"))
        for key, v in row.items()
        if key not in {"content", "client", "importance", "instruction_like"} and isinstance(v, str)
    )
    numeric = team.conn.execute(
        "SELECT length(CAST(importance AS BLOB))+length(CAST(instruction_like AS BLOB)) "
        "FROM memories WHERE id='source'"
    ).fetchone()[0]
    content = "é\0" * 1000
    # Keep 64 bytes below the explicit byte sum limit; SQLite implementation
    # overhead may legitimately impose an even more conservative bound.
    client = "z" * (cap - ordinary - numeric - len(content.encode("utf-8")) - 64)
    team.conn.execute(
        "UPDATE memories SET content=?,client=? WHERE id=?", (content, client, "source")
    )
    team.conn.commit()
    assert await observe(team, "source")
    team.conn.execute("UPDATE memories SET client=? WHERE id=?", (client + "z" * 65, "source"))
    team.conn.commit()
    with pytest.raises(WithdrawalConflict, match="row byte budget"):
        await observe(team, "source")


def test_source_row_bound_covers_all_exact_schema_columns():
    for query, fields in (
        (adapter._EVENT_OVERSIZE, adapter._EVENT_FIELDS),
        (adapter._FACT_OVERSIZE, adapter._FACT_FIELDS),
    ):
        columns = re.findall(r"CAST\((\w+) AS BLOB\)", query)
        assert len(columns) == len(fields) and set(columns) == set(fields)
        assert query.count("LIMIT 1") == 1


def test_source_row_bound_refuses_non_utf8_database():
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.execute("PRAGMA encoding='UTF-16le'")
        conn.execute("CREATE TABLE fixture (value TEXT)")
        assert conn.execute("PRAGMA encoding").fetchone()[0] == "UTF-16le"
        with pytest.raises(WithdrawalConflict, match="encoding"):
            adapter._source_row_budget(conn)


async def test_source_row_bound_checks_scope_before_scanning_content(
    team: Fixture, monkeypatch: pytest.MonkeyPatch
):
    team.conn.execute("UPDATE memories SET project=? WHERE id=?", ("foreign", "unrelated"))
    team.conn.commit()

    def must_not_scan(*args: object) -> None:
        raise AssertionError("Foreign rows must refuse before byte-size scan")

    monkeypatch.setattr(adapter, "_source_row_budget", must_not_scan)
    with pytest.raises(WithdrawalConflict, match="foreign source scope"):
        await observe(team, "source")
