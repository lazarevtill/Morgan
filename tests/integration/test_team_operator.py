"""The operator's offline commands, and what a running service refuses to open."""

from __future__ import annotations

import json
import secrets
import shutil
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from starlette.testclient import TestClient

from morgan_brain.surfaces import team_storage
from morgan_brain.surfaces.team_memory import TeamMemory, build_team_app, main
from morgan_brain.team_artifacts import TeamArtifact

NOTE = "Orion ships on Thursday"


@dataclass
class Deployment:
    """One data directory with its configuration, used over HTTP and by the operator."""

    home: Path
    capsys: pytest.CaptureFixture[str]
    env: dict[str, str]

    @property
    def data(self) -> Path:
        return self.home / "data"

    @property
    def copies(self) -> Path:
        return self.home / "copies"

    def configure(self, *spaces: str) -> None:
        grants = {space: ["read", "write"] for space in spaces}
        body = {
            "version": 1,
            "data_dir": str(self.data),
            "spaces": list(spaces),
            "agents": {"agent": {"token_env": "MORGAN_TEAM_KEY_A", "grants": grants}},
        }
        (self.home / "team.json").write_text(json.dumps(body), encoding="utf-8")

    def operator(self, *args: str) -> tuple[int, Any]:
        self.capsys.readouterr()
        code = main(["--config", str(self.home / "team.json"), *args])
        out, err = self.capsys.readouterr()
        return code, json.loads(out) if code == 0 else err

    def call(self, operation: str, space: str = "platform", **body: Any) -> tuple[int, Any]:
        service = TeamMemory.from_file(self.home / "team.json", self.env)
        with TestClient(build_team_app(service)) as http:
            reply = http.post(
                f"/v1/spaces/{space}/{operation}",
                json=body,
                headers={"Authorization": f"Bearer {self.env['MORGAN_TEAM_KEY_A']}"},
            )
        return reply.status_code, reply.json()

    def notes(self, space: str = "platform") -> list[str]:
        status, found = self.call("recall", space, query="Orion")
        assert status == 200, found
        return [row["text"] for row in found["memories"]]

    def backup(self) -> Path:
        code, done = self.operator("backup", "platform", "--into", str(self.copies))
        assert (code, done["notes"]) == (0, 1), done
        return Path(done["copy"])

    def restore(self, source: Path, space: str = "platform") -> tuple[int, Any]:
        return self.operator("restore", space, "--from", str(source), "--into", str(self.copies))


def deployment(home: Path, capsys: pytest.CaptureFixture[str]) -> Deployment:
    home.mkdir()
    made = Deployment(home, capsys, {"MORGAN_TEAM_KEY_A": secrets.token_urlsafe(32)})
    made.configure("platform", "sales")
    assert made.call("remember", text=NOTE)[0] == 201
    return made


@pytest.fixture
def team(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> Deployment:
    return deployment(tmp_path / "one", capsys)


REFUSED = (503, {"error": "team_store_unavailable"})


def test_a_recorded_database_that_is_missing_is_refused_and_can_be_restored(
    team: Deployment,
) -> None:
    copy = team.backup()
    assert copy.stat().st_mode & 0o077 == 0
    shutil.rmtree(team.data / "platform")
    assert team.call("recall", query="Orion") == REFUSED
    assert team.call("remember", text="new") == REFUSED
    assert not (team.data / "platform").exists()
    assert team.operator("create", "platform")[0] == 1

    code, done = team.restore(copy)
    assert (code, done["notes"]) == (0, 1), done
    assert team.notes() == [NOTE]


def test_a_restore_replaces_the_notes_and_keeps_a_copy_of_them(team: Deployment) -> None:
    copy = team.backup()
    assert team.call("remember", text="Orion slipped")[0] == 201
    code, done = team.restore(copy)
    assert (code, done["notes"], done["notes_before"]) == (0, 1, 2)
    assert team.notes() == [NOTE]
    assert team.restore(Path(done["copy_of_replaced_database"]))[1]["notes"] == 2


def test_a_copy_from_another_deployment_or_space_is_refused(
    team: Deployment, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    other = deployment(tmp_path / "two", capsys)
    foreign = other.backup()
    code, said = team.restore(foreign)
    assert (code, "another deployment" in said or "this deployment" in said) == (1, True)

    assert team.call("recall", "sales", query="Orion")[0] == 200
    code, said = team.restore(team.backup(), "sales")
    assert (code, "another space" in said) == (1, True)
    assert team.notes() == [NOTE]

    # Put in place by hand, past the command.
    shutil.copyfile(foreign, team.data / "platform/morgan.db")
    assert team.call("recall", query="Orion") == REFUSED


def test_a_retired_space_is_erased_and_its_name_starts_empty(team: Deployment) -> None:
    old = team.backup()
    retire = ("retire", "platform", "--into", str(team.copies))
    code, said = team.operator(*retire)
    assert (code, "Remove the space" in said) == (1, True)

    team.configure("sales")
    code, done = team.operator(*retire)
    assert (code, done["erased_notes"]) == (0, 1), done
    assert Path(done["copy"]).is_file()
    assert not (team.data / "platform").exists()

    team.configure("platform", "sales")
    with pytest.raises(ValueError, match="Retired spaces"):
        TeamMemory.from_file(team.home / "team.json", team.env)
    assert team.restore(old)[0] == 1
    assert team.operator("create", "platform")[0] == 0
    assert team.notes() == []
    assert team.restore(old)[0] == 1
    shutil.copyfile(old, team.data / "platform/morgan.db")
    assert team.call("recall", query="Orion") == REFUSED


def test_a_lost_space_can_be_retired_and_started_again(team: Deployment) -> None:
    shutil.rmtree(team.data / "platform")
    team.configure("sales")
    code, done = team.operator("retire", "platform", "--into", str(team.copies))
    assert (code, done["copy"]) == (0, None)
    team.configure("platform", "sales")
    assert team.operator("create", "platform")[0] == 0
    assert team.notes() == []


def test_a_database_from_before_identities_is_adopted_once(team: Deployment) -> None:
    (team.data / "spaces.json").unlink()
    database = team.data / "platform/morgan.db"
    with closing(sqlite3.connect(database)) as conn:
        conn.execute("DROP TABLE morgan_team_identity")
        conn.commit()
        unnamed = team.home / "unnamed.db"
        conn.execute("VACUUM INTO ?", (str(unnamed),))
    assert team.notes() == [NOTE]
    assert "platform" in json.loads((team.data / "spaces.json").read_text())["spaces"]
    assert team.restore(unnamed)[0] == 1


def test_a_directory_restored_without_its_record_does_not_start_lost_spaces(
    team: Deployment,
) -> None:
    assert team.call("remember", "sales", text="Orion was sold")[0] == 201
    (team.data / "spaces.json").unlink()
    shutil.rmtree(team.data / "sales")
    assert team.notes() == [NOTE]
    assert team.call("recall", "sales", query="Orion") == REFUSED


def test_copies_stay_out_of_the_data_directory(team: Deployment) -> None:
    code, said = team.operator("backup", "platform", "--into", str(team.data / "copies"))
    assert (code, "outside the data directory" in said) == (1, True)


def test_a_space_name_is_never_a_path(team: Deployment) -> None:
    outside = team.home / "outside"
    shutil.copytree(team.data / "platform", outside)
    code, said = team.operator("retire", "../outside", "--into", str(team.copies))
    assert (code, "Invalid space name" in said) == (1, True)
    assert (outside / "morgan.db").exists()


def test_first_exact_read_of_offline_provisioned_space_is_empty(team: Deployment) -> None:
    assert team.operator("create", "sales")[0] == 0
    path = team.data / "sales" / "morgan.db"
    before = path.read_bytes()
    with patch("morgan_brain.memory.store.db.sqlite_vec.load") as load:
        reply = team.call("evidence", "sales", ids=["unknown", "also-unknown"])
    load.assert_not_called()
    assert reply == (
        200,
        {"space": "sales", "records": [], "missing_ids": ["unknown", "also-unknown"]},
    )
    assert path.read_bytes() == before
    assert not path.with_name("morgan.db-wal").exists()
    # A partially initialized schema is not a legitimate empty database.
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("CREATE TABLE memories (id TEXT NOT NULL)")
        conn.commit()
    assert team.call("evidence", "sales", ids=["unknown"]) == REFUSED


def test_evidence_checks_schema_on_the_identity_snapshot(
    team: Deployment, monkeypatch: pytest.MonkeyPatch
) -> None:
    identity = team_storage._identity
    readers = []

    def advance_version(conn: sqlite3.Connection, space: str) -> team_storage.Identity | None:
        found = identity(conn, space)
        readers.append(conn)
        if len(readers) == 1:
            with closing(sqlite3.connect(team.data / "platform/morgan.db", timeout=0.1)) as writer:
                writer.execute("PRAGMA user_version=2147483647")
                writer.commit()
        return found

    monkeypatch.setattr(team_storage, "_identity", advance_version)
    assert team.call("evidence", ids=["unknown"]) == (
        200,
        {"space": "platform", "records": [], "missing_ids": ["unknown"]},
    )
    assert team.call("evidence", ids=["unknown"]) == REFUSED
    assert len(readers) == 2
    for reader in readers:
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            reader.execute("SELECT 1")


def test_only_the_operators_check_scans_the_whole_database(
    team: Deployment, monkeypatch: pytest.MonkeyPatch
) -> None:
    ran: list[str] = []
    connections = []
    connect = sqlite3.connect

    def traced(*args: Any, **options: Any) -> sqlite3.Connection:
        conn = connect(*args, **options)
        connections.append(conn)
        conn.set_trace_callback(ran.append)
        return conn

    monkeypatch.setattr(sqlite3, "connect", traced)
    status, found = team.call("evidence", ids=["unknown"])
    assert (status, found["missing_ids"]) == (200, ["unknown"])
    assert len(connections) == 1
    assert ran and "PRAGMA quick_check" not in ran
    team.operator("check")
    assert "PRAGMA quick_check" in ran


def test_correction_and_restore_preserve_historical_evidence(team: Deployment) -> None:
    """Document the current correction contract, not a withdrawal mechanism."""
    status, found = team.call("recall", query="Orion")
    assert status == 200
    source = found["memories"][0]["memory_id"]
    before = datetime.now(UTC).isoformat()
    copy = team.backup()
    code, saved = team.call("remember", text="Orion ships on Friday", revises=[source])
    assert code == 201
    revised = saved["memory_id"]

    assert team.notes() == ["Orion ships on Friday"]
    status, historical = team.call("recall", query="Orion", as_of=before)
    assert status == 200
    assert [row["memory_id"] for row in historical["memories"]] == [source]
    status, exact = team.call("evidence", ids=[source, revised])
    assert status == 200
    assert [(row["memory_id"], row["revision_state"]) for row in exact["records"]] == [
        (source, "inactive"),
        (revised, "active"),
    ]
    assert exact["records"][0]["text"] == NOTE

    # A verified older database is deliberately restorable in this contract.
    assert team.restore(copy)[0] == 0
    status, restored = team.call("evidence", ids=[source, revised])
    assert status == 200
    assert [row["memory_id"] for row in restored["records"]] == [source]
    assert restored["missing_ids"] == [revised]
    assert team.notes() == [NOTE]


def test_structured_derivations_remain_records_after_source_correction(team: Deployment) -> None:
    """Lineage can become non-current without withdrawing the derivative itself."""
    status, found = team.call("recall", query="Orion")
    assert status == 200
    source = found["memories"][0]["memory_id"]
    direct = TeamArtifact(
        kind="distill",
        title="Planning",
        text="Orion summary",
        origin="fixture",
        source_ids=[source],
    )
    code, saved = team.call(
        "remember", text=direct.encode(), request_id="direct", structured_artifact=True
    )
    assert code == 201
    indirect = TeamArtifact(
        kind="distill",
        title="Planning follow-up",
        text="Orion follow-up",
        origin="fixture",
        source_ids=[saved["memory_id"]],
    )
    code, child = team.call(
        "remember", text=indirect.encode(), request_id="indirect", structured_artifact=True
    )
    assert code == 201
    assert team.call("remember", text="Orion ships on Friday", revises=[source])[0] == 201

    status, exact = team.call("evidence", ids=[source, saved["memory_id"], child["memory_id"]])
    assert status == 200
    assert [(row["memory_id"], row["revision_state"]) for row in exact["records"]] == [
        (source, "inactive"),
        (saved["memory_id"], "active"),
        (child["memory_id"], "active"),
    ]
    assert TeamArtifact.decode(exact["records"][2]["text"]).source_ids == [saved["memory_id"]]
    assert team.call(
        "remember", text=direct.encode(), request_id="direct", structured_artifact=True
    ) == (201, saved)
