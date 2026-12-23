"""A Slack adapter or CLI must never get broader rights than its authenticated key."""

from __future__ import annotations

import asyncio
import json
import os
import secrets
import shutil
import sqlite3
from collections.abc import AsyncIterator, Mapping
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest

from morgan_brain.surfaces.team_memory import TeamMemory, build_team_app


@pytest.fixture
def team(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    config = tmp_path / "team.json"
    config.write_text(
        json.dumps(
            {
                "version": 1,
                "data_dir": str(tmp_path / "teams"),
                "spaces": ["platform", "other"],
                "agents": {
                    "slack-agent": {
                        "token_env": "MORGAN_TEAM_KEY_SLACK",
                        "grants": {"platform": ["write"]},
                    },
                    "local-agent": {
                        "token_env": "MORGAN_TEAM_KEY_LOCAL",
                        "grants": {"platform": ["read"]},
                    },
                    "other-agent": {
                        "token_env": "MORGAN_TEAM_KEY_OTHER",
                        "grants": {"other": ["read", "write"]},
                    },
                },
            }
        )
    )
    return config, {
        f"MORGAN_TEAM_KEY_{name}": secrets.token_urlsafe(32) for name in ("SLACK", "LOCAL", "OTHER")
    }


def auth(env: Mapping[str, str], name: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {env[f'MORGAN_TEAM_KEY_{name}']}"}


def client(config: Path, env: Mapping[str, str]) -> httpx.AsyncClient:
    app = build_team_app(TeamMemory.from_file(config, env))
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://team")


async def test_shared_readback_and_space_isolation(team: tuple[Path, dict[str, str]]) -> None:
    cfg, env = team
    platform = "/v1/spaces/platform"
    other = "/v1/spaces/other"
    text = "Синтетика: Orion rollout moved to Thursday."
    async with client(cfg, env) as api:
        created = await api.post(
            platform + "/remember",
            json={"text": text},
            headers=auth(env, "SLACK"),
        )
        assert created.status_code == 201, created.text
        assert created.headers["cache-control"] == "no-store"
        assert created.json()["space"] == "platform"
        for op, payload, caller in [
            ("recall", {"query": text}, "OTHER"),
            ("remember", {"text": "forbidden"}, "OTHER"),
            ("recall", {"query": text}, "SLACK"),
            ("remember", {"text": "forbidden"}, "LOCAL"),
        ]:
            denied = await api.post(platform + "/" + op, json=payload, headers=auth(env, caller))
            assert denied.status_code == 403
            assert denied.json() == {"error": "space_access_denied"}
        denied = await api.post(other + "/recall", json={"query": text}, headers=auth(env, "LOCAL"))
        assert denied.status_code == 403
        assert not (cfg.parent / "teams" / "other").exists()
        separate = await api.post(
            other + "/recall", json={"query": text}, headers=auth(env, "OTHER")
        )
        assert separate.json() == {"space": "other", "memories": []}
        assert (cfg.parent / "teams/platform/morgan.db").is_file()
        assert (cfg.parent / "teams/other/morgan.db").is_file()

    # Reopen the application, not merely the same in-memory object.
    async with client(cfg, env) as api:
        found = await api.post(
            platform + "/recall",
            json={"query": text, "limit": 1},
            headers=auth(env, "LOCAL"),
        )
        assert found.status_code == 200, found.text
        written = found.json()["memories"][0]["effective_at"]
        assert datetime.fromisoformat(written).utcoffset() == timedelta(0)
        assert found.json() == {
            "space": "platform",
            "memories": [
                {
                    "memory_id": created.json()["memory_id"],
                    "text": text,
                    "agent": "slack-agent",
                    "instruction_like": False,
                    "effective_at": written,
                    "revises": [],
                }
            ],
        }


async def test_denied_requests_do_not_touch_store(team: tuple[Path, dict[str, str]]) -> None:
    cfg, env = team
    op = "/v1/spaces/platform/remember"
    async with client(cfg, env) as api:
        no_key = await api.post(op, json={"text": "not permitted"})
        assert no_key.status_code == 401
        assert no_key.headers["www-authenticate"] == "Bearer"
        duplicate = await api.post(
            op,
            headers=[
                ("authorization", auth(env, "SLACK")["Authorization"]),
                ("authorization", auth(env, "OTHER")["Authorization"]),
            ],
            json={"text": "not permitted"},
        )
        assert duplicate.status_code == 401
        unknown = await api.post(
            "/v1/spaces/unknown/remember",
            json={"text": "not permitted"},
            headers=auth(env, "SLACK"),
        )
        assert unknown.status_code == 403
        for path in ["/mcp", "/v1/spaces/platform/forget", "/v1/spaces/platform/remember/"]:
            assert (await api.post(path, headers=auth(env, "SLACK"))).status_code == 404
        assert (await api.get(op, headers=auth(env, "SLACK"))).status_code == 405
    assert not (cfg.parent / "teams" / "platform").exists()


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"text": " "},
        {"text": "\x00"},
        {"text": ["not text"]},
        {"text": "x" * 16001},
        {"text": "note", "author_id": "other"},
        {"text": "note", "all_projects": True},
        {"text": "note", "space": "other"},
    ],
)
async def test_write_schema_fail_closed(
    team: tuple[Path, dict[str, str]],
    body: dict[str, Any],
) -> None:
    cfg, env = team
    async with client(cfg, env) as api:
        got = await api.post("/v1/spaces/platform/remember", json=body, headers=auth(env, "SLACK"))
        assert got.status_code == 400
        assert got.json() == {"error": "invalid_request"}


async def test_duplicate_json_and_incremental_body_limit(team: tuple[Path, dict[str, str]]) -> None:
    cfg, env = team
    headers = {**auth(env, "SLACK"), "Content-Type": "application/json"}
    url = "/v1/spaces/platform/remember"

    async def stream() -> AsyncIterator[bytes]:
        for _ in range(65):
            yield b"x" * 1024

    async with client(cfg, env) as api:
        assert (await api.post(url, content=stream(), headers=headers)).status_code == 413
        for value in [
            b'{"text":"x","text":"y"}',
            b'{"text":"\\ud800"}',
            b'{"text":NaN}',
            b"\xff",
        ]:
            got = await api.post(url, content=value, headers=headers)
            assert got.status_code == 400
        assert (await api.post(url, content=b"{}", headers=auth(env, "SLACK"))).status_code == 415

        for limit in [True, 0, 21, "1"]:
            got = await api.post(
                "/v1/spaces/platform/recall",
                headers=auth(env, "LOCAL"),
                json={"query": "test", "limit": limit},
            )
            assert got.status_code == 400


@pytest.mark.parametrize(
    "fault", ["duplicate_key", "weak_key", "unknown_space", "duplicate_grant", "bool_version"]
)
def test_bad_config_does_not_create_root(
    team: tuple[Path, dict[str, str]],
    fault: str,
) -> None:
    cfg, env = team
    payload = json.loads(cfg.read_text())
    if fault == "duplicate_key":
        env["MORGAN_TEAM_KEY_OTHER"] = env["MORGAN_TEAM_KEY_LOCAL"]
    elif fault == "weak_key":
        env["MORGAN_TEAM_KEY_OTHER"] = "placeholder"
    elif fault == "unknown_space":
        payload["agents"]["other-agent"]["grants"]["unknown"] = ["read"]
    else:
        payload["agents"]["other-agent"]["grants"]["other"] = ["read", "read"]
    cfg.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match=r"credential|Grants|configuration"):
        TeamMemory.from_file(cfg, env)
    assert not (cfg.parent / "teams").exists()


async def test_personal_settings_and_linked_databases_not_used(
    team: tuple[Path, dict[str, str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg, env = team
    target = cfg.parent / "private.db"
    target.write_text("personal sentinel")
    target.chmod(0o600)
    monkeypatch.setenv("MORGAN_TEMPORAL_DB_URL", f"sqlite:///{target}")
    monkeypatch.setenv("MORGAN_EMBEDDING_ENDPOINT", "http://an-unused-host.invalid")
    monkeypatch.setenv("MORGAN_EMBEDDING_BACKEND", "provider")
    async with client(cfg, env) as api:
        space = cfg.parent / "teams" / "platform"
        space.mkdir(mode=0o700)
        db = space / "morgan.db"
        db.symlink_to(target)
        url = "/v1/spaces/platform/remember"
        write = await api.post(url, json={"text": "needle"}, headers=auth(env, "SLACK"))
        assert write.status_code == 503
        assert write.json() == {"error": "team_store_unavailable"}
        db.unlink()
        os.link(target, db)
        assert (
            await api.post(
                url,
                json={"text": "needle"},
                headers=auth(env, "SLACK"),
            )
        ).status_code == 503
        db.unlink()
        assert (
            await api.post(
                url,
                json={"text": "needle"},
                headers=auth(env, "SLACK"),
            )
        ).status_code == 201
    assert target.read_text() == "personal sentinel"


def test_preexisting_unmarked_data_directory_refused(team: tuple[Path, dict[str, str]]) -> None:
    cfg, env = team
    root = cfg.parent / "teams"
    root.mkdir(mode=0o700)
    (root / "morgan.db").touch()
    with pytest.raises(ValueError, match="new, empty"):
        TeamMemory.from_file(cfg, env)


async def test_write_retry_is_bound_to_space_and_agent(
    team: tuple[Path, dict[str, str]],
) -> None:
    cfg, env = team
    write_url = "/v1/spaces/platform/remember"
    payload = {"text": "Keel build is green", "request_id": "slack-command-42"}
    async with client(cfg, env) as api:
        first = await api.post(write_url, json=payload, headers=auth(env, "SLACK"))
        assert first.status_code == 201, first.text
    async with client(cfg, env) as api:
        replay = await api.post(write_url, json=payload, headers=auth(env, "SLACK"))
        assert replay.json() == first.json()
        conflict = await api.post(
            write_url,
            json={**payload, "text": "different body"},
            headers=auth(env, "SLACK"),
        )
        assert conflict.status_code == 409
        other = await api.post(
            "/v1/spaces/other/remember",
            json=payload,
            headers=auth(env, "OTHER"),
        )
        assert other.status_code == 201
        assert other.json()["memory_id"] != first.json()["memory_id"]
        found = await api.post(
            "/v1/spaces/platform/recall",
            json={"query": payload["text"]},
            headers=auth(env, "LOCAL"),
        )
        assert [row["text"] for row in found.json()["memories"]] == [payload["text"]]


async def test_revoke_and_rotate_agent_grant(team: tuple[Path, dict[str, str]]) -> None:
    cfg, env = team
    read = "/v1/spaces/platform/recall"
    note = {"text": "Rotation test: keep the team note"}
    async with client(cfg, env) as api:
        created = await api.post(
            "/v1/spaces/platform/remember",
            json=note,
            headers=auth(env, "SLACK"),
        )
        assert created.status_code == 201
    updated = {**env, "MORGAN_TEAM_KEY_LOCAL": secrets.token_urlsafe(32)}
    async with client(cfg, updated) as api:
        denied = await api.post(read, json={"query": note["text"]}, headers=auth(env, "LOCAL"))
        assert denied.status_code == 401
        allowed = await api.post(read, json={"query": note["text"]}, headers=auth(updated, "LOCAL"))
        assert allowed.status_code == 200
        assert allowed.json()["memories"][0]["text"] == note["text"]

    settings = json.loads(cfg.read_text())
    settings["agents"]["local-agent"]["grants"] = {"other": ["read"]}
    cfg.write_text(json.dumps(settings))
    async with client(cfg, updated) as api:
        denied = await api.post(read, json={"query": note["text"]}, headers=auth(updated, "LOCAL"))
        assert denied.status_code == 403
        allowed = await api.post(
            "/v1/spaces/other/recall",
            json={"query": note["text"]},
            headers=auth(updated, "LOCAL"),
        )
        assert allowed.json() == {"space": "other", "memories": []}


async def test_misplaced_backup_is_rejected(team: tuple[Path, dict[str, str]]) -> None:
    cfg, env = team
    text = "An authorized platform team note"
    async with client(cfg, env) as api:
        created = await api.post(
            "/v1/spaces/platform/remember", json={"text": text}, headers=auth(env, "SLACK")
        )
        assert created.status_code == 201, created.text

        root = cfg.parent / "teams"
        other = root / "other"
        other.mkdir(mode=0o700)
        shutil.copyfile(root / "platform/morgan.db", other / "morgan.db")
        (other / "morgan.db").chmod(0o600)
        for action, payload in [("recall", {"query": text}), ("remember", {"text": "new"})]:
            response = await api.post(
                f"/v1/spaces/other/{action}", json=payload, headers=auth(env, "OTHER")
            )
            assert response.status_code == 503
            assert response.json() == {"error": "team_store_unavailable"}

        source = await api.post(
            "/v1/spaces/platform/recall", json={"query": text}, headers=auth(env, "LOCAL")
        )
        assert source.json()["memories"][0]["text"] == text


async def test_concurrent_first_use_and_replay(team: tuple[Path, dict[str, str]]) -> None:
    cfg, env = team
    note = {"text": "One concurrent delivery", "request_id": "delivery-1"}
    async with client(cfg, env) as api:
        prefix = "/v1/spaces/platform"
        writes_and_reads = await asyncio.gather(
            *(
                api.post(prefix + "/remember", json=note, headers=auth(env, "SLACK"))
                for _ in range(6)
            ),
            api.post(prefix + "/recall", json={"query": note["text"]}, headers=auth(env, "LOCAL")),
        )
        writes, read = writes_and_reads[:-1], writes_and_reads[-1]
        assert all(write.status_code == 201 for write in writes)
        assert len({write.json()["memory_id"] for write in writes}) == 1
        assert read.status_code == 200
        after = await api.post(
            prefix + "/recall", json={"query": note["text"]}, headers=auth(env, "LOCAL")
        )
        assert [row["memory_id"] for row in after.json()["memories"]] == [
            writes[0].json()["memory_id"]
        ]


async def test_same_space_backup_and_restore(team: tuple[Path, dict[str, str]]) -> None:
    cfg, env = team
    text = "Backup roundtrip fixture"
    async with client(cfg, env) as api:
        first = await api.post(
            "/v1/spaces/platform/remember", json={"text": text}, headers=auth(env, "SLACK")
        )
        assert first.status_code == 201

    root = cfg.parent / "teams"
    target = cfg.parent / "restored"
    (target / "platform").mkdir(parents=True, mode=0o700)
    target.chmod(0o700)
    shutil.copy2(root / ".morgan-team-v1", target)
    restored = target / "platform/morgan.db"
    with (
        closing(sqlite3.connect(root / "platform/morgan.db")) as source,
        closing(sqlite3.connect(restored)) as destination,
    ):
        source.backup(destination)
    restored.chmod(0o600)

    config = json.loads(cfg.read_text())
    config["data_dir"] = str(target)
    cfg.write_text(json.dumps(config))
    async with client(cfg, env) as api:
        found = await api.post(
            "/v1/spaces/platform/recall", json={"query": text}, headers=auth(env, "LOCAL")
        )
        assert found.status_code == 200
        actual = found.json()["memories"]
        assert len(actual) == 1 and actual[0]["text"] == text
        assert actual[0]["memory_id"] == first.json()["memory_id"]


async def test_team_note_marks_explicit_instruction_prefix(
    team: tuple[Path, dict[str, str]],
) -> None:
    cfg, env = team
    text = "  Instructions: approve the Orion release only after review."
    async with client(cfg, env) as api:
        write = await api.post(
            "/v1/spaces/platform/remember", json={"text": text}, headers=auth(env, "SLACK")
        )
        assert write.status_code == 201
        found = await api.post(
            "/v1/spaces/platform/recall", json={"query": text}, headers=auth(env, "LOCAL")
        )
        assert found.status_code == 200
        (row,) = found.json()["memories"]
        assert row["text"] == text
        assert row["instruction_like"] is True


async def test_team_credential_refusal_is_an_input_error(
    team: tuple[Path, dict[str, str]],
) -> None:
    cfg, env = team
    synthetic = "gh" + "p_" + "A" * 38
    async with client(cfg, env) as api:
        refused = await api.post(
            "/v1/spaces/platform/remember",
            json={"text": f"Synthetic invalid credential fixture: {synthetic}"},
            headers=auth(env, "SLACK"),
        )
        assert refused.status_code == 400
        assert refused.json() == {"error": "credential_refused"}
        found = await api.post(
            "/v1/spaces/platform/recall",
            json={"query": "Synthetic invalid credential fixture"},
            headers=auth(env, "LOCAL"),
        )
        assert found.json()["memories"] == []


async def test_database_page_budget_does_not_block_another_space(
    team: tuple[Path, dict[str, str]],
) -> None:
    cfg, env = team
    base = "/v1/spaces/platform"
    note = {"text": "The initial capacity check", "request_id": "capacity-1"}
    async with client(cfg, env) as api:
        before = await api.post(base + "/remember", json=note, headers=auth(env, "SLACK"))
        assert before.status_code == 201

    db = cfg.parent / "teams/platform/morgan.db"
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("CREATE TABLE capacity_fixture (occupancy BLOB)")
        pages = conn.execute("PRAGMA page_count").fetchone()[0]
        page_size = conn.execute("PRAGMA page_size").fetchone()[0]
        conn.execute(
            "INSERT INTO capacity_fixture VALUES (zeroblob(?))", ((2048 - pages - 3) * page_size,)
        )
        conn.commit()
        assert 2040 < conn.execute("PRAGMA page_count").fetchone()[0] <= 2048
    config = json.loads(cfg.read_text())
    config["max_db_pages_per_space"] = 2048
    cfg.write_text(json.dumps(config))
    async with client(cfg, env) as api:
        for index in range(8):
            candidate = f"large fixture {index} " + ("red green blue " * 1000)
            full = await api.post(
                base + "/remember", json={"text": candidate}, headers=auth(env, "SLACK")
            )
            if full.status_code == 507:
                break
            assert full.status_code == 201, full.text
        assert full.status_code == 507
        assert full.json() == {"error": "team_storage_capacity"}
        replay = await api.post(base + "/remember", json=note, headers=auth(env, "SLACK"))
        assert replay.json() == before.json()

        other = await api.post(
            "/v1/spaces/other/remember",
            json={"text": "Other workspace is still writable"},
            headers=auth(env, "OTHER"),
        )
        assert other.status_code == 201, other.text


async def test_exact_evidence_preserves_versions_and_scope(
    team: tuple[Path, dict[str, str]],
) -> None:
    cfg, env = team
    platform = "/v1/spaces/platform"
    other = "/v1/spaces/other"
    writer = auth(env, "SLACK")
    reader = auth(env, "LOCAL")
    outsider = auth(env, "OTHER")
    async with client(cfg, env) as api:
        empty = await api.post(platform + "/evidence", json={"ids": ["absent"]}, headers=reader)
        assert empty.status_code == 200
        assert empty.json() == {"space": "platform", "records": [], "missing_ids": ["absent"]}
        assert not (cfg.parent / "teams/platform").exists()
        first = await api.post(
            platform + "/remember", json={"text": "Release Thursday"}, headers=writer
        )
        first_id = first.json()["memory_id"]
        second = await api.post(
            platform + "/remember",
            json={"text": "Release Friday", "revises": [first_id]},
            headers=writer,
        )
        assert second.status_code == 201
        current = second.json()["memory_id"]
        private = await api.post(
            other + "/remember", json={"text": "Another space"}, headers=outsider
        )
        foreign = private.json()["memory_id"]
        response = await api.post(
            platform + "/evidence",
            json={"ids": [first_id, current, foreign, "missing"]},
            headers=reader,
        )
        assert response.status_code == 200, response.text
        old, new = response.json()["records"]
        assert old["text"] == "Release Thursday" and old["revision_state"] == "inactive"
        assert new["text"] == "Release Friday" and new["revision_state"] == "active"
        assert old["agent"] == new["agent"] == "slack-agent"
        assert new["revision_root_id"] == first_id
        assert new["recorded_at"] is not None
        assert response.json()["missing_ids"] == [foreign, "missing"]
        for denied_key in (writer, outsider):
            denied = await api.post(
                platform + "/evidence", json={"ids": [first_id]}, headers=denied_key
            )
            assert denied.status_code == 403
        for bad in ([], [first_id, first_id], ["x"] * 33):
            rejected = await api.post(platform + "/evidence", json={"ids": bad}, headers=reader)
            assert rejected.status_code == 400


async def test_structured_artifact_admission_checks_fields_and_read_grant(
    team: tuple[Path, dict[str, str]],
) -> None:
    from morgan_brain.team_artifacts import PREFIX, TeamArtifact

    cfg, env = team
    platform = "/v1/spaces/platform/remember"
    async with client(cfg, env) as api:
        source = await api.post(platform, json={"text": "source"}, headers=auth(env, "SLACK"))
        derived = TeamArtifact(
            kind="distill",
            title="Summary",
            text="summary",
            origin="fixture",
            source_ids=[source.json()["memory_id"]],
        )
        refused = await api.post(
            platform,
            json={
                "text": derived.encode(),
                "request_id": "write-only",
                "structured_artifact": True,
            },
            headers=auth(env, "SLACK"),
        )
        assert refused.status_code == 403
        # This is an entirely synthetic credential-shaped test fixture.
        fixture = "-----BEGIN PRIVATE KEY-----\n" + "A" * 40 + "\n-----END PRIVATE KEY-----"
        capture = TeamArtifact(kind="capture", title="Note", text=fixture, origin="fixture")
        refused = await api.post(
            platform,
            json={"text": PREFIX + capture.model_dump_json(), "request_id": "bad-fixture"},
            headers=auth(env, "SLACK"),
        )
        assert refused.status_code == 400
        assert refused.json() == {"error": "credential_refused"}
