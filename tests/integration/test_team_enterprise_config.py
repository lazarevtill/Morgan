"""Synthetic enterprise-sized static roster and safe reloads through HTTP routes."""

from __future__ import annotations

import asyncio
import io
import json
import os
import secrets
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import httpx
import pytest
from structlog.testing import capture_logs

from morgan_brain.surfaces.team_config import (
    MAX_AGENTS,
    MAX_BODY,
    MAX_CONFIG_BYTES,
    MAX_SPACES,
    agents_of,
    effective_grants,
    read_config,
)
from morgan_brain.surfaces.team_memory import TeamMemory, build_team_app, main

PLATFORM = "/v1/spaces/platform"
CATALOG = "/v1/spaces/catalog"


def _key(name: str) -> str:
    return f"MORGAN_TEAM_KEY_{name.upper()}"


def _credentials() -> dict[str, str]:
    names = ("reader", "writer", "other")
    return {_key(name): secrets.token_urlsafe(32) for name in names}


def _headers(env: dict[str, str], name: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {env[_key(name)]}"}


def _baseline(root: Path) -> dict:
    return {
        "version": 1,
        "data_dir": str(root / "store"),
        "spaces": ["platform", "other"],
        "agents": {
            "reader": {"token_env": _key("reader"), "grants": {"platform": ["read"]}},
            "writer": {"token_env": _key("writer"), "grants": {"platform": ["write"]}},
            "other": {"token_env": _key("other"), "grants": {"other": ["read", "write"]}},
        },
    }


def _expand(config: dict, env: dict[str, str]) -> list[str]:
    members = []
    config["spaces"].extend(f"space-{index:04d}" for index in range(MAX_SPACES - 2))
    for index in range(MAX_AGENTS - len(config["agents"])):
        member = f"agent-{index:05d}"
        variable = f"MORGAN_TEAM_KEY_FIXTURE_{index}"
        env[variable] = secrets.token_urlsafe(32)
        config["agents"][member] = {"token_env": variable, "grants": {}}
        members.append(member)
    # 9,997 × 25 inherited grants plus the three direct identities is close
    # to the expansion budget without making every space visible.
    grants = {"platform": ["read"]} | {space: ["read"] for space in config["spaces"][2:26]}
    config["teams"] = {"cohort": {"members": members, "grants": grants}}
    return members


def _write(path: Path, configuration: dict) -> None:
    path.write_text(json.dumps(configuration), encoding="utf-8")


def test_config_checks_for_trailing_data_after_a_short_read(tmp_path: Path) -> None:
    with patch.object(Path, "open") as opened:
        read = opened.return_value.__enter__.return_value.read
        read.side_effect = [json.dumps(_baseline(tmp_path)).encode(), b"!", b""]
        with pytest.raises(ValueError, match="Invalid team configuration"):
            read_config(tmp_path / "team.json")
        assert all(0 < call.args[0] <= io.DEFAULT_BUFFER_SIZE for call in read.call_args_list)


async def _remember(api: httpx.AsyncClient, env: dict[str, str], text: str, **kwargs) -> str:
    result = await api.post(
        PLATFORM + "/remember", headers=_headers(env, "writer"), json={"text": text, **kwargs}
    )
    assert result.status_code == 201
    return result.json()["memory_id"]


async def _evidence(api: httpx.AsyncClient, env: dict[str, str], ids: list[str]) -> dict:
    result = await api.post(
        PLATFORM + "/evidence", headers=_headers(env, "reader"), json={"ids": ids}
    )
    assert result.status_code == 200
    return result.json()


async def _visibility(
    api: httpx.AsyncClient, env: dict[str, str], members: list[str], grants: dict
) -> None:
    expected = [
        {"space": space, "permissions": ["read"], "read_sources": ["notes"]}
        for space in sorted(grants)
    ]
    for index, member in enumerate(members):
        response = await api.get(
            CATALOG, headers={"Authorization": f"Bearer {env[f'MORGAN_TEAM_KEY_FIXTURE_{index}']}"}
        )
        assert response.status_code == 200
        assert response.json()["agent"] == member
        assert response.json()["spaces"] == expected


async def _invalid_reloads(app, path: Path, configuration: dict, env: dict[str, str]) -> None:
    original = await asyncio.to_thread(path.read_bytes)
    # Identity conflict, expansion budget and oversized operator input all leave
    # the previous service live. No new storage is touched by these invalid configurations.
    duplicates = dict(env)
    duplicates["MORGAN_TEAM_KEY_FIXTURE_0"] = env[_key("reader")]
    assert not await app.state.reload(path, duplicates)
    cohort = configuration["teams"]["cohort"]
    original_grants = cohort["grants"]
    cohort["grants"] = {space: ["read"] for space in configuration["spaces"][:30]}
    _write(path, configuration)
    assert not await app.state.reload(path, env)
    await asyncio.to_thread(path.write_bytes, b" " * (MAX_CONFIG_BYTES + 1))
    assert not await app.state.reload(path, env)
    await asyncio.to_thread(path.write_bytes, original)
    configuration["teams"]["cohort"]["grants"] = original_grants


async def test_enterprise_roster_reload_preserves_authorization_and_evidence(
    tmp_path: Path,
) -> None:
    cfg, env = tmp_path / "team.json", _credentials()
    configuration = _baseline(tmp_path)
    _write(cfg, configuration)
    app = build_team_app(TeamMemory.from_file(cfg, env))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://team"
    ) as api:
        old = await _remember(api, env, "Release Thursday")
        current = await _remember(api, env, "Release Friday", revises=[old])
        before = await _evidence(api, env, [old, current])
        assert [(row["text"], row["revision_state"]) for row in before["records"]] == [
            ("Release Thursday", "inactive"),
            ("Release Friday", "active"),
        ]

        members = _expand(configuration, env)
        _write(cfg, configuration)
        assert cfg.stat().st_size > MAX_BODY
        assert len(configuration["agents"]) == MAX_AGENTS
        started = perf_counter()
        assert await app.state.reload(cfg, env)
        reload_ms = (perf_counter() - started) * 1000
        started = perf_counter()
        await _visibility(api, env, members, configuration["teams"]["cohort"]["grants"])
        elapsed = (perf_counter() - started) * 1000
        print(
            f"roster={MAX_AGENTS} spaces={MAX_SPACES} "
            f"reload_ms={reload_ms:.1f} catalog_total_ms={elapsed:.1f} "
            f"config_bytes={cfg.stat().st_size}"
        )
        assert (await _evidence(api, env, [old, current])) == before

        for caller, route, body in (
            ("reader", "/remember", {"text": "denied"}),
            ("writer", "/recall", {"query": "Release"}),
            ("other", "/recall", {"query": "Release"}),
        ):
            assert (
                await api.post(PLATFORM + route, json=body, headers=_headers(env, caller))
            ).status_code == 403
        oversized = await api.post(
            PLATFORM + "/remember",
            content=b" " * (MAX_BODY + 1),
            headers={**_headers(env, "writer"), "Content-Type": "application/json"},
        )
        assert oversized.status_code == 413

        ledger = tmp_path / "store" / "spaces.json"
        ledger_before = ledger.read_bytes()
        await _invalid_reloads(app, cfg, configuration, env)
        assert await _evidence(api, env, [old, current]) == before
        assert ledger.read_bytes() == ledger_before

        # Revoke one inherited identity; rotate the reader without altering scope.
        revoked = members[0]
        del configuration["agents"][revoked]
        configuration["teams"]["cohort"]["members"].remove(revoked)
        previous_reader = _headers(env, "reader")
        env[_key("reader")] = secrets.token_urlsafe(32)
        _write(cfg, configuration)
        assert await app.state.reload(cfg, env)
        assert (await api.get(CATALOG, headers=previous_reader)).status_code == 401
        assert (
            await api.get(
                CATALOG, headers={"Authorization": f"Bearer {env['MORGAN_TEAM_KEY_FIXTURE_0']}"}
            )
        ).status_code == 401
        assert await _evidence(api, env, [old, current]) == before
        latest = await api.post(
            PLATFORM + "/recall", headers=_headers(env, "reader"), json={"query": "Release"}
        )
        assert latest.json()["memories"][0]["memory_id"] == current
        assert ledger.read_bytes() == ledger_before

    started = perf_counter()
    reopened = await asyncio.to_thread(TeamMemory.from_file, cfg, env)
    print(f"cold_open_ms={(perf_counter() - started) * 1000:.1f}")
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=build_team_app(reopened)), base_url="http://team"
    ) as api:
        assert await _evidence(api, env, [old, current]) == before
        assert (await api.get(CATALOG, headers=previous_reader)).status_code == 401


@contextmanager
def _serve(
    cfg: Path, env: dict[str, str], *, revocations: Path | None = None
) -> Iterator[tuple[str, subprocess.Popen[bytes]]]:
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    log = cfg.parent / "server.log"
    command = [
        sys.executable,
        "-m",
        "morgan_brain.surfaces.team_memory",
        "--config",
        str(cfg),
        "--port",
        str(port),
    ]
    if revocations is not None:
        command.extend(["--revocations", str(revocations)])
    with log.open("wb") as output:
        process = subprocess.Popen(
            command,
            env={"PATH": os.defpath, "PYTHONPATH": str(Path.cwd()), **env},
            stdout=output,
            stderr=output,
        )
    origin = f"http://127.0.0.1:{port}"
    try:
        for _ in range(200):
            assert process.poll() is None, "Team process exited before readiness"
            if "running on" in log.read_text(encoding="utf-8"):
                break
            time.sleep(0.05)
        else:
            raise AssertionError("Team process did not start")
        yield origin, process
    finally:
        process.terminate()
        process.wait(timeout=10)


def test_cli_large_roster_restart_keeps_note(tmp_path: Path) -> None:
    cfg, env = tmp_path / "team.json", _credentials()
    configuration = _baseline(tmp_path)
    _expand(configuration, env)
    _write(cfg, configuration)
    started = perf_counter()
    with _serve(cfg, env) as (origin, _), httpx.Client(base_url=origin, trust_env=False) as api:
        print(f"cli_start_ms={(perf_counter() - started) * 1000:.1f}")
        note = api.post(
            PLATFORM + "/remember", headers=_headers(env, "writer"), json={"text": "Stable marker"}
        )
        assert note.status_code == 201
        memory_id = note.json()["memory_id"]
    with _serve(cfg, env) as (origin, _), httpx.Client(base_url=origin, trust_env=False) as api:
        result = api.post(
            PLATFORM + "/recall", json={"query": "Stable marker"}, headers=_headers(env, "reader")
        )
        assert result.status_code == 200
        assert result.json()["memories"][0]["memory_id"] == memory_id
        assert result.json()["memories"][0]["text"] == "Stable marker"


def test_index_matches_reference_scan_at_large_roster(tmp_path: Path) -> None:
    cfg, env = tmp_path / "team.json", _credentials()
    configuration = _baseline(tmp_path)
    _expand(configuration, env)
    _write(cfg, configuration)
    service = TeamMemory.from_file(cfg, env)
    roster = agents_of(read_config(cfg), env)
    scans, indexed = [], []
    for index in range(1000):
        candidate = env[f"MORGAN_TEAM_KEY_FIXTURE_{index * 9}"]
        started = perf_counter()
        expected = None
        for agent in roster:
            if secrets.compare_digest(candidate, agent.token.get_secret_value()):
                expected = agent
        scans.append((perf_counter() - started) * 1e6)
        started = perf_counter()
        actual = service.principal(f"Bearer {candidate}")
        indexed.append((perf_counter() - started) * 1e6)
        assert actual == expected
    # Nearest-rank p95 over exactly 1,000 samples (rank 950, one-based).
    print(
        f"scan_median_us={median(scans):.2f} scan_p95_us={sorted(scans)[949]:.2f} "
        f"indexed_median_us={median(indexed):.2f} indexed_p95_us={sorted(indexed)[949]:.2f}"
    )
    assert service.principal(f"Bearer {secrets.token_urlsafe(32)}") is None


def _reload(process: subprocess.Popen[bytes], log: Path, event: str) -> None:
    seen = log.read_text(encoding="utf-8").count(event)
    process.send_signal(signal.SIGHUP)
    for _ in range(200):
        if log.read_text(encoding="utf-8").count(event) > seen:
            return
        time.sleep(0.05)
    raise AssertionError("No configuration reload acknowledgement")


def test_cli_mixed_reload_keeps_old_roster_until_valid_revoke(tmp_path: Path) -> None:
    cfg, env = tmp_path / "team.json", _credentials()
    configuration = _baseline(tmp_path)
    configuration["agents"]["other"]["grants"]["platform"] = ["read"]
    env[_key("other_next")] = secrets.token_urlsafe(32)
    _write(cfg, configuration)
    log = cfg.parent / "server.log"
    with (
        _serve(cfg, env) as (origin, process),
        httpx.Client(base_url=origin, trust_env=False) as api,
    ):
        previous_reader = _headers(env, "reader")
        note = api.post(
            PLATFORM + "/remember",
            headers=_headers(env, "writer"),
            json={"text": "Stable evidence"},
        )
        assert note.status_code == 201
        memory_id = note.json()["memory_id"]
        # The parent changing its own environment does not change the launched process.
        env[_key("joiner")] = secrets.token_urlsafe(32)
        del configuration["agents"]["reader"]
        configuration["agents"]["joiner"] = {
            "token_env": _key("joiner"),
            "grants": {"platform": ["read"]},
        }
        _write(cfg, configuration)
        _reload(process, log, "team-memory.reload-refused")
        assert api.get(CATALOG, headers=previous_reader).status_code == 200
        assert api.get(CATALOG, headers=_headers(env, "joiner")).status_code == 401
        # Validate and apply the revocation alone, then rotate an already-provisioned key.
        del configuration["agents"]["joiner"]
        _write(cfg, configuration)
        _reload(process, log, "team-memory.reloaded")
        assert api.get(CATALOG, headers=previous_reader).status_code == 401
        configuration["agents"]["other"]["token_env"] = _key("other_next")
        _write(cfg, configuration)
        _reload(process, log, "team-memory.reloaded")
        assert api.get(CATALOG, headers=_headers(env, "other")).status_code == 401
        result = api.post(
            PLATFORM + "/recall",
            headers=_headers(env, "other_next"),
            json={"query": "Stable evidence"},
        )
        assert result.json()["memories"][0]["memory_id"] == memory_id
        assert result.json()["memories"][0]["text"] == "Stable evidence"


async def test_reload_acknowledges_generation_without_credentials(tmp_path: Path) -> None:
    cfg, env = tmp_path / "team.json", _credentials()
    configuration = _baseline(tmp_path)
    _write(cfg, configuration)
    app = build_team_app(TeamMemory.from_file(cfg, env))
    with capture_logs() as logs:
        assert not await app.state.reload(cfg, {})
        assert await app.state.reload(cfg, env)
    assert [(row["event"], row["reload_attempt"], row["generation"]) for row in logs] == [
        ("team-memory.reload-refused", 1, 1),
        ("team-memory.reloaded", 2, 2),
    ]
    assert all(token not in repr(logs) for token in env.values())


def _deny_file(root: Path) -> Path:
    directory = root / "operator"
    directory.mkdir(mode=0o700)
    return directory / "revocations.json"


def _deny(path: Path, names: list[str]) -> None:
    _write(path, {"version": 1, "revoked_agents": names})
    path.chmod(0o600)


def _ledger_notes(api: httpx.Client, env: dict[str, str], revoked: str) -> list[str]:
    ids = []
    for text in ("Release is Tuesday", "Release is Wednesday"):
        body = {"text": text, "revises": ids.copy()}
        reply = api.post(PLATFORM + "/remember", headers=_headers(env, revoked), json=body)
        assert reply.status_code == 201
        ids.append(reply.json()["memory_id"])
    return ids


def _observe(api: httpx.Client, env: dict[str, str], ids: list[str]) -> dict:
    reply = api.post(PLATFORM + "/evidence", headers=_headers(env, "reader"), json={"ids": ids})
    assert reply.status_code == 200
    return reply.json()


def _denied(api: httpx.Client, env: dict[str, str], name: str) -> None:
    headers = _headers(env, name)
    for route in ("/v1/spaces", CATALOG):
        assert api.get(route, headers=headers).status_code == 401
    for route, data in (
        ("/remember", {"text": "Not admitted"}),
        ("/recall", {"query": "Release"}),
        ("/evidence", {"ids": ["marker"]}),
        ("/decisions", {}),
    ):
        assert api.post(PLATFORM + route, headers=headers, json=data).status_code == 401


def test_cli_independent_revocation_keeps_evidence_on_mixed_reload_and_restart(
    tmp_path: Path,
) -> None:
    cfg, env, revocations = tmp_path / "team.json", _credentials(), _deny_file(tmp_path)
    configuration = _baseline(tmp_path)
    configuration["agents"]["writer"]["grants"]["platform"] = ["read", "write"]
    _write(cfg, configuration)
    _deny(revocations, [])
    log = cfg.parent / "server.log"
    with (
        _serve(cfg, env, revocations=revocations) as (origin, process),
        httpx.Client(base_url=origin, trust_env=False) as api,
    ):
        ids = _ledger_notes(api, env, "writer")
        before = _observe(api, env, ids)
        _deny(revocations, ["writer"])
        configuration["agents"]["joiner"] = {
            "token_env": _key("joiner"),
            "grants": {"platform": ["read"]},
        }
        _write(cfg, configuration)
        _reload(process, log, "team-memory.reload-refused")
        assert "team-memory.revocations-loaded" in log.read_text(encoding="utf-8")
        _denied(api, env, "writer")
        assert _observe(api, env, ids) == before
        # Recovery must retain the previous tombstone even if the roster was unchanged.
        _deny(revocations, [])
        _reload(process, log, "team-memory.revocations-refused")
        _denied(api, env, "reader")
        _deny(revocations, ["writer"])
        del configuration["agents"]["joiner"]
        _write(cfg, configuration)
        _reload(process, log, "team-memory.reloaded")
        assert _observe(api, env, ids) == before
    # Even a different credential on the same slug cannot make that identity live.
    env[_key("writer")] = secrets.token_urlsafe(32)
    env[_key("replacement")] = secrets.token_urlsafe(32)
    configuration["agents"]["replacement"] = {
        "token_env": _key("replacement"),
        "grants": {"platform": ["read"]},
    }
    _write(cfg, configuration)
    with (
        _serve(cfg, env, revocations=revocations) as (origin, process),
        httpx.Client(base_url=origin, trust_env=False) as api,
    ):
        _denied(api, env, "writer")
        assert _observe(api, env, ids) == before
        assert api.get(CATALOG, headers=_headers(env, "replacement")).status_code == 200
        for invalid in ('{"version":2,"revoked_agents":[]}', None):
            if invalid is None:
                revocations.unlink()
            else:
                revocations.write_text(invalid, encoding="utf-8")
            _reload(process, log, "team-memory.revocations-refused")
            _denied(api, env, "reader")
            _denied(api, env, "writer")
            _deny(revocations, ["writer"])
            _reload(process, log, "team-memory.reloaded")
            assert _observe(api, env, ids) == before
        assert all(value not in log.read_text(encoding="utf-8") for value in env.values())


@pytest.mark.parametrize(
    "payload",
    [
        None,
        '{"version":true,"revoked_agents":[]}',
        '{"version":1,"revoked_agents":["writer","writer"]}',
        '{"version":1,"revoked_agents":[],"extra":1}',
        '{"version":1,"revoked_agents":["INVALID"]}',
        '{"version":1,"revoked_agents":[],"revoked_agents":[]}',
    ],
)
def test_invalid_revocation_source_refuses_start_without_storage(
    tmp_path: Path, payload: str | None
) -> None:
    cfg, revocations = tmp_path / "team.json", _deny_file(tmp_path)
    _write(cfg, _baseline(tmp_path))
    if payload is not None:
        revocations.write_text(payload, encoding="utf-8")
        revocations.chmod(0o600)
    assert main(["--config", str(cfg), "--revocations", str(revocations)]) == 2
    assert not (tmp_path / "store").exists()


def test_revocation_file_rejects_links_and_nonregular_files(tmp_path: Path) -> None:
    cfg, path = tmp_path / "team.json", _deny_file(tmp_path)
    _write(cfg, _baseline(tmp_path))
    source = path.with_name("source.json")
    _deny(source, [])
    args = ["--config", str(cfg), "--revocations", str(path)]
    path.symlink_to(source)
    assert main(args) == 2
    path.unlink()
    os.link(source, path)
    assert main(args) == 2
    path.unlink()
    os.mkfifo(path, mode=0o600)
    assert main(args) == 2
    assert not (tmp_path / "store").exists()


def _legacy_dense_config(root: Path, env: dict[str, str]) -> dict:
    configuration = _baseline(root)
    configuration["agents"]["writer"]["grants"]["platform"] = ["write"]
    configuration["spaces"].extend(f"s{i:x}" for i in range(126))
    members = [f"a{i:x}" for i in range(253)]
    for member in members:
        env[_key(member)] = secrets.token_urlsafe(32)
        configuration["agents"][member] = {"token_env": _key(member)}
    members.append("reader")
    members.append("writer")
    members.append("other")
    grants = {space: ["read"] for space in configuration["spaces"]}
    configuration["teams"] = {
        f"t{i}": {"members": members.copy(), "grants": grants.copy()} for i in range(8)
    }
    return configuration


def test_legacy_dense_roster_keeps_original_grants_but_not_expanded_admission(
    tmp_path: Path,
) -> None:
    config, env = tmp_path / "team.json", _credentials()
    configuration = _legacy_dense_config(tmp_path, env)
    _write(config, configuration)
    # Pin the old file admission boundary, not only a smaller dense roster.
    config.write_bytes(config.read_bytes().ljust(65_535, b" "))
    assert config.stat().st_size == 65_535
    validated = read_config(config)
    grants = effective_grants(validated)
    assert len(grants) == 256
    assert all(len(permissions) == 128 for permissions in grants.values())
    assert grants["writer"]["platform"] == frozenset({"read", "write"})
    assert grants["reader"]["platform"] == frozenset({"read"})
    assert len(agents_of(validated, env)) == 256
    # The legacy marker cannot be supplied by JSON or retained across shape expansion.
    configuration["_legacy_admission"] = True
    _write(config, configuration)
    with pytest.raises(ValueError, match="Invalid team configuration"):
        read_config(config)
    del configuration["_legacy_admission"]
    configuration["spaces"].append("new-space")
    _write(config, configuration)
    with pytest.raises(ValueError, match="expansion budget"):
        read_config(config)
    validated.spaces.append("new-space")
    with pytest.raises(ValueError, match="expansion budget"):
        effective_grants(validated)
    configuration["spaces"].pop()
    _write(config, configuration)
    config.write_bytes(config.read_bytes().ljust(MAX_BODY + 1, b" "))
    with pytest.raises(ValueError, match="expansion budget"):
        read_config(config)
