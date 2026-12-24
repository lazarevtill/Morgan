"""Synthetic enterprise-sized static roster and safe reloads through HTTP routes."""

from __future__ import annotations

import asyncio
import json
import os
import secrets
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter

import httpx

from morgan_brain.surfaces.team_config import (
    MAX_AGENTS,
    MAX_BODY,
    MAX_CONFIG_BYTES,
    MAX_SPACES,
    agents_of,
    effective_grants,
    read_config,
)
from morgan_brain.surfaces.team_memory import TeamMemory, build_team_app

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
    # 9,997 × 25 inherited grants plus the three direct ones, without making
    # every space visible.
    grants = {"platform": ["read"]} | {space: ["read"] for space in config["spaces"][2:26]}
    config["teams"] = {"cohort": {"members": members, "grants": grants}}
    return members


def _write(path: Path, configuration: dict) -> None:
    path.write_text(json.dumps(configuration), encoding="utf-8")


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
    cohort["grants"] = {space: ["read"] for space in configuration["spaces"][:61]}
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
            f"reload_ms={reload_ms:.1f} catalog_total_ms={elapsed:.1f}"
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


def test_repeated_grants_that_fitted_the_old_file_limit_are_still_accepted(tmp_path: Path) -> None:
    configuration = _baseline(tmp_path)
    agents = [f"a{index}" for index in range(256)]
    spaces = [f"s{index}" for index in range(128)]
    configuration["spaces"] = spaces
    configuration["agents"] = {
        name: {"token_env": f"MORGAN_TEAM_KEY_A{index}"} for index, name in enumerate(agents)
    }
    team = {"members": agents, "grants": {space: ["read"] for space in spaces}}
    configuration["teams"] = {f"t{index}": team for index in range(14)}
    cfg = tmp_path / "team.json"
    cfg.write_text(json.dumps(configuration, separators=(",", ":")), encoding="utf-8")
    assert cfg.stat().st_size <= MAX_BODY
    granted = effective_grants(read_config(cfg))
    assert sum(map(len, granted.values())) == 256 * 128


@contextmanager
def _serve(cfg: Path, env: dict[str, str]) -> Iterator[str]:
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
        yield origin
    finally:
        process.terminate()
        process.wait(timeout=10)


def test_cli_large_roster_restart_keeps_note(tmp_path: Path) -> None:
    cfg, env = tmp_path / "team.json", _credentials()
    configuration = _baseline(tmp_path)
    _expand(configuration, env)
    _write(cfg, configuration)
    started = perf_counter()
    with _serve(cfg, env) as origin, httpx.Client(base_url=origin, trust_env=False) as api:
        print(f"cli_start_ms={(perf_counter() - started) * 1000:.1f}")
        note = api.post(
            PLATFORM + "/remember", headers=_headers(env, "writer"), json={"text": "Stable marker"}
        )
        assert note.status_code == 201
        memory_id = note.json()["memory_id"]
    with _serve(cfg, env) as origin, httpx.Client(base_url=origin, trust_env=False) as api:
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
    for name, times in (("scan", scans), ("indexed", indexed)):
        p95 = quantiles(times, n=20)[-1]
        print(f"{name}_median_us={median(times):.2f} {name}_p95_us={p95:.2f}")
    print(f"config_bytes={cfg.stat().st_size}")
    assert service.principal(f"Bearer {secrets.token_urlsafe(32)}") is None
