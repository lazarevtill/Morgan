"""Authorized source discovery, before payload and independently of later reads."""

import json
from pathlib import Path

import httpx

from morgan_brain.surfaces.team_memory import TeamMemory, build_team_app
from tests.integration.test_team_handbook import configure, handbook, headers
from tests.integration.test_team_memory import auth, team

__all__ = ["handbook", "team"]


async def test_catalog_masks_ungranted_and_does_not_provision(team):
    cfg, env = team
    service = TeamMemory.from_file(cfg, env)
    app = build_team_app(service)
    before = sorted(str(path) for path in service.storage.root.rglob("*"))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://team"
    ) as api:
        route = "/v1/spaces/catalog"
        assert (await api.get(route)).status_code == 401
        response = await api.get(route, headers=auth(env, "LOCAL"))
        assert response.headers["cache-control"] == "no-store"
        assert response.json() == {
            "schema_version": "morgan.team-catalog.v1",
            "agent": "local-agent",
            "spaces": [{"space": "platform", "permissions": ["read"], "read_sources": ["notes"]}],
        }
        writer = await api.get(route, headers=auth(env, "SLACK"))
        assert writer.json()["spaces"] == [
            {"space": "platform", "permissions": ["write"], "read_sources": []}
        ]
        assert (await api.get("/v1/spaces", headers=auth(env, "SLACK"))).json()["spaces"] == [
            {"space": "platform", "permissions": ["write"]}
        ]
    assert sorted(str(path) for path in service.storage.root.rglob("*")) == before


async def test_catalog_reports_only_visible_handbook_and_reload_revokes(
    tmp_path: Path, handbook: tuple[Path, str]
):
    cfg, env = configure(tmp_path, handbook, "http://127.0.0.1:1/v1")
    app = build_team_app(TeamMemory.from_file(cfg, env))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://team"
    ) as api:
        route = "/v1/spaces/catalog"
        reader = await api.get(route, headers=headers(env, "R"))
        assert reader.json()["spaces"][0]["read_sources"] == ["notes", "handbook"]
        assert str(handbook[0]) not in reader.text and handbook[1] not in reader.text
        body = json.loads(cfg.read_text(encoding="utf-8"))
        body["agents"]["reader"]["grants"] = {"beta": ["read"]}
        cfg.write_text(json.dumps(body), encoding="utf-8")
        assert await app.state.reload(cfg, env)
        after = await api.get(route, headers=headers(env, "R"))
        assert after.json()["spaces"] == [
            {"space": "beta", "permissions": ["read"], "read_sources": ["notes"]}
        ]
        read = await api.post(
            "/v1/spaces/alpha/recall", headers=headers(env, "R"), json={"query": "marker"}
        )
        assert read.status_code == 403
