"""Named teams, and the offline check that shows who may read what before anything starts."""

from __future__ import annotations

import json
import secrets
from pathlib import Path
from typing import Any

import pytest
from starlette.testclient import TestClient

from morgan_brain.surfaces.team_memory import TeamMemory, build_team_app, main

KEYS = {f"MORGAN_TEAM_KEY_{name}": secrets.token_urlsafe(32) for name in ("SLACK", "LOCAL", "BOT")}


@pytest.fixture
def body(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    for name, value in KEYS.items():
        monkeypatch.setenv(name, value)
    return {
        "version": 1,
        "data_dir": str(tmp_path / "data"),
        "spaces": ["platform", "sales"],
        "agents": {
            "slack": {"token_env": "MORGAN_TEAM_KEY_SLACK"},
            "local": {"token_env": "MORGAN_TEAM_KEY_LOCAL", "grants": {"sales": ["read"]}},
            "bot": {"token_env": "MORGAN_TEAM_KEY_BOT", "grants": {"sales": ["read", "write"]}},
        },
        "teams": {
            "engineers": {
                "members": ["slack", "local"],
                "grants": {"platform": ["read", "write"], "sales": ["write"]},
            }
        },
    }


@pytest.fixture
def check(tmp_path: Path, body: dict[str, Any], capsys: pytest.CaptureFixture[str]) -> Any:
    def run(*extra: str, routes: dict[str, str] | None = None) -> tuple[int, Any]:
        config = tmp_path / "team.json"
        config.write_text(json.dumps(body), encoding="utf-8")
        if routes is not None:
            path = tmp_path / "routes.json"
            channels = {c: {"space": s, "allowed_users": ["U1"]} for c, s in routes.items()}
            path.write_text(
                json.dumps({"version": 1, "workspace_id": "T1", "channels": channels}),
                encoding="utf-8",
            )
            extra = ("--slack-routes", str(path), *extra)
        code = main(["--config", str(config), "check", *extra])
        out = capsys.readouterr().out
        assert not any(value in out for value in KEYS.values())
        return code, json.loads(out)

    return run


def test_a_member_has_its_own_grants_and_those_of_its_team(
    tmp_path: Path, body: dict[str, Any]
) -> None:
    config = tmp_path / "team.json"
    config.write_text(json.dumps(body), encoding="utf-8")
    with TestClient(build_team_app(TeamMemory.from_file(config, KEYS))) as http:

        def spaces(name: str) -> Any:
            token = KEYS[f"MORGAN_TEAM_KEY_{name}"]
            reply = http.get("/v1/spaces", headers={"Authorization": f"Bearer {token}"})
            return {row["space"]: row["permissions"] for row in reply.json()["spaces"]}

        assert spaces("LOCAL") == {"platform": ["read", "write"], "sales": ["read", "write"]}
        assert spaces("SLACK") == {"platform": ["read", "write"], "sales": ["write"]}
        assert spaces("BOT") == {"sales": ["read", "write"]}


@pytest.mark.parametrize(
    "team",
    [
        {"members": ["nobody"], "grants": {"platform": ["read"]}},
        {"members": ["slack", "slack"], "grants": {"platform": ["read"]}},
        {"members": [], "grants": {"platform": ["read"]}},
        {"members": ["slack"], "grants": {"unknown": ["read"]}},
        {"members": ["slack"], "grants": {}},
        {"members": ["local"], "grants": {"platform": ["read"]}},  # Leaves slack without any.
    ],
)
def test_a_wrong_team_fails_the_configuration(
    tmp_path: Path, body: dict[str, Any], team: dict[str, Any]
) -> None:
    body["teams"] = {"engineers": team}
    config = tmp_path / "team.json"
    config.write_text(json.dumps(body), encoding="utf-8")
    with pytest.raises(ValueError):
        TeamMemory.from_file(config, KEYS)
    assert not (tmp_path / "data").exists()


def test_check_prints_who_reads_each_space_and_channel(tmp_path: Path, check: Any) -> None:
    code, report = check("--slack-agent", "slack", routes={"C1": "platform", "C2": "sales"})
    assert (code, report["ok"], report["problems"]) == (0, True, [])
    assert report["agents"]["slack"] == {"platform": ["read", "write"], "sales": ["write"]}
    assert report["spaces"]["sales"] == {
        "state": "new",
        "read": ["bot", "local"],
        "write": ["bot", "local", "slack"],
    }
    assert report["channels"]["T1/C2"] == {
        "space": "sales",
        "slack_users": ["U1"],
        "agents_that_read": ["bot", "local"],
        "slack_agent_may": ["write"],
    }
    assert not (tmp_path / "data").exists()  # Nothing was started.


def test_check_names_every_problem_at_once(
    body: dict[str, Any], check: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("MORGAN_TEAM_KEY_BOT")
    body["handbooks"] = {"platform": []}
    code, report = check("--slack-agent", "bot", routes={"C1": "platform", "C2": "finance"})
    assert (code, report["ok"]) == (1, False)
    said = "\n".join(report["problems"])
    for part in (
        "credentials: Each agent needs",
        "handbooks: ",
        "channel C2: space finance is not configured",
        "channel C1: bot has no grant",
    ):
        assert part in said


def test_check_finds_a_missing_database_and_a_changed_model(
    tmp_path: Path, body: dict[str, Any], check: Any
) -> None:
    check()  # Writes the configuration file.
    with TestClient(build_team_app(TeamMemory.from_file(tmp_path / "team.json", KEYS))) as http:
        for space in ("platform", "sales"):
            token = KEYS["MORGAN_TEAM_KEY_LOCAL"]
            assert (
                http.post(
                    f"/v1/spaces/{space}/remember",
                    json={"text": "Orion"},
                    headers={"Authorization": f"Bearer {token}"},
                ).status_code
                == 201
            )
    assert check()[1]["spaces"]["platform"]["state"] == "ready"
    (tmp_path / "data/sales/morgan.db").unlink()
    body["note_embedding"] = {"endpoint": "http://127.0.0.1:9/v1", "model": "m", "dimension": 8}
    code, report = check()
    assert (code, report["spaces"]["platform"]["state"]) == (1, "refused")
    assert report["problems"] == [
        "space platform: The space holds vectors of another embedding backend",
        "space sales: The recorded database of the space is missing",
    ]


def test_check_reports_an_unreadable_configuration(tmp_path: Path, check: Any) -> None:
    config = tmp_path / "missing.json"
    assert main(["--config", str(config), "check"]) == 1


def test_check_reports_effective_grants_with_operator_revocations(
    tmp_path: Path, body: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = tmp_path / "team.json"
    cfg.write_text(json.dumps(body), encoding="utf-8")
    private = tmp_path / "operator"
    private.mkdir(mode=0o700)
    deny = private / "deny.json"
    deny.write_text('{"version":1,"revoked_agents":["bot","retired"]}', encoding="utf-8")
    deny.chmod(0o600)
    args = ["--config", str(cfg), "--revocations", str(deny), "check"]
    assert main(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert "bot" not in report["agents"]
    assert "bot" not in report["spaces"]["sales"]["read"]
    assert not (tmp_path / "data").exists()
    deny.chmod(0o644)
    assert main(args) == 1
    report = json.loads(capsys.readouterr().out)
    assert not report["ok"] and not report["agents"]
    assert not (tmp_path / "data").exists()
