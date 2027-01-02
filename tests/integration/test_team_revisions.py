"""Corrections and space discovery in team memory, through the authenticated HTTP surface."""

from __future__ import annotations

import asyncio
import json
import secrets
from collections.abc import AsyncIterator, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pytest

from morgan_brain.surfaces.team_memory import TeamMemory, build_team_app

NOTES = "/v1/spaces/platform"
OLD = "Checkout timeout is 5 seconds"
NEW = "Checkout timeout changed to 10 seconds"


def team(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    config = tmp_path / "team.json"
    grants = {
        "slack-agent": ("SLACK", {"platform": ["read", "write"]}),
        "local-agent": ("LOCAL", {"platform": ["read", "write"], "sales": ["read"]}),
        "outsider": ("OUT", {"sales": ["read", "write"]}),
    }
    config.write_text(
        json.dumps(
            {
                "version": 1,
                "data_dir": str(tmp_path / "teams"),
                "spaces": ["platform", "sales", "finance"],
                "agents": {
                    name: {"token_env": f"MORGAN_TEAM_KEY_{key}", "grants": spaces}
                    for name, (key, spaces) in grants.items()
                },
            }
        )
    )
    return config, {
        f"MORGAN_TEAM_KEY_{key}": secrets.token_urlsafe(32) for key, _ in grants.values()
    }


class Api:
    """The team service over HTTP, as one of the configured agents per call."""

    def __init__(self, http: httpx.AsyncClient, env: Mapping[str, str]) -> None:
        self.http, self._env = http, env

    def auth(self, name: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._env[f'MORGAN_TEAM_KEY_{name}']}"}

    async def remember(self, agent: str, body: dict[str, Any]) -> httpx.Response:
        return await self.http.post(NOTES + "/remember", json=body, headers=self.auth(agent))

    async def saved(self, agent: str, text: str, *revises: str) -> str:
        response = await self.remember(agent, {"text": text, "revises": list(revises)})
        assert response.status_code == 201, response.text
        return str(response.json()["memory_id"])

    async def recall(self, **extra: Any) -> list[dict[str, Any]]:
        response = await self.http.post(
            NOTES + "/recall",
            json={"query": "checkout timeout", **extra},
            headers=self.auth("LOCAL"),
        )
        assert response.status_code == 200, response.text
        memories: list[dict[str, Any]] = response.json()["memories"]
        return memories


@pytest.fixture
async def api(tmp_path: Path) -> AsyncIterator[Api]:
    path, env = team(tmp_path)
    app = build_team_app(TeamMemory.from_file(path, env))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://team") as http:
        yield Api(http, env)


async def test_a_correction_replaces_the_note_and_as_of_returns_the_old_one(api: Api) -> None:
    old = await api.saved("SLACK", OLD)
    between = datetime.now(UTC)
    await asyncio.sleep(0.01)
    await api.saved("SLACK", NEW, old)

    current = await api.recall()
    assert [(row["text"], row["revises"]) for row in current] == [(NEW, [old])]
    assert datetime.fromisoformat(current[0]["effective_at"]) > between

    before = await api.recall(as_of=between.isoformat())
    assert [row["text"] for row in before] == [OLD]


async def test_as_of_shows_the_recording_time_at_the_one_minute_boundary(api: Api) -> None:
    recorded = datetime(2026, 3, 1, 12, 1, tzinfo=UTC)
    with patch("morgan_brain.composition.datetime") as clock:
        clock.now.return_value = recorded
        saved = await api.remember("SLACK", {"text": OLD, "effective_at": "2026-03-01T12:00:00Z"})
    assert saved.status_code == 201

    (current,) = await api.recall()
    assert "recorded_at" not in current
    assert await api.recall(as_of=None) == [current]
    for cutoff in ("2026-03-01T12:00:30Z", recorded.isoformat()):
        assert await api.recall(as_of=cutoff) == [current | {"recorded_at": recorded.isoformat()}]


async def test_a_reviewed_older_note_holds_from_its_own_date(api: Api) -> None:
    march = {"text": OLD, "effective_at": "2026-03-01T09:00:00+03:00", "request_id": "import-1"}
    first = await api.remember("SLACK", march)
    assert first.status_code == 201
    assert (await api.remember("SLACK", march)).json() == first.json()
    moved = await api.remember("SLACK", march | {"effective_at": "2026-04-01T00:00:00Z"})
    assert (moved.status_code, moved.json()) == (409, {"error": "request_conflict"})

    (row,) = await api.recall(as_of="2026-03-02T00:00:00Z")
    assert row["effective_at"] == "2026-03-01T06:00:00+00:00"
    assert datetime.fromisoformat(row["recorded_at"]) > datetime(2026, 3, 2, tzinfo=UTC)
    assert await api.recall(as_of="2026-02-28T00:00:00Z") == []

    early = {"text": NEW, "revises": [row["memory_id"]], "effective_at": "2026-02-01T00:00:00Z"}
    refused = await api.remember("SLACK", early)
    assert (refused.status_code, refused.json()["reason"]) == (409, "revision_effective_time")


@pytest.mark.parametrize("value", ["2026-03-01T00:00:00", "2999-01-01T00:00:00Z", "March", ""])
async def test_an_effective_time_needs_a_zone_and_a_past(api: Api, value: str) -> None:
    refused = await api.remember("SLACK", {"text": OLD, "effective_at": value})
    assert (refused.status_code, refused.json()) == (400, {"error": "invalid_request"})


async def test_a_retried_correction_is_the_same_note(api: Api) -> None:
    old = await api.saved("SLACK", OLD)
    body = {"text": NEW, "revises": [old], "request_id": "thread-7"}
    first = await api.remember("SLACK", body)
    await asyncio.sleep(0.01)
    assert (await api.remember("SLACK", body)).json() == first.json()
    changed = await api.remember("SLACK", {**body, "revises": []})
    assert changed.status_code == 409
    assert changed.json() == {"error": "request_conflict"}
    assert [row["text"] for row in await api.recall()] == [NEW]


async def test_another_agent_of_the_space_can_correct_a_note(api: Api) -> None:
    await api.saved("LOCAL", NEW, await api.saved("SLACK", OLD))
    assert [(row["text"], row["agent"]) for row in await api.recall()] == [(NEW, "local-agent")]


async def test_rival_corrections_both_stay_until_one_names_both(api: Api) -> None:
    old = await api.saved("SLACK", OLD)
    rivals = [
        await api.saved("SLACK", NEW, old),
        await api.saved("LOCAL", "Checkout timeout is 20 seconds", old),
    ]
    assert {row["memory_id"] for row in await api.recall()} == set(rivals)
    agreed = "Checkout timeout is agreed at 15 seconds"
    await api.saved("LOCAL", agreed, *rivals)
    assert [row["text"] for row in await api.recall()] == [agreed]


async def test_a_conflict_is_visible_when_only_one_version_is_returned(api: Api) -> None:
    old = await api.saved("SLACK", OLD)
    rivals = [
        await api.saved("SLACK", NEW, old),
        await api.saved("LOCAL", "Zwanzig Sekunden", old),  # Shares no word with the query.
    ]
    (row,) = await api.recall(limit=1)
    assert row["memory_id"] == rivals[0]
    assert (row["revision_state"], row["eligible_leaf_count"]) == ("conflicted", 2)
    assert row["eligible_leaf_ids"] == sorted(rivals)

    await api.saved("LOCAL", "Checkout timeout is agreed at 15 seconds", *rivals)
    (row,) = await api.recall(limit=1)
    assert "revision_state" not in row


async def test_a_correction_names_only_notes_of_its_own_space(api: Api) -> None:
    elsewhere = await api.http.post(
        "/v1/spaces/sales/remember", json={"text": OLD}, headers=api.auth("OUT")
    )
    for parent in (elsewhere.json()["memory_id"], "absent"):
        refused = await api.remember("SLACK", {"text": NEW, "revises": [parent]})
        assert refused.status_code == 409
        assert refused.json()["reason"] == "revision_parent_unavailable"
    assert await api.recall() == []


@pytest.mark.parametrize("revises", [["a", "a"], [str(i) for i in range(9)], [""], "a"])
async def test_malformed_corrections_are_input_errors(api: Api, revises: Any) -> None:
    refused = await api.remember("SLACK", {"text": "x", "revises": revises})
    assert refused.status_code == 400


@pytest.mark.parametrize("as_of", ["2026-12-01T00:00:00", "yesterday", ""])
async def test_as_of_needs_a_time_with_a_zone(api: Api, as_of: str) -> None:
    response = await api.http.post(
        NOTES + "/recall", json={"query": "x", "as_of": as_of}, headers=api.auth("LOCAL")
    )
    assert response.status_code == 400


async def test_spaces_lists_only_the_callers_grants(api: Api) -> None:
    assert (await api.http.get("/v1/spaces")).status_code == 401
    listed = await api.http.get("/v1/spaces", headers=api.auth("LOCAL"))
    assert listed.status_code == 200
    assert listed.headers["cache-control"] == "no-store"
    assert listed.json() == {
        "agent": "local-agent",
        "spaces": [
            {"space": "platform", "permissions": ["read", "write"]},
            {"space": "sales", "permissions": ["read"]},
        ],
    }
