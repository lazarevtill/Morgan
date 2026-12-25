"""Synthetic authenticated exact-only app: no ordinary serving or write route."""

from __future__ import annotations

import json
import os
import secrets
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

from morgan_brain.memory import snapshot
from morgan_brain.surfaces.team_memory import TeamMemory, build_team_app
from morgan_brain.surfaces.team_private_exact import ExactBinding, build_private_exact_app
from morgan_brain.team_artifacts import TeamArtifact
from morgan_brain.team_withdrawal import (
    WithdrawalAuthority,
    WithdrawalConflict,
    WithdrawalDecision,
    WithdrawalScope,
    genesis,
)
from tests.integration.test_team_memory import auth

pytestmark = pytest.mark.skipif(os.name != "posix", reason="private POSIX team deployment")


@pytest.fixture
def deployment_config(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    cfg = tmp_path / "team.json"
    cfg.write_text(
        json.dumps(
            {
                "version": 1,
                "data_dir": str(tmp_path / "teams"),
                "spaces": ["platform", "other"],
                "agents": {
                    "writer": {
                        "token_env": "MORGAN_TEAM_KEY_SLACK",
                        "grants": {"platform": ["read", "write"]},
                    },
                    "reader": {
                        "token_env": "MORGAN_TEAM_KEY_LOCAL",
                        "grants": {"platform": ["read"]},
                    },
                    "other": {
                        "token_env": "MORGAN_TEAM_KEY_OTHER",
                        "grants": {"other": ["read", "write"]},
                    },
                },
            }
        )
    )
    return cfg, {
        f"MORGAN_TEAM_KEY_{name}": secrets.token_urlsafe(32) for name in ("SLACK", "LOCAL", "OTHER")
    }


async def test_private_exact_app_auth_scope_restore_and_stale_anchor(
    deployment_config: tuple[Path, dict[str, str]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, env = deployment_config
    service = TeamMemory.from_file(cfg, env)
    platform = "/v1/spaces/platform"
    other = "/v1/spaces/other"
    legacy = build_team_app(service)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=legacy), base_url="http://team"
    ) as api:

        async def remember(space: str, text: str, caller: str, **kwargs) -> str:
            reply = await api.post(
                space + "/remember", json={"text": text, **kwargs}, headers=auth(env, caller)
            )
            assert reply.status_code == 201, reply.text
            return reply.json()["memory_id"]

        source = await remember(
            platform, "Sensitive synthetic original", "SLACK", request_id="source"
        )
        derived = await remember(
            platform,
            TeamArtifact(
                kind="distill",
                title="Derived",
                text="Sensitive synthetic derivative",
                origin="fixture",
                source_ids=[source],
            ).encode(),
            "SLACK",
            request_id="derived",
            structured_artifact=True,
        )
        allowed = await remember(
            platform, "Unrelated synthetic note", "SLACK", request_id="allowed"
        )
        other_id = await remember(other, "Other synthetic space", "OTHER", request_id="other")
        read = await api.post(
            platform + "/evidence", json={"ids": [allowed]}, headers=auth(env, "LOCAL")
        )
        expected_allowed = read.json()
        prior = await api.post(
            platform + "/evidence", json={"ids": [source]}, headers=auth(env, "LOCAL")
        )
        as_of = prior.json()["records"][0]["effective_at"]

    # This database snapshot predates any later source state, but is *not* the authority.
    copies = tmp_path / "copies"
    copies.mkdir(mode=0o700)

    def clock() -> datetime:
        return datetime(2026, 12, 24, tzinfo=UTC)

    content_path = service.storage.path("platform")
    taken = snapshot.take(str(content_path), into=copies, reason="fixture", clock=clock)

    ledger = service.storage.ledger()
    private = tmp_path / "authority"
    private.mkdir(mode=0o700)
    initial = {}
    bindings = {}
    for space in ("platform", "other"):
        start = genesis(
            WithdrawalScope(deployment=ledger.deployment, space_id=ledger.spaces[space].id)
        )
        path = private / f"{space}.db"
        authority = WithdrawalAuthority.enroll(path, initial=start)
        initial[space] = ExactBinding(path, start)
        try:
            anchor = (
                authority.append(
                    WithdrawalDecision(
                        scope=start.scope,
                        receipt_id="withdraw-source",
                        record_id=source,
                        preview_sha256="c" * 64,
                    ),
                    expected=start,
                ).next_anchor
                if space == "platform"
                else start
            )
            bindings[space] = ExactBinding(path, anchor)
        finally:
            authority.close()

    with pytest.raises(WithdrawalConflict, match="every space"):
        build_private_exact_app(service, bindings={"platform": bindings["platform"]})

    with pytest.raises(WithdrawalConflict, match="outside the content directory"):
        build_private_exact_app(
            service,
            bindings={
                "platform": ExactBinding(content_path, bindings["platform"].expected),
                "other": bindings["other"],
            },
        )

    async def forbid(*args: object, **kwargs: object) -> None:
        raise AssertionError("Unsupported serving path must not execute")

    monkeypatch.setattr(TeamMemory, "remember", forbid)
    monkeypatch.setattr(TeamMemory, "recall", forbid)
    monkeypatch.setattr(TeamMemory, "evidence", forbid)
    app = build_private_exact_app(service, bindings=bindings)

    async def exercise() -> None:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://team"
        ) as api:
            for route in ("/remember", "/recall", "/decisions"):
                assert (
                    await api.post(platform + route, json={}, headers=auth(env, "SLACK"))
                ).status_code == 404
            assert (
                await api.post(platform + "/evidence", json={"ids": [allowed]})
            ).status_code == 401
            assert (
                await api.post(
                    platform + "/evidence", json={"ids": [allowed]}, headers=auth(env, "OTHER")
                )
            ).status_code == 403
            assert (
                await api.post(
                    other + "/evidence", json={"ids": [other_id]}, headers=auth(env, "LOCAL")
                )
            ).status_code == 403

            for ids in ([source], [derived], [allowed, source], ["missing"], [other_id]):
                for at in ({}, {"as_of": as_of}):
                    denied = await api.post(
                        platform + "/evidence", json={"ids": ids, **at}, headers=auth(env, "LOCAL")
                    )
                    assert denied.status_code == 503
                    assert denied.json() == {"error": "exact_evidence_unavailable"}
            read = await api.post(
                platform + "/evidence", json={"ids": [allowed]}, headers=auth(env, "LOCAL")
            )
            assert read.status_code == 200
            assert read.json() == expected_allowed
            separately = await api.post(
                other + "/evidence", json={"ids": [other_id]}, headers=auth(env, "OTHER")
            )
            assert separately.status_code == 200

    await exercise()
    # Quiescent offline restore, no authority copied/reset. The same denied IDs stay denied.
    mask = os.umask(0o077)
    try:
        snapshot.restore(str(content_path), source=taken.path, into=copies, clock=clock)
    finally:
        os.umask(mask)
    await exercise()

    stale = build_private_exact_app(service, bindings=initial)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=stale), base_url="http://team"
    ) as api:
        assert (
            await api.post(
                platform + "/evidence", json={"ids": [allowed]}, headers=auth(env, "LOCAL")
            )
        ).status_code == 503

    bindings["platform"].authority_path.unlink()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://team"
    ) as api:
        assert (
            await api.post(
                platform + "/evidence", json={"ids": [allowed]}, headers=auth(env, "LOCAL")
            )
        ).status_code == 503
        assert (
            await api.post(
                other + "/evidence", json={"ids": [other_id]}, headers=auth(env, "OTHER")
            )
        ).status_code == 200
