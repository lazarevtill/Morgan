"""Opt-in synthetic negative-control measurement, never a serving regression gate.

The legacy service intentionally has no record-withdrawal authority. This probe
reports observed gaps; it must not require future serving code to keep them.
Run explicitly via pytest from an installed checkout. No external data/provider.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

from morgan_brain.surfaces.team_memory import TeamMemory, build_team_app
from morgan_brain.surfaces.team_storage import TeamStorage
from morgan_brain.team_artifacts import TeamArtifact, publish_artifact
from morgan_brain.team_client import TeamMemoryClient, TeamMemoryRequestError
from morgan_brain.team_source_bound_journal import SourceBoundJournal
from morgan_brain.team_withdrawal_checkpoint import RetainedCheckpoint
from morgan_brain.team_withdrawal_journal import PrivateWithdrawalJournal
from morgan_brain.team_withdrawal_types import WithdrawalConflict, WithdrawalScope
from tests.integration.test_team_enterprise_config import (
    _baseline,
    _credentials,
    _headers,
    _key,
    _serve,
    _write,
)
from tests.integration.test_team_operator import Deployment


def _client(origin: str, env: dict[str, str], name: str) -> TeamMemoryClient:
    return TeamMemoryClient(origin, env[_key(name)])


def _artifact(client, text, request, *, sources=(), revises=()):
    return str(
        publish_artifact(
            client,
            "platform",
            TeamArtifact(
                kind="distill" if sources else "capture",
                title="Fixture",
                text=text,
                origin="synthetic",
                source_ids=list(sources),
            ),
            request_id=request,
            revises=list(revises),
        )["memory_id"]
    )


def _ids(response, key):
    return {row["memory_id"] for row in response[key]}


def _result_ids(call, key):
    try:
        return 200, _ids(call(), key)
    except TeamMemoryRequestError as exc:
        return exc.status, set()


def _observe_client(client, ids):
    exact_status, rows = _result_ids(
        lambda: client.evidence(
            "platform", [ids[k] for k in ("source", "derived", "control", "correction")]
        ),
        "records",
    )
    recall_status, current = _result_ids(
        lambda: client.recall("platform", "Harbor", limit=10), "memories"
    )
    history_status, historic = _result_ids(
        lambda: client.evidence("platform", [ids["source"]], as_of=ids["historical_cutoff"]),
        "records",
    )
    return {
        "exact_status": exact_status,
        "recall_status": recall_status,
        "history_status": history_status,
        "exact_selected": ids["source"] in rows,
        "exact_dependent": ids["derived"] in rows,
        "exact_correction": ids["correction"] in rows,
        "recall_selected": ids["source"] in current,
        "recall_dependent": ids["derived"] in current,
        "recall_correction": ids["correction"] in current,
        "historical_selected": ids["source"] in historic,
        "control_visible": ids["control"] in rows,
    }


def _observe(origin, env, ids):
    reader = _client(origin, env, "reader")
    writer = _client(origin, env, "writer")
    deny_status, _ = _result_ids(lambda: writer.evidence("other", [ids["foreign"]]), "records")
    foreign_status, foreign = _result_ids(
        lambda: reader.evidence("other", [ids["foreign"]]), "records"
    )
    return {
        "reader": _observe_client(reader, ids),
        "writer": _observe_client(writer, ids),
        "foreign_control_status": foreign_status,
        "foreign_control_visible": ids["foreign"] in foreign,
        "foreign_denial_status": deny_status,
    }


@dataclass(frozen=True)
class _Authority:
    coordinator: SourceBoundJournal
    journal: PrivateWithdrawalJournal
    checkpoint: RetainedCheckpoint
    scope: WithdrawalScope

    def require_pending(self, observed):
        with pytest.raises(WithdrawalConflict):
            self.checkpoint.verify(self.scope, observed=observed)

    def require_committed(self, preview, observed):
        _require(
            self.journal.verify_committed(preview.intent) == observed, "Journal proof differed"
        )

    def finish(self, preview, observed):
        self.require_committed(preview, observed)
        self.checkpoint.advance(preview.intent, observed=observed)
        self.checkpoint.acknowledge(preview.intent, observed=observed)
        _require(
            self.checkpoint.verify(self.scope, observed=observed) == observed.anchor,
            "Checkpoint proof differed",
        )


def _private_stack(root):
    storage = TeamStorage(root / "store")
    ledger = storage.ledger()
    scope = WithdrawalScope(deployment=ledger.deployment, space_id=ledger.spaces["platform"].id)
    journal = PrivateWithdrawalJournal.provision(root / "journal", scope)
    checkpoint = RetainedCheckpoint.provision(root / "checkpoint", scope.deployment)
    checkpoint.enroll(scope, initial=journal.observe())
    return _Authority(
        SourceBoundJournal(storage, "platform", scope, journal, checkpoint),
        journal,
        checkpoint,
        scope,
    )


def _require(condition, message):
    if not condition:
        raise RuntimeError(message)


def _operator(deployment, *args):
    status, result = deployment.operator(*args)
    _require(status == 0, "Synthetic operator command did not succeed")
    return result


@dataclass(frozen=True)
class _LegacyFixture:
    config: Path
    env: dict[str, str]
    deployment: Deployment
    ids: dict[str, str]
    backup: dict
    before: dict

    def observe(self):
        with _serve(self.config, self.env) as (origin, _):
            return _observe(origin, self.env, self.ids)

    def restore(self):
        return _operator(
            self.deployment,
            "restore",
            "platform",
            "--from",
            self.backup["copy"],
            "--into",
            str(self.deployment.copies),
        )


def _legacy_fixture(tmp_path: Path, capsys):
    cfg, env = tmp_path / "team.json", _credentials()
    configuration = _baseline(tmp_path)
    configuration["agents"]["writer"]["grants"] = {"platform": ["read", "write"]}
    configuration["agents"]["reader"]["grants"].update({"other": ["read", "write"]})
    _write(cfg, configuration)
    deployment = Deployment(tmp_path, capsys, env)
    ids = {}
    with _serve(cfg, env) as (origin, _):
        writer, reader = (_client(origin, env, name) for name in ("writer", "reader"))
        ids["source"] = _artifact(writer, "Harbor original", "original")
        ids["derived"] = _artifact(writer, "Harbor derivative", "derived", sources=[ids["source"]])
        ids["control"] = _artifact(writer, "Independent planning", "control")
        ids["foreign"] = str(
            reader.remember("other", "Foreign control", request_id="foreign")["memory_id"]
        )
        ids["historical_cutoff"] = datetime.now(UTC).isoformat()
    backup = _operator(deployment, "backup", "platform", "--into", str(deployment.copies))
    with _serve(cfg, env) as (origin, _):
        writer = _client(origin, env, "writer")
        ids["correction"] = _artifact(
            writer, "Harbor corrected", "correction", revises=[ids["source"]]
        )
        before = _observe(origin, env, ids)

    _require(
        before["foreign_denial_status"] == 403 and before["foreign_control_visible"],
        "Baseline foreign scope control failed",
    )
    for name in ("reader", "writer"):
        _require(
            before[name]["exact_selected"] and before[name]["control_visible"],
            "Baseline selected or unrelated control unavailable",
        )
    return _LegacyFixture(cfg, env, deployment, ids, backup, before)


async def _commit_legacy(authority, ids):
    preview = await authority.coordinator.preview(
        receipt_id="fixture-review", record_id=ids["source"]
    )
    _require(
        set(preview.source.closure.affected_ids)
        == {ids[k] for k in ("source", "derived", "correction")},
        "Unexpected fixture closure",
    )
    receipt = await authority.coordinator.prepare(preview)
    observed = await authority.coordinator.append(preview)
    _require(await authority.coordinator.prepare(preview) == receipt, "Prepared replay differed")
    return preview, observed


def test_measure_legacy_admission_gap(tmp_path: Path, capsys):
    fixture = _legacy_fixture(tmp_path, capsys)
    # The original service is stopped. Only disposable synthetic data and locally
    # separate directories are used here; physical independence is not proved.
    authority = _private_stack(tmp_path)
    preview, observed = asyncio.run(_commit_legacy(authority, fixture.ids))
    authority.require_pending(observed)
    # Deliberate negative control: do not operate in this unsupported state in
    # production. The service does not consume this private retained record.
    pending = fixture.observe()
    authority.finish(preview, observed)
    acknowledged = fixture.observe()
    restored = fixture.restore()
    _require(
        authority.checkpoint.verify(authority.scope, observed=authority.journal.observe())
        == observed.anchor,
        "Checkpoint changed after content restore",
    )
    restored_observation = fixture.observe()
    print(
        json.dumps(
            {
                "classification": "negative-control-not-admission",
                "before": fixture.before,
                "pending": pending,
                "acknowledged": acknowledged,
                "restored": restored_observation,
                "affected_count": len(preview.source.closure.affected_ids),
                "retained_generation": observed.anchor.generation,
                "restore_notes_before": restored["notes_before"],
                "restore_notes_after": restored["notes"],
            },
            sort_keys=True,
        )
    )


class _ResponsePause:
    def __init__(self, app):
        self.app = app
        self.reached = asyncio.Event()
        self.release = asyncio.Event()

    async def __call__(self, scope, receive, send):
        async def paused_send(message):
            if scope["path"].endswith("/evidence") and message["type"] == "http.response.start":
                self.reached.set()
                await self.release.wait()
            await send(message)

        await self.app(scope, receive, paused_send)


async def _pause_fixture(client, env, root):
    created = await client.post(
        "/v1/spaces/platform/remember",
        json={"text": "Synthetic pause"},
        headers=_headers(env, "writer"),
    )
    _require(created.status_code == 201, "Synthetic source creation failed")
    record = created.json()["memory_id"]
    authority = _private_stack(root)
    preview = await authority.coordinator.preview(receipt_id="pause-fixture", record_id=record)
    return record, authority, preview


@pytest.mark.asyncio
async def test_measure_response_start_boundary(tmp_path: Path):
    cfg, env = tmp_path / "team.json", _credentials()
    _write(cfg, _baseline(tmp_path))
    pause = _ResponsePause(build_team_app(TeamMemory.from_file(cfg, env)))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=pause),
        base_url="http://127.0.0.1",
        trust_env=False,
    ) as client:
        record, authority, preview = await _pause_fixture(client, env, tmp_path)
        task = asyncio.create_task(
            client.post(
                "/v1/spaces/platform/evidence",
                json={"ids": [record]},
                headers=_headers(env, "reader"),
            )
        )
        try:
            await asyncio.wait_for(pause.reached.wait(), timeout=5)
            # Intentionally unsupported overlap only in this disposable probe.
            # The legacy response already exists, but ASGI has not sent it.
            await authority.coordinator.prepare(preview)
            observation = await authority.coordinator.append(preview)
            authority.require_committed(preview, observation)
            authority.require_pending(observation)
        finally:
            pause.release.set()
            result = await asyncio.wait_for(task, timeout=5)
    returned = result.status_code == 200 and record in _ids(result.json(), "records")
    print(
        json.dumps(
            {
                "classification": "asgi-response-start-negative-control",
                "pending_committed_before_release": True,
                "response_status": result.status_code,
                "selected_returned": returned,
            },
            sort_keys=True,
        )
    )
