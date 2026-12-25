"""Model-free team-memory acceptance scenarios using a fresh real HTTP service."""

from __future__ import annotations

import json
import secrets
from concurrent.futures import ThreadPoolExecutor
from math import ceil
from pathlib import Path
from statistics import median
from threading import Barrier
from time import perf_counter

import pytest

from morgan_brain.team_artifacts import TeamArtifact, publish_artifact, resolve_artifact
from morgan_brain.team_client import TeamMemoryClient, TeamMemoryRequestError
from tests.integration.test_team_enterprise_config import (
    _baseline,
    _credentials,
    _key,
    _serve,
    _write,
)


def _configured(tmp_path: Path) -> tuple[Path, dict[str, str], dict]:
    config, env = _baseline(tmp_path), _credentials()
    config["spaces"].append("shared-reference")
    config["agents"]["writer"]["grants"] = {"platform": ["read", "write"]}
    config["agents"]["reader"]["grants"] = {
        "platform": ["read"],
        "other": ["read"],
        "shared-reference": ["read"],
    }
    config["agents"]["other"]["grants"]["shared-reference"] = ["read", "write"]
    env[_key("contributor")] = secrets.token_urlsafe(32)
    config["agents"]["contributor"] = {
        "token_env": _key("contributor"),
        "grants": {"platform": ["read", "write"]},
    }
    cfg = tmp_path / "team.json"
    _write(cfg, config)
    return cfg, env, config


def _client(url: str, env: dict[str, str], name: str) -> TeamMemoryClient:
    return TeamMemoryClient(url, env[_key(name)])


def _remember(client: TeamMemoryClient, space: str, text: str, request: str, **kwargs) -> str:
    return str(client.remember(space, text, request_id=request, **kwargs)["memory_id"])


def _recall_id(client: TeamMemoryClient, space: str, query: str, expected: str) -> None:
    result = client.recall(space, query, limit=5)
    assert result["space"] == space
    assert [row["memory_id"] for row in result["memories"]] == [expected]
    exact = client.evidence(space, [expected])
    assert exact["space"] == space
    assert exact["missing_ids"] == []
    assert exact["records"][0]["revision_state"] == "active"
    assert exact["records"][0]["memory_id"] == expected


def test_explicit_context_switch_and_restart_preserve_selected_revision(tmp_path: Path) -> None:
    cfg, env, _ = _configured(tmp_path)
    with _serve(cfg, env) as (url, _):
        writer, reader, other = (_client(url, env, name) for name in ("writer", "reader", "other"))
        old_a = _remember(writer, "platform", "Rollout checklist: Tuesday step", "prior")
        a = _remember(
            writer, "platform", "Rollout checklist: Wednesday step", "new", revises=[old_a]
        )
        b = _remember(other, "other", "Rollout checklist: Friday step", "new")
        shared = _remember(other, "shared-reference", "Rollout checklist: common policy", "policy")
        assert len({old_a, a, b, shared}) == 4
        for space, expected in (("platform", a), ("other", b), ("platform", a)):
            _recall_id(reader, space, "rollout checklist", expected)
        _recall_id(reader, "shared-reference", "rollout checklist", shared)
        with pytest.raises(TeamMemoryRequestError) as refused:
            reader.remember("shared-reference", "Unauthorised fixture change")
        assert refused.value.status == 403
        # A caller must name a space. Being entitled to multiple spaces is not
        # an instruction to combine them or to select the intended one.
        with pytest.raises(ValueError, match="Invalid team memory space"):
            reader.recall("", "rollout checklist")
        assert reader.recall("platform", "unique nonexistent expression")["memories"] == []
        assert reader.evidence("platform", [old_a])["records"][0]["revision_state"] == "inactive"

    # A genuinely new server process and client, without the first client's state.
    with _serve(cfg, env) as (url, _):
        reader = _client(url, env, "reader")
        for space, expected in (("platform", a), ("other", b), ("platform", a)):
            _recall_id(reader, space, "rollout checklist", expected)
        _recall_id(reader, "shared-reference", "rollout checklist", shared)


def _capture(client: TeamMemoryClient, text: str, request: str, **kwargs) -> str:
    return str(
        publish_artifact(
            client,
            "platform",
            TeamArtifact(kind="capture", title="Evidence", text=text, origin="synthetic record"),
            request_id=request,
            **kwargs,
        )["memory_id"]
    )


def _derive(client: TeamMemoryClient, text: str, sources: list[str], request: str) -> str:
    return str(
        publish_artifact(
            client,
            "platform",
            TeamArtifact(
                kind="distill",
                title="Summary",
                text=text,
                origin="synthetic record",
                source_ids=sources,
            ),
            request_id=request,
        )["memory_id"]
    )


def _assert_lineage(
    reader: TeamMemoryClient, artifact: str, roots: set[str], current: bool
) -> dict:
    resolved = resolve_artifact(reader, "platform", artifact)
    lineage = resolved["lineage"]
    assert lineage["complete"] is True
    assert lineage["current"] is current
    assert {identity for identity, parents in lineage["edges"].items() if not parents} == roots
    # Roots communicate the declared derivation structure only, not verified
    # independence, truth or authority to act.
    assert resolved["untrusted"] is True
    assert resolved["execution_authorized"] is False
    return lineage


def test_repeated_derivations_preserve_roots_and_correction_after_restart(tmp_path: Path) -> None:
    cfg, env, _ = _configured(tmp_path)
    with _serve(cfg, env) as (url, _):
        writer, reader, contributor = (
            _client(url, env, name) for name in ("writer", "reader", "contributor")
        )
        old = _capture(writer, "Rollout checklist records A", "original")
        # Same content is not proof of the same origin. Distinct record IDs survive.
        second = _capture(contributor, "Rollout checklist records A", "independent-record")
        summaries = [
            _derive(writer, "Checklist records A", [old], f"summary-{i}") for i in range(3)
        ]
        combined = _derive(writer, "Review both source records", [*summaries, second], "combined")
        lineage = _assert_lineage(reader, combined, {old, second}, True)
        assert all(lineage["edges"][summary] == [old] for summary in summaries)
        assert len(lineage["revision_status"]) == 6
        correction = _capture(writer, "Rollout checklist records B", "correction", revises=[old])
        lineage = _assert_lineage(reader, combined, {old, second}, False)
        # The summary itself still exists. Its own active revision is insufficient.
        resolved = resolve_artifact(reader, "platform", combined)
        assert resolved["direct_evidence_current"] is True
        assert resolved["lineage"]["current"] is False
        assert lineage["revision_status"][old] == "inactive"
        assert lineage["revision_status"][second] == "active"

    with _serve(cfg, env) as (url, _):
        reader = _client(url, env, "reader")
        after = _assert_lineage(reader, combined, {old, second}, False)
        assert after == lineage
        evidence = reader.evidence("platform", [old, second, correction])
        assert [row["revision_state"] for row in evidence["records"]] == [
            "inactive",
            "active",
            "active",
        ]


def _write_batch(
    url: str, env: dict[str, str], worker: int, barrier: Barrier, items: int
) -> list[tuple[str, str, float]]:
    client = _client(url, env, f"batch{worker}")
    barrier.wait(timeout=10)
    result = []
    for index in range(items):
        marker = f"fixturework{worker}item{index}"
        started = perf_counter()
        first = _remember(client, "platform", marker, f"delivery-{index}")
        elapsed = (perf_counter() - started) * 1000
        assert _remember(client, "platform", marker, f"delivery-{index}") == first
        result.append((first, marker, elapsed))
    return result


@pytest.mark.parametrize(("workers", "items"), [(8, 8), (32, 4)])
def test_concurrent_writers_replay_and_reopen_keep_every_record(
    tmp_path: Path, workers: int, items: int
) -> None:
    cfg, env, config = _configured(tmp_path)
    for worker in range(workers):
        name = f"batch{worker}"
        env[_key(name)] = secrets.token_urlsafe(32)
        config["agents"][name] = {"token_env": _key(name), "grants": {"platform": ["write"]}}
    _write(cfg, config)
    with _serve(cfg, env) as (url, _):
        barrier = Barrier(workers)
        started = perf_counter()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            jobs = [
                pool.submit(_write_batch, url, env, index, barrier, items)
                for index in range(workers)
            ]
            records = [record for job in jobs for record in job.result(timeout=90)]
        elapsed = (perf_counter() - started) * 1000
    assert len(records) == len({record[0] for record in records}) == workers * items
    with _serve(cfg, env) as (url, _):
        reader = _client(url, env, "reader")
        for offset in range(0, len(records), 32):
            chunk = records[offset : offset + 32]
            response = reader.evidence("platform", [record[0] for record in chunk])
            assert response["missing_ids"] == []
            assert {row["memory_id"]: row["text"] for row in response["records"]} == {
                identity: marker for identity, marker, _ in chunk
            }
        for identity, marker, _ in records:
            _recall_id(reader, "platform", marker, identity)
    times = sorted(record[2] for record in records)
    print(
        json.dumps(
            {
                "fixture": "Concurrent writers, one retry per record",
                "writers": workers,
                "items_per_writer": items,
                "unique_records": len(records),
                "replayed_deliveries": len(records),
                "exact_and_recall_after_restart": len(records),
                "batch_wall_ms_including_retries": round(elapsed, 1),
                "first_write_p50_ms": round(median(times), 1),
                "first_write_p95_ms": round(times[ceil(0.95 * len(times)) - 1], 1),
            }
        )
    )


def _rival_correction(
    url: str, env: dict[str, str], parent: str, name: str, text: str, gate: Barrier
) -> str:
    client = _client(url, env, name)
    gate.wait(timeout=10)
    return _remember(client, "platform", text, "rival-v1", revises=[parent])


def test_overlapping_corrections_remain_conflicted_until_reviewed(tmp_path: Path) -> None:
    cfg, env, _ = _configured(tmp_path)
    with _serve(cfg, env) as (url, _):
        writer = _client(url, env, "writer")
        parent = _remember(writer, "platform", "Release plan uses Tuesday", "initial")
        gate = Barrier(2)
        with ThreadPoolExecutor(max_workers=2) as pool:
            a = pool.submit(
                _rival_correction, url, env, parent, "writer", "Release plan uses Wednesday", gate
            )
            b = pool.submit(
                _rival_correction, url, env, parent, "contributor", "Release plan uses Friday", gate
            )
            rivals = [a.result(timeout=20), b.result(timeout=20)]
        assert len(set(rivals)) == 2
    with _serve(cfg, env) as (url, _):
        writer, reader = (_client(url, env, name) for name in ("writer", "reader"))
        result = reader.recall("platform", "release plan", limit=1)
        assert result["space"] == "platform"
        (candidate,) = result["memories"]
        assert candidate["memory_id"] in rivals
        assert candidate["revision_state"] == "conflicted"
        assert candidate["eligible_leaf_ids"] == sorted(rivals)
        assert candidate["eligible_leaf_count"] == 2
        # A human-reviewed reconciliation is represented here as a deterministic
        # fixture. The store must never silently choose a winner.
        agreed = _remember(
            writer, "platform", "Release plan reviewed for Thursday", "reviewed", revises=rivals
        )
        _recall_id(reader, "platform", "release plan", agreed)
        history = reader.evidence("platform", [parent, *rivals, agreed])
        assert [row["revision_state"] for row in history["records"]] == [
            "inactive",
            "inactive",
            "inactive",
            "active",
        ]
