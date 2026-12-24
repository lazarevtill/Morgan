"""Bounded exact export through the real team HTTP service and disposable SQLite spaces."""

from __future__ import annotations

import copy
import json
import runpy
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest

from morgan_brain.team_artifacts import (
    Handoff,
    TeamArtifact,
    export_artifact_bundle,
    publish_artifact,
    resolve_artifact,
    verify_artifact_bundle,
)
from morgan_brain.team_client import TeamMemoryClient, TeamMemoryRequestError

DEMO = Path(__file__).resolve().parents[2] / "examples" / "team-memory" / "demo.py"


def _retain(bundle: dict[str, object]) -> dict[str, Any]:
    # Copy across a serialization boundary, not just the same Python object.
    return json.loads(json.dumps(bundle, ensure_ascii=False))


def _digest(value: object) -> str:
    return sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def _anchor(bundle: dict[str, Any]) -> str:
    bundle["observation_sha256"] = _digest(bundle["observation"])
    bundle["bundle_sha256"] = _digest({k: v for k, v in bundle.items() if k != "bundle_sha256"})
    return bundle["bundle_sha256"]


def test_handoff_portability_preserves_exact_originals_and_scope(tmp_path: Path) -> None:
    demo = runpy.run_path(str(DEMO))
    service, keys = demo["make_demo_service"](tmp_path)
    original = "  исходный текст\n東京 — unchanged\n"
    with demo["serve_demo"](service) as origin:
        writer = TeamMemoryClient(origin, keys["slack-demo"])
        reader = TeamMemoryClient(origin, keys["local-demo"])
        other = TeamMemoryClient(origin, keys["other-demo"])
        source = str(
            publish_artifact(
                writer,
                "platform",
                TeamArtifact(kind="capture", title="Original", text=original, origin="human claim"),
                request_id="original",
            )["memory_id"]
        )
        summary = str(
            publish_artifact(
                reader,
                "platform",
                TeamArtifact(
                    kind="distill",
                    title="Summary",
                    text="Summary",
                    origin="local",
                    source_ids=[source],
                ),
                request_id="summary",
            )["memory_id"]
        )
        handoff = str(
            publish_artifact(
                reader,
                "platform",
                TeamArtifact(
                    kind="handoff",
                    title="Handoff",
                    text="Review",
                    origin="local",
                    source_ids=[summary],
                    handoff=Handoff(
                        owner="next reviewer", status="proposed", acceptance=["Verify"]
                    ),
                ),
                request_id="handoff",
            )["memory_id"]
        )
        first = _retain(export_artifact_bundle(reader, "platform", handoff))
        anchor = str(first["bundle_sha256"])
        assert first["current_at_export"] is True
        assert first["execution_authorized"] is False
        assert (
            first["observation_sha256"]
            == resolve_artifact(reader, "platform", handoff)["observation_sha256"]
        )
        verify_artifact_bundle(first, expected_sha256=anchor)
        exact = reader.evidence("platform", [handoff, summary, source])
        assert first["observation"]["records"] == exact["records"]
        records = {row["memory_id"]: row for row in first["observation"]["records"]}
        assert TeamArtifact.decode(records[source]["text"]).text == original
        assert records[source]["agent"] == "slack-demo"
        assert first["observation"]["edges"] == {handoff: [summary], summary: [source], source: []}

        # Another space has an independent record; foreign IDs never substitute it.
        independent = str(
            publish_artifact(
                other,
                "other-team",
                TeamArtifact(kind="capture", title="Original", text="Independent", origin="other"),
                request_id="original",
            )["memory_id"]
        )
        assert independent != source
        with pytest.raises(TeamMemoryRequestError) as denied:
            export_artifact_bundle(other, "platform", handoff)
        assert denied.value.status == 403
        with pytest.raises(TeamMemoryRequestError) as direct_denied:
            other.evidence("platform", [handoff], portable_namespace=True)
        assert direct_denied.value.status == 403
        with pytest.raises(ValueError, match="not available"):
            export_artifact_bundle(other, "other-team", handoff)
        with pytest.raises(TeamMemoryRequestError):
            publish_artifact(
                other,
                "other-team",
                TeamArtifact(
                    kind="distill",
                    title="Foreign",
                    text="Invalid reference",
                    origin="other",
                    source_ids=[source],
                ),
                request_id="foreign",
            )

        # Revision withdraws currentness, keeps historical raw evidence and IDs.
        correction = str(
            publish_artifact(
                writer,
                "platform",
                TeamArtifact(
                    kind="capture", title="Correction", text="Withdraw original", origin="human"
                ),
                request_id="correction",
                revises=[source],
            )["memory_id"]
        )
        historical = _retain(export_artifact_bundle(reader, "platform", handoff))
        assert historical["current_at_export"] is False
        assert historical["bundle_sha256"] != anchor
        historical_rows = {r["memory_id"]: r for r in historical["observation"]["records"]}
        assert set(historical_rows) == {handoff, summary, source}
        assert historical_rows[source]["text"] == records[source]["text"]
        assert historical_rows[source]["revision_state"] == "inactive"
        assert correction in historical_rows[source]["eligible_leaf_ids"]
        verify_artifact_bundle(historical, expected_sha256=historical["bundle_sha256"])
        verify_artifact_bundle(first, expected_sha256=anchor)  # Integrity, not freshness.

    # Reload via fresh service using same disk and narrower grants. No file or data copy.
    cfg = tmp_path / "team.json"
    body = json.loads(cfg.read_text())
    body["agents"]["local-demo"]["grants"] = {"other-team": ["read"]}
    cfg.write_text(json.dumps(body))
    env = {body["agents"][agent]["token_env"]: key for agent, key in keys.items()}
    narrowed = type(service).from_file(cfg, env)
    with demo["serve_demo"](narrowed) as origin:
        reader = TeamMemoryClient(origin, keys["local-demo"])
        with pytest.raises(TeamMemoryRequestError) as revoked:
            export_artifact_bundle(reader, "platform", handoff)
        assert revoked.value.status == 403

    # A second party cannot mistake a changed payload for the previously anchored export.
    changed = copy.deepcopy(first)
    changed["observation"]["records"][-1]["text"] = "tampered"
    with pytest.raises(ValueError, match="digest mismatch"):
        verify_artifact_bundle(changed, expected_sha256=anchor)
    # Even with a new checksum, incomplete/mismatched graph is refused.
    broken = copy.deepcopy(first)
    broken["observation"]["records"].pop()
    _anchor(broken)
    with pytest.raises(ValueError, match=r"lineage|Incomplete"):
        verify_artifact_bundle(broken, expected_sha256=broken["bundle_sha256"])
    unsupported = copy.deepcopy(first)
    unsupported["version"] = "morgan.artifact-bundle.v1"
    with pytest.raises(ValueError, match="invalid artifact bundle"):
        verify_artifact_bundle(unsupported, expected_sha256=anchor)
    misleading = copy.deepcopy(first)
    misleading["current_at_export"] = False
    with pytest.raises(ValueError, match="Invalid bundle currentness"):
        verify_artifact_bundle(misleading, expected_sha256=_anchor(misleading))
    duplicate = copy.deepcopy(first)
    duplicate["observation"]["records"].append(duplicate["observation"]["records"][0])
    _anchor(duplicate)
    with pytest.raises(ValueError, match="Duplicate team evidence record"):
        verify_artifact_bundle(duplicate, expected_sha256=duplicate["bundle_sha256"])
    for invalid_record in (None, "not a record", {}, {"memory_id": 123}):
        invalid = copy.deepcopy(first)
        invalid["observation"]["records"].append(invalid_record)
        _anchor(invalid)
        with pytest.raises(ValueError, match="Invalid bundle record"):
            verify_artifact_bundle(invalid, expected_sha256=invalid["bundle_sha256"])
    for invalid_bundle in (None, [], "JSON has not been decoded"):
        with pytest.raises(TypeError, match="Invalid artifact bundle object"):
            verify_artifact_bundle(invalid_bundle, expected_sha256=anchor)


def test_namespaces_separate_same_local_identity_across_deployments(tmp_path: Path) -> None:
    demo = runpy.run_path(str(DEMO))
    observations = []
    identities = []
    for folder in ("a", "b"):
        directory = tmp_path / folder
        directory.mkdir()
        service, keys = demo["make_demo_service"](directory)
        with demo["serve_demo"](service) as origin:
            client = TeamMemoryClient(origin, keys["slack-demo"])
            with pytest.raises(TeamMemoryRequestError) as unbound:
                client.evidence("platform", ["not-an-existing-note"], portable_namespace=True)
            assert unbound.value.status == 503
            identity = str(
                publish_artifact(
                    client,
                    "platform",
                    TeamArtifact(kind="capture", title="Same", text="Same", origin="same"),
                    request_id="same",
                )["memory_id"]
            )
            identities.append(identity)
            legacy = client.evidence("platform", [identity])
            assert set(legacy) == {"space", "records", "missing_ids"}
            with pytest.raises(TeamMemoryRequestError) as historical_request:
                client.evidence(
                    "platform", [identity], as_of="2026-01-01T00:00:00Z", portable_namespace=True
                )
            assert historical_request.value.status == 400
            portable = _retain(export_artifact_bundle(client, "platform", identity))
            assert portable["observation"]["records"] == legacy["records"]
            assert portable["source"]["observed_at"].endswith("+00:00")
            verify_artifact_bundle(portable, expected_sha256=portable["bundle_sha256"])
            observations.append(portable)
    assert identities[0] == identities[1]
    assert observations[0]["source"]["namespace"] != observations[1]["source"]["namespace"]
    with pytest.raises(ValueError, match="digest mismatch"):
        verify_artifact_bundle(observations[1], expected_sha256=observations[0]["bundle_sha256"])
    unknown = copy.deepcopy(observations[0])
    unknown["source"]["extra"] = "unsupported"
    with pytest.raises(ValueError, match="namespace unavailable"):
        verify_artifact_bundle(unknown, expected_sha256=_anchor(unknown))
