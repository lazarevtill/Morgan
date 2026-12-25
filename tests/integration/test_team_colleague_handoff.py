"""Disposable colleague-to-colleague handoff through real SDK and stdio MCP."""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta
from hashlib import sha256
from pathlib import Path

from morgan_brain.team_artifacts import TeamArtifact, publish_artifact
from morgan_brain.team_client import TeamMemoryClient
from tests.integration.test_team_enterprise_config import (
    _baseline,
    _credentials,
    _key,
    _serve,
    _write,
)
from tests.integration.test_team_mcp import call, connected, refusal


async def test_colleague_handoff_scope_lineage_and_revision(tmp_path: Path) -> None:
    config, env = _baseline(tmp_path), _credentials()
    config["spaces"].append("private-a")
    config["agents"]["writer"]["grants"] = {
        "platform": ["read", "write"],
        "private-a": ["read", "write"],
    }
    config["agents"]["reader"]["grants"] = {"platform": ["read", "write"]}
    cfg = tmp_path / "team.json"
    _write(cfg, config)
    original = TeamArtifact(
        kind="capture",
        title="Orion rollout",
        text="Orion rollout approved for Thursday.",
        origin="synthetic decision",
    )
    corrected = original.model_copy(update={"text": "Orion rollout approved for Friday."})
    private_text = "Orion rollout private unrelated synthetic note."
    proposal = {
        "kind": "handoff",
        "title": "Review Orion",
        "text": "Check the approved date before proposing the next step.",
        "origin": "synthetic colleague B",
        "handoff": {
            "owner": "reviewer",
            "status": "proposed",
            "acceptance": ["Confirm current decision"],
        },
    }
    with _serve(cfg, env) as (origin, _):
        a = TeamMemoryClient(origin, env[_key("writer")])
        first = str(
            publish_artifact(a, "platform", original, request_id="orion-original")["memory_id"]
        )
        private = str(a.remember("private-a", private_text, request_id="private-a")["memory_id"])
        async with connected(origin, MORGAN_TEAM_TOKEN=env[_key("reader")]) as b:
            focused = await call(b, "recall", space="platform", query="Orion rollout")
            assert [row["memory_id"] for row in focused["memories"]] == [first]
            observed = await call(
                b, "evidence", space="platform", ids=[first], portable_namespace=True
            )
            old = observed["records"][0]
            assert old["agent"] == "writer" and old["revision_state"] == "active"
            assert old["memory_id"] == first
            assert old["text"].encode("utf-8") == original.encode().encode("utf-8")
            assert TeamArtifact.decode(old["text"]) == original
            assert sha256(old["text"].encode()).hexdigest() == old["content_sha256"]
            assert datetime.fromisoformat(observed["observed_at"]).utcoffset() == timedelta(0)
            sdk_observed = a.evidence("platform", [first], portable_namespace=True)
            assert re.fullmatch(r"[0-9a-f]{64}", observed["namespace"]) is not None
            assert observed["namespace"] == sdk_observed["namespace"]
            assert observed["records"] == sdk_observed["records"]
            foreign = await call(b, "evidence", space="platform", ids=[private, "nonexistent-id"])
            assert foreign["records"] == [] and foreign["missing_ids"] == [
                private,
                "nonexistent-id",
            ]
            denied = await refusal(
                b, "evidence", space="private-a", ids=[private], portable_namespace=True
            )
            assert "HTTP 403" in denied and private_text not in denied
            payload = {**proposal, "source_ids": [first]}
            successor = await call(
                b, "remember_artifact", space="platform", request_id="proposal", artifact=payload
            )
            assert successor["execution_authorized"] is False
            inspected = await call(
                b, "inspect_artifact", space="platform", memory_id=successor["memory_id"]
            )
            assert inspected["writer"] == "reader" and inspected["lineage"]["current"] is True
            assert inspected["lineage"]["edges"][successor["memory_id"]] == [first]
            assert inspected["artifact"] == TeamArtifact.model_validate(payload).model_dump(
                mode="json"
            )
            assert inspected["execution_authorized"] is False
            revision = str(
                publish_artifact(
                    a, "platform", corrected, request_id="correction", revises=[first]
                )["memory_id"]
            )
            fresh = await call(
                b, "evidence", space="platform", ids=[first, revision], portable_namespace=True
            )
            old_now, new_now = fresh["records"]
            assert fresh["namespace"] == observed["namespace"]
            assert datetime.fromisoformat(fresh["observed_at"]) >= datetime.fromisoformat(
                observed["observed_at"]
            )
            assert (
                old_now["revision_state"] == "inactive"
                and old_now["content_sha256"] == old["content_sha256"]
            )
            assert old_now["memory_id"] == first and old_now["text"] == old["text"]
            assert TeamArtifact.decode(old_now["text"]) == original
            assert (
                new_now["revision_state"] == "active"
                and TeamArtifact.decode(new_now["text"]) == corrected
            )
            historic = await call(
                b, "evidence", space="platform", ids=[first], as_of=observed["observed_at"]
            )
            assert historic["records"] == observed["records"]
            stale = await call(
                b, "inspect_artifact", space="platform", memory_id=successor["memory_id"]
            )
            assert stale["lineage"]["current"] is False
            assert stale["lineage"]["revision_status"][first] == "inactive"
            rejected = await refusal(
                b,
                "remember_artifact",
                space="platform",
                request_id="stale-proposal",
                artifact=payload,
            )
            assert "HTTP 409" in rejected
            # The refused request did not commit a receipt. A reviewed new source may use
            # the same request ID, and its persisted payload must match the corrected source.
            recovered_payload = {**proposal, "source_ids": [revision]}
            recovered = await call(
                b,
                "remember_artifact",
                space="platform",
                request_id="stale-proposal",
                artifact=recovered_payload,
            )
            assert recovered["memory_id"] != successor["memory_id"]
            reread = await call(
                b, "inspect_artifact", space="platform", memory_id=recovered["memory_id"]
            )
            assert reread["artifact"] == TeamArtifact.model_validate(recovered_payload).model_dump(
                mode="json"
            )
            assert reread["lineage"]["current"] is True and reread["execution_authorized"] is False
        async with connected(origin, MORGAN_TEAM_TOKEN=env[_key("other")]) as outsider:
            denied = await refusal(
                outsider, "evidence", space="platform", ids=[first], portable_namespace=True
            )
            assert "HTTP 403" in denied and observed["namespace"] not in denied
            assert original.text not in denied
    print(
        json.dumps(
            {
                "focused_hits": 1,
                "original_hash_verified": True,
                "namespace_and_cutoff_verified": True,
                "foreign_ids_missing": 2,
                "cross_space_denials": 2,
                "proposed_only": True,
                "record_preserved_after_correction": True,
                "old_observation_historic": True,
                "stale_lineage_refused": True,
                "corrected_retry_accepted": True,
            }
        )
    )
