"""Cross-feature acceptance: current identity revocation and selective context preview."""

from __future__ import annotations

import json
from functools import partial
from pathlib import Path
from typing import Any

import pytest

from morgan_brain.team_artifacts import TeamArtifact, publish_artifact
from morgan_brain.team_client import TeamMemoryClient, TeamMemoryRequestError
from morgan_brain.team_context import preview_artifact_context, verify_context_preview
from tests.integration.test_team_enterprise_config import (
    _baseline,
    _credentials,
    _deny,
    _deny_file,
    _key,
    _reload,
    _serve,
    _write,
)


def _json_copy(value: dict[str, object]) -> dict[str, Any]:
    return json.loads(json.dumps(value, ensure_ascii=False))


def test_selective_preview_respects_live_revocation_across_invalid_roster_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, env, revocations = tmp_path / "team.json", _credentials(), _deny_file(tmp_path)
    configuration = _baseline(tmp_path)
    configuration["agents"]["writer"]["grants"]["platform"] = ["read", "write"]
    _write(cfg, configuration)
    _deny(revocations, [])
    log = cfg.parent / "server.log"
    original_text = "  Точный источник 東京\n"
    withheld_text = "Synthetic withheld source"
    with _serve(cfg, env, revocations=revocations) as (origin, process):
        writer = TeamMemoryClient(origin, env[_key("writer")])
        reader = TeamMemoryClient(origin, env[_key("reader")])
        other = TeamMemoryClient(origin, env[_key("other")])

        # Keep the notes active across backward clock steps while all reads stay live.
        effective_at = "2020-01-01T00:00:00+00:00"
        monkeypatch.setattr(writer, "remember", partial(writer.remember, effective_at=effective_at))

        def capture(text: str, identity: str) -> str:
            return str(
                publish_artifact(
                    writer,
                    "platform",
                    TeamArtifact(kind="capture", title="source", text=text, origin="fixture"),
                    request_id=identity,
                )["memory_id"]
            )

        original = capture(original_text, "original")
        withheld = capture(withheld_text, "withheld")
        root = str(
            publish_artifact(
                writer,
                "platform",
                TeamArtifact(
                    kind="distill",
                    title="derived",
                    text="Root summary",
                    origin="fixture",
                    source_ids=[original, withheld],
                ),
                request_id="root",
            )["memory_id"]
        )
        old_roster = _json_copy(preview_artifact_context(reader, "platform", root))
        assert len(old_roster["included"]) == 1
        assert withheld_text not in json.dumps(old_roster)
        original_rows = writer.evidence("platform", [root, original, withheld])
        records = original_rows["records"]
        assert original_rows["missing_ids"] == []
        assert isinstance(records, list)
        assert [row["memory_id"] for row in records] == [root, original, withheld]
        for row in records:
            assert row["effective_at"] == effective_at
            assert row["revision_state"] == "active"
            assert row["eligible_leaf_ids"] == [row["memory_id"]]
            assert row["eligible_leaf_count"] == 1

        # Move the same legacy reader to inherited grants; previously stored IDs and source
        # namespace must not change when the static roster changes shape.
        configuration["agents"]["reader"]["grants"] = {}
        configuration["teams"] = {
            "reviewers": {"members": ["reader"], "grants": {"platform": ["read"]}}
        }
        _write(cfg, configuration)
        _reload(process, log, "team-memory.reloaded")
        selected = _json_copy(
            preview_artifact_context(reader, "platform", root, selected_ids=[original])
        )
        namespace = selected["source"]["namespace"]
        anchor = selected["preview_sha256"]
        assert namespace == old_roster["source"]["namespace"]
        assert TeamArtifact.decode(selected["included"][1]["text"]).text == original_text
        assert withheld_text not in json.dumps(selected)
        assert selected["transfer_authorized"] is False
        assert reader.evidence("platform", [root, original, withheld]) == original_rows
        with pytest.raises(TeamMemoryRequestError) as foreign:
            preview_artifact_context(other, "platform", root)
        assert foreign.value.status == 403

        # An independent deny file takes effect even if the simultaneous config reload fails.
        # A revoked reader cannot acquire a new preview or portable namespace; the alternate
        # authorized writer sees the original evidence unchanged.
        _deny(revocations, ["reader"])
        configuration["version"] = 99
        _write(cfg, configuration)
        _reload(process, log, "team-memory.reload-refused")
        with pytest.raises(TeamMemoryRequestError) as revoked:
            preview_artifact_context(reader, "platform", root, selected_ids=[original])
        assert revoked.value.status == 401
        with pytest.raises(TeamMemoryRequestError) as portable_denied:
            reader.evidence("platform", [root], portable_namespace=True)
        assert portable_denied.value.status == 401
        assert writer.evidence("platform", [root, original, withheld]) == original_rows
        after = _json_copy(
            preview_artifact_context(writer, "platform", root, selected_ids=[original])
        )
        assert after["included"] == selected["included"]
        assert after["source"]["namespace"] == namespace
        verify_context_preview(selected, expected_sha256=anchor, expected_namespace=namespace)

        # Restore the valid config without removing the tombstone.
        configuration["version"] = 1
        _write(cfg, configuration)
        _reload(process, log, "team-memory.reloaded")
        with pytest.raises(TeamMemoryRequestError) as still_denied:
            preview_artifact_context(reader, "platform", root)
        assert still_denied.value.status == 401
        assert writer.evidence("platform", [root, original, withheld]) == original_rows

    with _serve(cfg, env, revocations=revocations) as (origin, _):
        reader = TeamMemoryClient(origin, env[_key("reader")])
        writer = TeamMemoryClient(origin, env[_key("writer")])
        with pytest.raises(TeamMemoryRequestError) as denied_after_restart:
            preview_artifact_context(reader, "platform", root)
        assert denied_after_restart.value.status == 401
        assert writer.evidence("platform", [root, original, withheld]) == original_rows
        retained = _json_copy(
            preview_artifact_context(writer, "platform", root, selected_ids=[original])
        )
        assert retained["source"]["namespace"] == namespace
        assert retained["included"] == selected["included"]
