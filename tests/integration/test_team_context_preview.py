"""Authorized selective previews of a real synthetic artifact graph."""

from __future__ import annotations

import copy
import json
import runpy
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from morgan_brain.team_artifacts import (
    TeamArtifact,
    export_full_artifact_observation,
    publish_artifact,
)
from morgan_brain.team_client import TeamMemoryClient, TeamMemoryRequestError
from morgan_brain.team_context import (
    preview_artifact_context,
    project_artifact_context,
    verify_context_preview,
)

DEMO = Path(__file__).resolve().parents[2] / "examples" / "team-memory" / "demo.py"


def _digest(body: dict[str, Any], field: str) -> str:
    return sha256(
        json.dumps(
            {key: value for key, value in body.items() if key != field},
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
    ).hexdigest()


def _copy(value: dict[str, object]) -> dict[str, Any]:
    return json.loads(json.dumps(value, ensure_ascii=False))


def test_selective_preview_requires_authorized_read_and_withholds_unselected_text(
    tmp_path: Path,
) -> None:
    demo = runpy.run_path(str(DEMO))
    service, keys = demo["make_demo_service"](tmp_path)
    selected_text = "  exact выбранный текст 東京\n"
    withheld_text = "WITHHELD synthetic source note"
    with demo["serve_demo"](service) as url:
        writer = TeamMemoryClient(url, keys["slack-demo"])
        reader = TeamMemoryClient(url, keys["local-demo"])
        other = TeamMemoryClient(url, keys["other-demo"])

        def original(text: str, request: str) -> str:
            return str(
                publish_artifact(
                    writer,
                    "platform",
                    TeamArtifact(kind="capture", title="source", text=text, origin="origin"),
                    request_id=request,
                )["memory_id"]
            )

        selected = original(selected_text, "selected")
        withheld = original(withheld_text, "withheld")
        root = str(
            publish_artifact(
                reader,
                "platform",
                TeamArtifact(
                    kind="distill",
                    title="derived",
                    text="root summary",
                    origin="agent",
                    source_ids=[selected, withheld],
                ),
                request_id="root",
            )["memory_id"]
        )

        exact = reader.evidence("platform", [root, selected, withheld])
        rows = {row["memory_id"]: row for row in exact["records"]}
        default = _copy(preview_artifact_context(reader, "platform", root))
        default_text = json.dumps(default, ensure_ascii=False)
        assert selected_text.strip() not in default_text
        assert withheld_text not in default_text
        assert default["included"] == [
            {
                "memory_id": root,
                "text": rows[root]["text"],
                "content_sha256": rows[root]["content_sha256"],
            }
        ]
        assert default["references"] == [
            {"memory_id": root, "revision_state": "active", "disclosure": "included"},
            {"memory_id": selected, "revision_state": "active", "disclosure": "withheld"},
            {"memory_id": withheld, "revision_state": "active", "disclosure": "withheld"},
        ]
        assert default["transfer_authorized"] is False
        assert default["execution_authorized"] is False

        full = _copy(export_full_artifact_observation(reader, "platform", root))
        anchor = full["bundle_sha256"]
        namespace = full["source"]["namespace"]
        preview = _copy(
            project_artifact_context(
                full, expected_sha256=anchor, expected_namespace=namespace, selected_ids=[selected]
            )
        )
        assert withheld_text not in json.dumps(preview, ensure_ascii=False)
        assert [item["memory_id"] for item in preview["included"]] == [root, selected]
        assert preview["included"][1]["text"] == rows[selected]["text"]
        assert TeamArtifact.decode(preview["included"][1]["text"]).text == selected_text
        assert preview["included"][1]["content_sha256"] == rows[selected]["content_sha256"]
        assert preview["source"] == full["source"]
        assert preview["full_bundle_sha256"] == anchor
        # The explicit preview has no write effect and original rows remain byte-for-byte unchanged.
        assert reader.evidence("platform", [root, selected, withheld]) == exact
        preview_anchor = preview["preview_sha256"]
        verify_context_preview(
            preview, expected_sha256=preview_anchor, expected_namespace=namespace
        )

        for bad in ([selected, selected], [root], ["unknown"]):
            with pytest.raises(ValueError, match=r"Duplicate|Unknown"):
                project_artifact_context(
                    full, expected_sha256=anchor, expected_namespace=namespace, selected_ids=bad
                )
        with pytest.raises(TeamMemoryRequestError) as denied:
            preview_artifact_context(other, "platform", root)
        assert denied.value.status == 403
        with pytest.raises(ValueError, match="not available"):
            preview_artifact_context(other, "other-team", root)

        # Correction changes only live lifecycle metadata; the exact selected original survives.
        publish_artifact(
            writer,
            "platform",
            TeamArtifact(kind="capture", title="corrected", text="new", origin="writer"),
            request_id="correction",
            revises=[selected],
        )
        historical = _copy(
            preview_artifact_context(reader, "platform", root, selected_ids=[selected])
        )
        assert historical["current_at_export"] is False
        assert historical["included"][1] == preview["included"][1]
        assert historical["references"][1]["revision_state"] == "inactive"
        assert withheld_text not in json.dumps(historical, ensure_ascii=False)
        # A prior trusted observation verifies integrity but conveys no currentness guarantee.
        verify_context_preview(
            preview, expected_sha256=preview_anchor, expected_namespace=namespace
        )

    forged = copy.deepcopy(full)
    forged["source"]["namespace"] = "a" * 64
    forged["bundle_sha256"] = _digest(forged, "bundle_sha256")
    with pytest.raises(ValueError, match="namespace mismatch"):
        project_artifact_context(
            forged, expected_sha256=forged["bundle_sha256"], expected_namespace=namespace
        )
    changed = copy.deepcopy(preview)
    changed["included"][1]["text"] = "not the same original"
    changed["included"][1]["content_sha256"] = sha256(b"not the same original").hexdigest()
    changed["preview_sha256"] = _digest(changed, "preview_sha256")
    with pytest.raises(ValueError, match="digest mismatch"):
        verify_context_preview(
            changed, expected_sha256=preview_anchor, expected_namespace=namespace
        )
    extra = copy.deepcopy(preview)
    extra["references"][2]["text"] = withheld_text
    extra["preview_sha256"] = _digest(extra, "preview_sha256")
    with pytest.raises(ValidationError):
        verify_context_preview(
            extra, expected_sha256=extra["preview_sha256"], expected_namespace=namespace
        )

    incomplete = copy.deepcopy(full)
    incomplete["observation"]["complete"] = False
    incomplete["bundle_sha256"] = _digest(incomplete, "bundle_sha256")
    with pytest.raises(ValueError, match="Incomplete"):
        project_artifact_context(
            incomplete, expected_sha256=incomplete["bundle_sha256"], expected_namespace=namespace
        )


def test_preview_namespaces_disambiguate_identical_note_ids(tmp_path: Path) -> None:
    demo = runpy.run_path(str(DEMO))
    previews = []
    for name in ("first", "second"):
        directory = tmp_path / name
        directory.mkdir()
        service, keys = demo["make_demo_service"](directory)
        with demo["serve_demo"](service) as url:
            client = TeamMemoryClient(url, keys["slack-demo"])
            note_id = str(
                publish_artifact(
                    client,
                    "platform",
                    TeamArtifact(kind="capture", title="same", text="same", origin="same"),
                    request_id="same",
                )["memory_id"]
            )
            previews.append(_copy(preview_artifact_context(client, "platform", note_id)))
    first, second = previews
    assert first["root_id"] == second["root_id"]
    assert first["included"] == second["included"]
    assert first["source"]["namespace"] != second["source"]["namespace"]
    with pytest.raises(ValueError, match="namespace mismatch"):
        verify_context_preview(
            second,
            expected_sha256=second["preview_sha256"],
            expected_namespace=first["source"]["namespace"],
        )
