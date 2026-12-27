"""Fresh private preview revalidation using authorized disposable team services."""

from __future__ import annotations

import json
import runpy
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest

from morgan_brain.team_artifacts import TeamArtifact, publish_artifact
from morgan_brain.team_client import TeamMemoryClient, TeamMemoryRequestError
from morgan_brain.team_context import (
    preview_artifact_context,
    revalidate_context_preview,
    verify_context_preview,
)
from tests.integration.test_team_context_preview import DEMO, _copy, _digest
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


def _capture(client: TeamMemoryClient, name: str, text: str, **kwargs: Any) -> str:
    return str(
        publish_artifact(
            client,
            "platform",
            TeamArtifact(kind="capture", title=name, text=text, origin="fixture"),
            request_id=name,
            **kwargs,
        )["memory_id"]
    )


def _derive(client: TeamMemoryClient, name: str, source_ids: list[str]) -> str:
    return str(
        publish_artifact(
            client,
            "platform",
            TeamArtifact(
                kind="distill",
                title=name,
                text="synthetic summary",
                origin="fixture",
                source_ids=source_ids,
            ),
            request_id=name,
        )["memory_id"]
    )


def _refresh(client: TeamMemoryClient, preview: dict[str, Any]) -> dict[str, Any]:
    return _copy(
        revalidate_context_preview(
            client,
            "platform",
            preview,
            expected_sha256=preview["preview_sha256"],
            expected_namespace=preview["source"]["namespace"],
        )
    )


def test_revalidation_checks_selection_and_transitive_currentness(tmp_path: Path) -> None:
    demo = runpy.run_path(str(DEMO))
    service, keys = demo["make_demo_service"](tmp_path)
    with demo["serve_demo"](service) as url:
        writer = TeamMemoryClient(url, keys["slack-demo"])
        reader = TeamMemoryClient(url, keys["local-demo"])
        other = TeamMemoryClient(url, keys["other-demo"])
        selected = _capture(writer, "selected", "  точный текст 東京\n")
        leaf = _capture(writer, "leaf", "unselected transitive evidence")
        intermediate = _derive(writer, "intermediate", [leaf])
        root = _derive(writer, "root", [selected, intermediate])
        identities = [root, selected, intermediate, leaf]
        before = reader.evidence("platform", identities)
        for selection in ([], [selected]):
            original = _copy(
                preview_artifact_context(reader, "platform", root, selected_ids=selection)
            )
            untouched = _copy(original)
            for prior in (original, _refresh(reader, original)):
                fresh = _refresh(reader, prior)
                assert fresh["source"]["namespace"] == original["source"]["namespace"]
                assert fresh["root_id"] == root
                assert fresh["references"] == original["references"]
                assert fresh["included"] == original["included"]
                assert [row["memory_id"] for row in fresh["included"]] == [root, *selection]
                assert "unselected transitive evidence" not in json.dumps(fresh)
                assert fresh["current_at_export"] is True
                assert fresh["transfer_authorized"] is False
                assert fresh["execution_authorized"] is False
                verify_context_preview(
                    fresh,
                    expected_sha256=fresh["preview_sha256"],
                    expected_namespace=original["source"]["namespace"],
                )
            assert original == untouched
            assert reader.evidence("platform", identities) == before

        # A foreign principal cannot use the retained preview as a read permit.
        with pytest.raises(TeamMemoryRequestError) as denied:
            _refresh(other, original)
        assert denied.value.status == 403
        with pytest.raises(TeamMemoryRequestError) as wrong_space:
            revalidate_context_preview(
                reader,
                "other-team",
                original,
                expected_sha256=original["preview_sha256"],
                expected_namespace=original["source"]["namespace"],
            )
        assert wrong_space.value.status == 403
        with pytest.raises(ValueError, match="not available"):
            revalidate_context_preview(
                other,
                "other-team",
                original,
                expected_sha256=original["preview_sha256"],
                expected_namespace=original["source"]["namespace"],
            )
        # Old anchors are checked before any source request, even with a denied principal.
        changed = _copy(original)
        changed["included"][0]["text"] = "changed fixture"
        with pytest.raises(ValueError):
            revalidate_context_preview(
                other,
                "platform",
                changed,
                expected_sha256=original["preview_sha256"],
                expected_namespace=original["source"]["namespace"],
            )
        with pytest.raises(ValueError, match="namespace mismatch"):
            revalidate_context_preview(
                other,
                "platform",
                original,
                expected_sha256=original["preview_sha256"],
                expected_namespace="a" * 64,
            )

        # Updating an unselected transitive leaf invalidates all selected derivatives.
        _capture(writer, "corrected", "corrected leaf", revises=[leaf])
        with pytest.raises(ValueError, match="no longer matches"):
            _refresh(reader, original)
        historical = _copy(
            preview_artifact_context(reader, "platform", root, selected_ids=[selected])
        )
        assert historical["current_at_export"] is False
        with pytest.raises(ValueError, match="not current"):
            _refresh(other, historical)  # historical refusal precedes network access
        assert historical["included"] == original["included"]
        assert original == untouched
        assert (
            verify_context_preview(
                original,
                expected_sha256=original["preview_sha256"],
                expected_namespace=original["source"]["namespace"],
            )
            is None
        )


def test_revalidation_refuses_another_deployment_with_same_local_id(tmp_path: Path) -> None:
    demo = runpy.run_path(str(DEMO))
    saved: dict[str, Any] | None = None
    for name in ("first", "second"):
        directory = tmp_path / name
        directory.mkdir()
        service, keys = demo["make_demo_service"](directory)
        with demo["serve_demo"](service) as url:
            client = TeamMemoryClient(url, keys["slack-demo"])
            identity = _capture(client, "same", "same bytes")
            current = _copy(preview_artifact_context(client, "platform", identity))
            if saved is None:
                saved = current
                continue
            assert saved["root_id"] == current["root_id"]
            assert saved["included"] == current["included"]
            assert saved["source"]["namespace"] != current["source"]["namespace"]
            with pytest.raises(ValueError, match="namespace mismatch"):
                _refresh(client, saved)


def test_revalidation_checks_current_revocation_and_independent_anchors(tmp_path: Path) -> None:
    cfg, env, deny = tmp_path / "team.json", _credentials(), _deny_file(tmp_path)
    configuration = _baseline(tmp_path)
    configuration["agents"]["writer"]["grants"]["platform"] = ["read", "write"]
    _write(cfg, configuration)
    _deny(deny, [])
    with _serve(cfg, env, revocations=deny) as (origin, process):
        writer = TeamMemoryClient(origin, env[_key("writer")])
        reader = TeamMemoryClient(origin, env[_key("reader")])
        root = _capture(writer, "source", "fixture source")
        original = _copy(preview_artifact_context(reader, "platform", root))
        forged = _copy(original)
        forged["source"]["observed_at"] = "2000-01-01T00:00:00+00:00"
        forged["preview_sha256"] = _digest(forged, "preview_sha256")
        with pytest.raises(ValueError, match="digest mismatch"):
            revalidate_context_preview(
                reader,
                "platform",
                forged,
                expected_sha256=original["preview_sha256"],
                expected_namespace=original["source"]["namespace"],
            )
        before = writer.evidence("platform", [root])
        _deny(deny, ["reader"])
        _reload(process, tmp_path / "server.log", "team-memory.reloaded")
        with pytest.raises(TeamMemoryRequestError) as revoked:
            _refresh(reader, original)
        assert revoked.value.status == 401
        assert _refresh(writer, original)["included"] == original["included"]
        assert writer.evidence("platform", [root]) == before


@pytest.mark.parametrize("difference", ["bytes", "reference", "cutoff"])
def test_revalidation_refuses_changed_observation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, difference: str
) -> None:
    # A local fixture produces a valid private projection; this unit-style test
    # then isolates the comparison gate from transport and checks a differing
    # fresh observation. This is not a live source or server tampering test.
    demo = runpy.run_path(str(DEMO))
    service, keys = demo["make_demo_service"](tmp_path)
    with demo["serve_demo"](service) as url:
        client = TeamMemoryClient(url, keys["slack-demo"])
        source = _capture(client, "leaf", "fixture text")
        root = _derive(client, "root", [source])
        original = _copy(preview_artifact_context(client, "platform", root))
        altered = _copy(original)
        if difference == "bytes":
            altered["included"][0]["text"] = "different fixture output"
            altered["included"][0]["content_sha256"] = sha256(
                b"different fixture output"
            ).hexdigest()
        elif difference == "reference":
            altered["references"][1]["memory_id"] = "different-fixture-id"
        else:
            altered["source"]["observed_at"] = "2000-01-01T00:00:00+00:00"
        altered["preview_sha256"] = _digest(altered, "preview_sha256")
        monkeypatch.setattr(
            "morgan_brain.team_context.preview_artifact_context", lambda *a, **kw: altered
        )
        with pytest.raises(ValueError, match="no longer matches"):
            _refresh(client, original)
