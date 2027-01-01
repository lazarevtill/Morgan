from __future__ import annotations

import json
from hashlib import sha256
from unittest.mock import Mock, call

import pytest
from pydantic import ValidationError

from morgan_brain.team_artifacts import Handoff, TeamArtifact, export_full_artifact_observation
from morgan_brain.team_client import TeamMemoryClient, TeamMemoryRequestError


def test_original_text_round_trips_verbatim() -> None:
    original = "  Original source\nСодержание.\n"
    capture = TeamArtifact(kind="capture", title="Note", text=original, origin="claimed human")
    assert TeamArtifact.decode(capture.encode()).text == original


def test_derived_requires_evidence_and_handoff_requires_details() -> None:
    with pytest.raises(ValidationError):
        TeamArtifact(kind="distill", title="Summary", text="Something", origin="agent")
    with pytest.raises(ValidationError):
        TeamArtifact(
            kind="handoff", title="Work", text="Something", origin="agent", source_ids=["x"]
        )
    with pytest.raises(ValidationError):
        TeamArtifact(
            kind="capture", title="Original", text="Something", origin="agent", source_ids=["x"]
        )
    with pytest.raises(ValidationError):
        Handoff(owner=" ", status="proposed", acceptance=["Check"])


def test_lineage_is_bounded_and_cycles_are_not_current() -> None:
    from typing import cast

    from morgan_brain.team_artifacts import export_artifact_bundle, resolve_artifact

    class EvidenceFixture:
        def __init__(self) -> None:
            self.notes: dict[str, str] = {}
            self.calls: list[list[str]] = []

        def evidence(
            self, space: str, ids: list[str], *, portable_namespace: bool = False
        ) -> dict[str, object]:
            assert space == "platform"
            assert len(ids) <= 32
            self.calls.append(ids)
            return {
                "records": [
                    {
                        "memory_id": i,
                        "text": self.notes[i],
                        "revision_state": "active",
                        "agent": "fixture",
                    }
                    for i in ids
                    if i in self.notes
                ],
                "missing_ids": [i for i in ids if i not in self.notes],
            }

    fixture = EvidenceFixture()
    for i in range(50):
        fixture.notes[f"n{i}"] = TeamArtifact(
            kind="distill",
            title="Summary",
            text="Synthetic",
            origin="fixture",
            source_ids=[f"n{i + 1}"],
        ).encode()
    bounded = resolve_artifact(cast(TeamMemoryClient, fixture), "platform", "n0")
    assert bounded["lineage"]["truncated"] is True
    assert bounded["lineage"]["current"] is False
    assert len(bounded["lineage"]["revision_status"]) == 32
    with pytest.raises(ValueError, match="Incomplete"):
        export_artifact_bundle(cast(TeamMemoryClient, fixture), "platform", "n0")
    fixture.notes["n1"] = TeamArtifact(
        kind="distill", title="Summary", text="Synthetic", origin="fixture", source_ids=["n0"]
    ).encode()
    cyclic = resolve_artifact(cast(TeamMemoryClient, fixture), "platform", "n0")
    assert cyclic["lineage"]["complete"] is False
    assert cyclic["execution_authorized"] is False
    with pytest.raises(ValueError, match="Incomplete"):
        export_artifact_bundle(cast(TeamMemoryClient, fixture), "platform", "n0")


def test_publication_refuses_synthetic_credential_shaped_text() -> None:
    from morgan_brain.memory.credentials import CredentialRefused

    fixture = "-----BEGIN PRIVATE KEY-----\n" + "A" * 40 + "\n-----END PRIVATE KEY-----"
    artifact = TeamArtifact(kind="capture", title="Note", text=fixture, origin="fixture")
    with pytest.raises(CredentialRefused):
        artifact.encode()


def _summary(*sources: str, text: str = "summary") -> str:
    return TeamArtifact(
        kind="distill", title="Note", text=text, origin="fixture", source_ids=list(sources)
    ).encode()


def _snapshot(**notes: str) -> dict:
    return {
        "namespace": "a" * 64,
        "observed_at": "2026-01-01T00:00:00Z",
        "records": [
            {
                "memory_id": identity,
                "text": text,
                "revision_state": "active",
                "content_sha256": sha256(text.encode()).hexdigest(),
            }
            for identity, text in notes.items()
        ],
    }


def _check_portable_reads(first: dict, *, direct: bool) -> None:
    client = Mock(spec=TeamMemoryClient)
    final = _snapshot(root=first["records"][0]["text"], a="original")
    final["records"][0]["revision_state"] = "inactive"
    replies = [first]
    calls = [call("space", ["root"])]
    if not direct:
        replies.append(_snapshot(a="original"))
        calls.append(call("space", ["a"]))
    client.evidence.side_effect = [*replies, final]
    bundle = export_full_artifact_observation(client, "space", "root")
    assert bundle["current_at_export"] is False
    assert client.evidence.call_args_list == [
        *calls,
        call("space", ["root", "a"], portable_namespace=True),
    ]


@pytest.mark.parametrize("extra", [0, 1])
def test_portable_direct_read_uses_encoded_root_byte_limit(extra: int) -> None:
    padding = 3072 - len(_summary("a", text="é").encode()) + extra
    root = _summary("a", text="é" + "x" * padding)
    _check_portable_reads(_snapshot(root=root), direct=not extra)


@pytest.mark.parametrize("size", [3840, 3841])
@pytest.mark.parametrize("metadata", [False, True])
def test_direct_read_counts_escaping_and_revision_metadata(size: int, metadata: bool) -> None:
    body = "é" if metadata else "é" + '"' * 650

    def first_read(padding: int) -> tuple[dict, int]:
        root = _summary("a", text=body + "x" * padding)
        assert len(root.encode()) <= 3072
        first = _snapshot(root=root)
        note = first["records"][0]
        if metadata:
            note["eligible_leaf_ids"] = [f"{i:064x}" for i in range(24)]
        encoded = json.dumps(note, ensure_ascii=False, separators=(",", ":")).encode()
        return first, len(encoded)

    _, base = first_read(0)
    first, actual = first_read(size - base)
    assert actual == size
    _check_portable_reads(first, direct=size == 3840)


def test_quote_heavy_root_still_requires_final_portable_authorization() -> None:
    root = _summary("a", text='"' * 1300)
    assert len(root.encode()) <= 3072
    client = Mock(spec=TeamMemoryClient)
    client.evidence.side_effect = [
        _snapshot(root=root),
        _snapshot(a="source"),
        TeamMemoryRequestError("denied", status=403),
    ]
    with pytest.raises(TeamMemoryRequestError, match="denied"):
        export_full_artifact_observation(client, "space", "root")
    assert client.evidence.call_args_list == [
        call("space", ["root"]),
        call("space", ["a"]),
        call("space", ["root", "a"], portable_namespace=True),
    ]


def test_deeper_graph_requires_one_complete_snapshot_in_the_same_namespace() -> None:
    client = Mock(spec=TeamMemoryClient)
    root = _summary("a", "b")
    direct = {"root": root, "a": _summary("c"), "b": _summary("c")}
    discovery = [_snapshot(root=root), _snapshot(**direct), _snapshot(c="source")]
    final = _snapshot(**direct, c="source")
    final["records"][1]["revision_state"] = "conflicted"
    client.evidence.side_effect = [*discovery, final]
    bundle = export_full_artifact_observation(client, "space", "root")
    assert bundle["observation"]["records"] == final["records"]
    assert client.evidence.call_args_list == [
        call("space", ["root"]),
        call("space", ["root", "a", "b"], portable_namespace=True),
        call("space", ["c"]),
        call("space", ["root", "a", "b", "c"], portable_namespace=True),
    ]
    client.evidence.side_effect = [*discovery, final | {"namespace": "b" * 64}]
    with pytest.raises(ValueError, match="namespace"):
        export_full_artifact_observation(client, "space", "root")


@pytest.mark.parametrize("changed", [False, True])
def test_portable_discovery_refuses_a_changed_or_missing_root(changed: bool) -> None:
    client = Mock(spec=TeamMemoryClient)
    root = _summary("a")
    updated = {"root": _summary("a", text="changed")} if changed else {}
    client.evidence.side_effect = [_snapshot(root=root), _snapshot(**updated, a=_summary("b"))]
    with pytest.raises(ValueError, match="no longer available"):
        export_full_artifact_observation(client, "space", "root")
    assert client.evidence.call_count == 2
