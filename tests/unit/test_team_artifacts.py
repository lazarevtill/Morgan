from __future__ import annotations

import pytest
from pydantic import ValidationError

from morgan_brain.team_artifacts import Handoff, TeamArtifact


def test_original_text_round_trips_verbatim() -> None:
    original = "  Original source\nСодержание.\n"
    capture = TeamArtifact(kind="capture", title="Note", text=original, origin="claimed human")
    assert TeamArtifact.decode(capture.encode()).text == original


@pytest.mark.parametrize(
    ("field", "extra"),
    [
        ('"source_ids":', '"source_ids":["old"],'),
        ('"origin":', r'"\u006frigin":"claimed",'),
        ('"status":', '"status":"proposed",'),
        ('"owner":', r'"\u006fwner":"other",'),
    ],
)
def test_artifact_rejects_repeated_decoded_names(field: str, extra: str) -> None:
    note = TeamArtifact(
        kind="handoff",
        title="Review",
        text="Review the date",
        origin="claimed",
        source_ids=["current"],
        handoff=Handoff(owner="reader", status="proposed", acceptance=["Check"]),
    ).encode()
    with pytest.raises(ValueError, match=r"^Invalid artifact JSON\.$"):
        TeamArtifact.decode(note.replace(field, extra + field))


def test_artifact_allows_distinct_escaped_fields_and_noncanonical_spacing() -> None:
    note = TeamArtifact(kind="capture", title="Note", text="  Original  ", origin="human")
    encoded = note.encode()
    alternate = encoded.replace('"origin":', r'"or\u0069gin" :  ')
    assert alternate != encoded
    assert TeamArtifact.decode(alternate) == note


@pytest.mark.parametrize(
    "body",
    [
        '{"private":',
        '{"private":"value"}',
        "[" * 1500 + "]" * 1500,
        r'{"kind":"capture","origin":"a","title":"b","text":"\ud800"}',
        '{"kind":"capture","origin":"a","title":"b","text":"c","schema_version":NaN}',
    ],
)
def test_artifact_rejects_bad_json_without_repeating_input(body: str) -> None:
    with pytest.raises(ValueError, match=r"^Invalid artifact JSON\.$"):
        TeamArtifact.decode("morgan-artifact-v1\n" + body)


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
    from morgan_brain.team_client import TeamMemoryClient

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
