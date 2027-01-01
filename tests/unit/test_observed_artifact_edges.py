"""A restore can change a parent between discovery and the final evidence read."""

from unittest.mock import Mock, call, patch

import pytest

from morgan_brain.team_artifacts import TeamArtifact, resolve_artifact
from morgan_brain.team_client import TeamMemoryClient


def _summary(source: str, text: str = "summary") -> str:
    return TeamArtifact(
        kind="distill", title="Review", text=text, origin="fixture", source_ids=[source]
    ).encode()


def _snapshot(**notes: str | None) -> dict:
    return {
        "records": [
            {"memory_id": key, "text": text, "revision_state": "active"}
            for key, text in notes.items()
            if text is not None
        ]
    }


ROOT = _summary("parent")
PARENT = _summary("leaf")
INVALID = PARENT.replace('"source_ids":', '"source_ids":["other"],"source_ids":')


def _read(first: str, last: str | None, *, inactive: bool = False) -> tuple[dict, int]:
    client = Mock(spec=TeamMemoryClient)
    final = _snapshot(root=ROOT, parent=last, leaf="original")
    if inactive:
        final["records"][1]["revision_state"] = "inactive"
    client.evidence.side_effect = [
        _snapshot(root=ROOT),
        _snapshot(parent=first),
        _snapshot(leaf="original"),
        final,
    ]
    with patch.object(TeamArtifact, "decode", wraps=TeamArtifact.decode) as decode:
        result = resolve_artifact(client, "space", "root")
    assert client.evidence.call_args_list == [
        call("space", ["root"]),
        call("space", ["parent"]),
        call("space", ["leaf"]),
        call("space", ["root", "parent", "leaf"]),
    ]
    return result, decode.call_count


def test_equal_parent_reuses_only_edges_and_reads_current_metadata() -> None:
    parent = PARENT.ljust(16_000)
    fresh = parent.encode().decode()
    assert parent == fresh and parent is not fresh
    result, calls = _read(parent, fresh, inactive=True)
    assert calls == 3  # Root twice and parent once.
    assert result["lineage"]["complete"] is True
    assert result["lineage"]["current"] is False
    assert result["source_status"]["parent"] == "inactive"
    assert result["direct_sources"][0]["text"] is fresh


def test_identical_text_for_a_different_parent_is_decoded_again() -> None:
    root = TeamArtifact(
        kind="distill", title="Note", text="Review", origin="fixture", source_ids=["a", "b"]
    ).encode()
    client = Mock(spec=TeamMemoryClient)
    client.evidence.side_effect = [
        _snapshot(root=root),
        _snapshot(a=PARENT, b=_summary("leaf", "earlier")),
        _snapshot(leaf="original"),
        _snapshot(root=root, a=PARENT, b=PARENT, leaf="original"),
    ]
    with patch.object(TeamArtifact, "decode", wraps=TeamArtifact.decode) as decode:
        result = resolve_artifact(client, "space", "root")
    assert decode.call_args_list.count(call(PARENT)) == 2
    assert result["lineage"]["current"] is True


class Wrapped(str):
    pass


@pytest.mark.parametrize(
    ("first", "last"),
    [
        (PARENT.ljust(16_001), PARENT.ljust(16_001)),
        (Wrapped(PARENT), PARENT),
        (PARENT, Wrapped(PARENT)),
        (PARENT, _summary("leaf", "edited")),
    ],
)
def test_reparse_unbounded_wrapped_or_changed_parent(first: str, last: str) -> None:
    result, calls = _read(first, last)
    assert calls == 4
    assert result["lineage"]["current"] is True
    assert result["direct_sources"][0]["text"] == last


@pytest.mark.parametrize("last", [_summary("other"), INVALID, None, "plain note"])
def test_parent_change_cannot_certify_the_old_graph(last: str | None) -> None:
    result, _ = _read(PARENT, last)
    assert result["lineage"]["complete"] is False
    assert result["lineage"]["current"] is False
    assert result["lineage"]["invalid_artifacts"] == (["parent"] if last == INVALID else [])


def test_invalid_discovery_never_supplies_edges() -> None:
    client = Mock(spec=TeamMemoryClient)
    client.evidence.side_effect = [
        _snapshot(root=ROOT),
        _snapshot(parent=INVALID),
        _snapshot(root=ROOT, parent=PARENT),
    ]
    result = resolve_artifact(client, "space", "root")
    assert result["lineage"]["edges"] == {"root": ["parent"]}
    assert result["lineage"]["invalid_artifacts"] == ["parent"]
    assert result["lineage"]["complete"] is False
