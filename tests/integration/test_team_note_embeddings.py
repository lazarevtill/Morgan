"""Team notes searched by a configured local embedding model instead of hash vectors."""

from __future__ import annotations

import json
import secrets
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import pytest
from starlette.applications import Starlette
from starlette.testclient import TestClient

from morgan_brain.memory import checked_embedder
from morgan_brain.surfaces import team_memory
from morgan_brain.surfaces.team_memory import TeamMemory, build_team_app
from morgan_brain.team_artifacts import TeamArtifact
from tests.fakes import QuietHandler, loopback

NOTE = "Rollback uses the previous release marker"
#: Shares no word with NOTE, so only a vector can connect them.
QUESTION = "how to undo a deploy"
OTHER = "Lunch vouchers are at the front desk"


@dataclass
class Model:
    """A loopback embedding server: deploy talk on one axis, everything else on another."""

    dimension: int = 8
    name: str = "team-notes-v1"
    axis: int = 0
    up: bool = True
    refuses: str = ""  # A text the model answers with HTTP 413.
    reply: Any = None  # None: one vector per text.
    #: Runs once, while the text holding the marker is being embedded.
    meanwhile: tuple[str, Callable[[], object]] | None = None
    seen: list[str] = field(default_factory=list)
    endpoint: str = ""

    def vector(self, text: str) -> list[float]:
        deploy = "ollback" in text or "undo" in text
        row = [0.0] * self.dimension
        row[self.axis if deploy else self.axis + 1] = 1.0
        return row


@pytest.fixture
def model() -> Iterator[Model]:
    state = Model()

    class Handler(QuietHandler):
        def do_POST(self) -> None:
            texts = self.request_json()["input"]
            texts = [texts] if isinstance(texts, str) else texts
            state.seen.extend(texts)
            if state.meanwhile is not None and any(state.meanwhile[0] in t for t in texts):
                (_, act), state.meanwhile = state.meanwhile, None
                act()
            rows = [{"index": i, "embedding": state.vector(t)} for i, t in enumerate(texts)]
            refused = bool(state.refuses) and state.refuses in texts
            self.reply_json(
                {"data": rows} if state.reply is None else state.reply,
                413 if refused else 200 if state.up else 503,
            )

    with loopback(Handler) as state.endpoint:
        yield state


@pytest.fixture
def env() -> dict[str, str]:
    return {f"MORGAN_TEAM_KEY_{key}": secrets.token_urlsafe(32) for key in ("A", "B")}


def app(tmp_path: Path, env: dict[str, str], model: Model | None) -> TestClient:
    body: dict[str, Any] = {
        "version": 1,
        "data_dir": str(tmp_path / "teams"),
        "spaces": ["platform", "sales"],
        "agents": {
            "local-agent": {
                "token_env": "MORGAN_TEAM_KEY_A",
                "grants": {"platform": ["read", "write"]},
            },
            "sales-agent": {"token_env": "MORGAN_TEAM_KEY_B", "grants": {"sales": ["read"]}},
        },
    }
    if model is not None:
        body["note_embedding"] = {
            "endpoint": model.endpoint,
            "model": model.name,
            "dimension": model.dimension,
        }
    config = tmp_path / "team.json"
    config.write_text(json.dumps(body), encoding="utf-8")
    return TestClient(build_team_app(TeamMemory.from_file(config, env)))


def call(
    api: TestClient,
    env: dict[str, str],
    operation: str,
    key: str = "A",
    space: str = "platform",
    **body: Any,
) -> tuple[int, dict[str, Any]]:
    response = api.post(
        f"/v1/spaces/{space}/{operation}",
        json=body,
        headers={"Authorization": f"Bearer {env[f'MORGAN_TEAM_KEY_{key}']}"},
    )
    return response.status_code, response.json()


def test_a_note_is_found_by_meaning_with_no_shared_word(
    tmp_path: Path, env: dict[str, str], model: Model
) -> None:
    with app(tmp_path, env, model) as api:
        for text in (NOTE, OTHER):
            assert call(api, env, "remember", text=text)[0] == 201
        status, found = call(api, env, "recall", query=QUESTION, limit=1)
        assert (status, [row["text"] for row in found["memories"]]) == (200, [NOTE])


def test_a_denied_caller_never_reaches_the_model(
    tmp_path: Path, env: dict[str, str], model: Model
) -> None:
    with app(tmp_path, env, model) as api:
        assert call(api, env, "recall", key="B", query="salary bands")[0] == 403
        assert call(api, env, "remember", key="B", text="salary bands")[0] == 403
    assert model.seen == []


def test_an_unreachable_model_is_named_and_stores_nothing(
    tmp_path: Path, env: dict[str, str], model: Model
) -> None:
    with app(tmp_path, env, model) as api:
        model.up = False
        assert call(api, env, "remember", text=NOTE) == (503, {"error": "embedding_unavailable"})
        model.up = True
        assert call(api, env, "recall", query=NOTE)[1]["memories"] == []


def test_an_artifact_is_refused_when_its_source_changes_while_it_is_embedded(
    tmp_path: Path, env: dict[str, str], model: Model
) -> None:
    with app(tmp_path, env, model) as api:
        source = call(api, env, "remember", text=NOTE)[1]["memory_id"]
        text = TeamArtifact(
            kind="distill", title="Summary", text="derived", origin="test", source_ids=[source]
        ).encode()
        corrected: list[int] = []

        def correct() -> None:
            corrected.append(call(api, env, "remember", text="Corrected", revises=[source])[0])

        model.meanwhile = ("derived", correct)
        refused = call(api, env, "remember", text=text, request_id="one")
        assert corrected == [201]
        assert refused == (409, {"error": "artifact_sources_unavailable"})
        found = call(api, env, "recall", query="derived Corrected", limit=5)[1]["memories"]
        assert [row["text"] for row in found] == ["Corrected"]


def test_an_artifact_stored_by_its_retry_keeps_its_receipt_after_a_source_changes(
    tmp_path: Path, env: dict[str, str], model: Model
) -> None:
    with app(tmp_path, env, model) as api:
        source = call(api, env, "remember", text=NOTE)[1]["memory_id"]
        text = TeamArtifact(
            kind="distill", title="Summary", text="derived", origin="test", source_ids=[source]
        ).encode()
        retried: list[tuple[int, dict[str, Any]]] = []

        def retry_then_correct() -> None:
            retried.append(call(api, env, "remember", text=text, request_id="one"))
            retried.append(call(api, env, "remember", text="Corrected", revises=[source]))

        model.meanwhile = ("derived", retry_then_correct)
        first = call(api, env, "remember", text=text, request_id="one")
        assert [status for status, _ in retried] == [201, 201]
        assert first == retried[0]


def test_reads_fall_back_to_keywords_while_the_model_is_down(
    tmp_path: Path, env: dict[str, str], model: Model, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = [1000.0]
    monkeypatch.setattr(team_memory, "monotonic", lambda: clock[0])
    with app(tmp_path, env, model) as api:
        for text in (NOTE, OTHER):
            assert call(api, env, "remember", text=text)[0] == 201
        assert call(api, env, "recall", query=QUESTION, limit=1)[1]["mode"] == "hybrid"

        model.up = False
        status, found = call(api, env, "recall", query="previous release")
        assert (status, found["mode"]) == (200, "lexical_only")
        assert [row["text"] for row in found["memories"]] == [NOTE]

        # Until the cooldown ends no read waits for the model again.
        model.up = True
        asked = len(model.seen)
        assert call(api, env, "recall", query=QUESTION)[1]["mode"] == "lexical_only"
        assert len(model.seen) == asked
        clock[0] += 60
        status, found = call(api, env, "recall", query=QUESTION, limit=1)
        assert (found["mode"], [row["text"] for row in found["memories"]]) == ("hybrid", [NOTE])


def test_one_refused_question_leaves_every_other_question_its_model(
    tmp_path: Path, env: dict[str, str], model: Model
) -> None:
    with app(tmp_path, env, model) as api:
        model.refuses = "too long"
        assert call(api, env, "recall", query="too long")[1]["mode"] == "lexical_only"
        sales = call(api, env, "recall", key="B", space="sales", query=QUESTION)
        assert (sales[0], sales[1]["mode"]) == (200, "hybrid")
        assert call(api, env, "recall", query=QUESTION)[1]["mode"] == "hybrid"


def test_an_outage_seen_by_one_space_does_not_silence_another(
    tmp_path: Path, env: dict[str, str], model: Model
) -> None:
    with app(tmp_path, env, model) as api:
        model.up = False
        assert call(api, env, "recall", query=QUESTION)[1]["mode"] == "lexical_only"
        model.up = True
        sales = call(api, env, "recall", key="B", space="sales", query=QUESTION)
        assert sales[1]["mode"] == "hybrid"
        assert call(api, env, "recall", query=QUESTION)[1]["mode"] == "lexical_only"


@pytest.mark.parametrize("written_before", [True, False])
def test_a_model_that_comes_back_is_identified_before_it_writes(
    tmp_path: Path, env: dict[str, str], model: Model, written_before: bool
) -> None:
    with app(tmp_path, env, model) as api:
        if written_before:
            assert call(api, env, "remember", text=NOTE)[0] == 201
        model.up = False
        assert call(api, env, "remember", text=OTHER)[0] == 503
        model.up, model.axis = True, 4  # Same address, name and width; other weights.
        came_back = call(api, env, "remember", text=OTHER)
        if not written_before:  # Nothing was stored, so there is nothing to contradict.
            assert came_back[0] == 201
            return
        assert came_back == (503, {"error": "embedding_space_mismatch"})
        model.axis = 0
        assert call(api, env, "remember", text=OTHER)[0] == 201


@pytest.mark.parametrize(
    "reply",
    [
        [],
        {"data": []},
        {"data": [{"index": 1, "embedding": [1.0] * 8}]},
        {"data": [{"index": 0, "embedding": [10**400] * 8}]},
    ],
)
def test_a_malformed_model_reply_is_treated_as_a_model_that_is_down(
    tmp_path: Path, env: dict[str, str], model: Model, reply: Any
) -> None:
    with app(tmp_path, env, model) as api:
        assert call(api, env, "remember", text=NOTE)[0] == 201
        model.reply = reply
        assert call(api, env, "remember", text=OTHER) == (503, {"error": "embedding_unavailable"})
        status, found = call(api, env, "recall", query="previous release")
        assert (status, found["mode"]) == (200, "lexical_only")
        assert [row["text"] for row in found["memories"]] == [NOTE]


def test_without_a_model_only_notes_sharing_a_word_are_returned(
    tmp_path: Path, env: dict[str, str]
) -> None:
    with app(tmp_path, env, None) as api:
        for text in (NOTE, OTHER):
            assert call(api, env, "remember", text=text)[0] == 201
        assert [
            row["text"] for row in call(api, env, "recall", query="release")[1]["memories"]
        ] == [NOTE]
        assert call(api, env, "recall", query=QUESTION)[1]["memories"] == []


@pytest.mark.parametrize("dimension", [8, 1024])
def test_a_space_written_with_hash_vectors_refuses_the_model(
    tmp_path: Path, env: dict[str, str], model: Model, dimension: int
) -> None:
    """1024 is the hash backend's own width: only the check, not the width, tells them apart."""
    model.dimension = dimension
    with app(tmp_path, env, None) as api:
        assert call(api, env, "remember", text=NOTE)[0] == 201
    refused = (503, {"error": "embedding_space_mismatch"})
    with app(tmp_path, env, model) as api:
        assert call(api, env, "recall", query=NOTE) == refused
        assert call(api, env, "remember", text=OTHER) == refused
    assert model.seen == []
    with app(tmp_path, env, None) as api:
        assert [row["text"] for row in call(api, env, "recall", query=NOTE)[1]["memories"]] == [
            NOTE
        ]


def test_an_empty_space_opened_at_another_width_is_refused_by_name(
    tmp_path: Path, env: dict[str, str], model: Model
) -> None:
    with app(tmp_path, env, None) as api:
        assert call(api, env, "recall", query=NOTE)[0] == 200
    with app(tmp_path, env, model) as api:
        assert call(api, env, "remember", text=NOTE) == (
            503,
            {"error": "embedding_space_mismatch"},
        )


def test_a_space_written_by_a_model_refuses_hash_vectors(
    tmp_path: Path, env: dict[str, str], model: Model
) -> None:
    model.dimension = 1024
    with app(tmp_path, env, model) as api:
        assert call(api, env, "remember", text=NOTE)[0] == 201
    with app(tmp_path, env, None) as api:
        assert call(api, env, "remember", text=OTHER) == (
            503,
            {"error": "embedding_space_mismatch"},
        )


@pytest.mark.parametrize("change", ["dimension", "name", "weights"])
def test_a_changed_model_is_refused(
    tmp_path: Path, env: dict[str, str], model: Model, change: str
) -> None:
    with app(tmp_path, env, model) as api:
        assert call(api, env, "remember", text=NOTE)[0] == 201
    if change == "dimension":
        model.dimension = 16
    elif change == "name":
        model.name, model.axis = "team-notes-v2", 4
    else:
        model.axis = 4
    # A model is proven once per process; the swap is what the next process finds.
    checked_embedder._checked.clear()
    with app(tmp_path, env, model) as api:
        assert call(api, env, "recall", query=QUESTION) == (
            503,
            {"error": "embedding_space_mismatch"},
        )


@pytest.mark.parametrize(
    "embedding",
    [
        {"endpoint": "http://192.0.2.1:8082/v1", "model": "m", "dimension": 8},
        {"endpoint": "http://127.0.0.1:8082/v1", "model": "m"},
        {"endpoint": "http://127.0.0.1:8082/v1", "model": "m", "dimension": 0},
    ],
)
def test_an_unsafe_or_incomplete_model_fails_startup(
    tmp_path: Path, env: dict[str, str], embedding: dict[str, Any]
) -> None:
    app(tmp_path, env, None).close()
    config = tmp_path / "team.json"
    body = json.loads(config.read_text())
    body["note_embedding"] = embedding
    config.write_text(json.dumps(body))
    with pytest.raises(ValueError):
        TeamMemory.from_file(config, env)


@pytest.fixture
def written(tmp_path: Path, env: dict[str, str], model: Model) -> Iterator[TestClient]:
    """A running service whose space already holds a note the model embedded."""
    with app(tmp_path, env, model) as api:
        assert call(api, env, "remember", text=NOTE)[0] == 201
        yield api


def test_a_space_written_by_a_model_is_retired_without_the_model(
    tmp_path: Path, written: TestClient, model: Model
) -> None:
    config = tmp_path / "team.json"
    body = json.loads(config.read_text())
    body["spaces"].remove("platform")
    body["agents"].pop("local-agent")
    config.write_text(json.dumps(body))
    model.up = False
    args = ["--config", str(config), "retire", "platform", "--into", str(tmp_path / "copies")]
    assert team_memory.main(args) == 0
    assert not (tmp_path / "teams/platform").exists()


def test_a_reload_does_not_trust_the_model_it_finds(
    tmp_path: Path, env: dict[str, str], model: Model, written: TestClient
) -> None:
    model.axis = 4  # Same address, name and width; other weights.
    assert written.portal is not None
    reload = cast(Starlette, written.app).state.reload
    model.up = False
    assert call(written, env, "remember", text=OTHER)[0] == 503
    model.up = True
    assert written.portal.call(reload, tmp_path / "team.json", env)
    refused = call(written, env, "remember", text=OTHER)
    assert refused == (503, {"error": "embedding_space_mismatch"})
