"""An optional reranker may reorder handbook sections; it can never lose or block an answer."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from starlette.testclient import TestClient

from morgan_brain.providers import rerank
from morgan_brain.surfaces.team_memory import TeamMemory, build_team_app
from tests.integration.test_team_handbook import configure, git, handbook, headers, provider

__all__ = ["handbook", "provider"]  # Shared fixtures.


@dataclass
class _Model:
    seen: list[dict[str, Any]] = field(default_factory=list)
    wait: float = 0.0
    reply: Any = None  # None: prefer the section about lunch.


@pytest.fixture
def reranker() -> Iterator[tuple[str, _Model]]:
    model = _Model()

    class Rerank(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            assert self.path == "/v1/rerank"
            assert self.headers.get("Authorization") is None
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            model.seen.append(request)
            time.sleep(model.wait)
            body = model.reply or {
                "results": [
                    {"index": i, "relevance_score": 5.0 if "lunch" in text else -5.0}
                    for i, text in enumerate(request["documents"])
                ][::-1]
            }
            raw = json.dumps(body).encode()
            try:
                self.send_response(200)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            except OSError:  # The caller stopped waiting.
                pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Rerank) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        yield f"http://127.0.0.1:{server.server_port}/v1", model
        server.shutdown()


def _start(tmp: Path, book: tuple[Path, str], embeddings: str, reranks: str) -> _Team:
    path, env = configure(tmp, book, embeddings)
    body = json.loads(path.read_text(encoding="utf-8"))
    body["handbook_reranker"] = {"endpoint": reranks, "model": "synthetic-reranker"}
    path.write_text(json.dumps(body), encoding="utf-8")
    return _Team(TestClient(build_team_app(TeamMemory.from_file(path, env))), env)


@dataclass
class _Team:
    client: TestClient
    env: dict[str, str]

    def ask(self, query: str) -> dict[str, Any]:
        reply = self.client.post(
            "/v1/spaces/alpha/recall",
            headers=headers(self.env, "R"),
            json={"query": query, "limit": 1},
        )
        assert reply.status_code == 200
        found: dict[str, Any] = reply.json()["handbook"]
        return found


@pytest.fixture
def team(
    tmp_path: Path,
    handbook: tuple[Path, str],
    provider: tuple[str, list[str], list[int]],
    reranker: tuple[str, _Model],
) -> Iterator[_Team]:
    started = _start(tmp_path, handbook, provider[0], reranker[0])
    with started.client:
        yield started


@pytest.fixture
def model(reranker: tuple[str, _Model]) -> _Model:
    return reranker[1]


QUERY = "release marker or front desk"  # The fused order puts Restore first.


def test_the_reranker_decides_which_section_comes_first(team: _Team, model: _Model) -> None:
    found = team.ask(QUERY)
    assert found["reranked"] is True
    assert found["matches"][0]["heading"] == "Cafeteria"
    assert model.seen[0]["model"] == "synthetic-reranker"
    assert model.seen[0]["query"] == QUERY


@pytest.mark.parametrize(
    "reply",
    [
        {"results": []},
        {"results": [{"index": 0, "relevance_score": 1}, {"index": 0, "relevance_score": 2}]},
        {"results": [{"index": 0, "relevance_score": 1}, {"index": True, "relevance_score": 2}]},
        {"results": [{"index": 0, "relevance_score": 1}, {"index": 1, "relevance_score": "2"}]},
        {"results": [{"index": 0, "relevance_score": 1}, {"index": 1, "relevance_score": 1e999}]},
        {"results": [{"index": 0, "relevance_score": 1}, {"index": 1, "relevance_score": 10**400}]},
    ],
)
def test_a_bad_answer_keeps_the_fused_order_and_pauses_the_model(
    team: _Team, model: _Model, reply: dict[str, Any]
) -> None:
    model.reply = reply
    for _ in range(2):
        found = team.ask(QUERY)
        assert found["reranked"] is False
        assert found["mode"] == "hybrid"
        assert found["matches"][0]["heading"] == "Restore"
    assert len(model.seen) == 1


def test_a_slow_reranker_is_not_waited_for(
    team: _Team, model: _Model, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(rerank, "DEADLINE", 0.2)
    model.wait = 1.0
    found = team.ask(QUERY)
    assert found["reranked"] is False
    assert found["matches"][0]["heading"] == "Restore"


def test_an_incident_key_stays_first_and_a_bare_key_needs_no_model(
    tmp_path: Path,
    handbook: tuple[Path, str],
    provider: tuple[str, list[str], list[int]],
    reranker: tuple[str, _Model],
) -> None:
    root, _ = handbook
    (root / "Guide.md").write_text(
        "# Outage\nOPS-142 was a failed release.\n# Cafeteria\nAsk about lunch.\n",
        encoding="utf-8",
    )
    git(root, "add", "Guide.md")
    git(root, "commit", "-qm", "Add an incident")
    endpoint, model = reranker
    team = _start(tmp_path, (root, git(root, "rev-parse", "HEAD")), provider[0], endpoint)
    with team.client:
        assert team.ask("OPS-142")["matches"][0]["heading"] == "Outage"
        assert model.seen == []
        found = team.ask("lunch during OPS-142")
    assert found["reranked"] is True
    assert found["matches"][0]["heading"] == "Outage"


def test_a_credential_in_the_question_never_reaches_the_reranker(
    team: _Team, model: _Model
) -> None:
    assert team.ask("release desk ghp_" + "a" * 36)["reranked"] is False
    assert model.seen == []


def test_a_pasted_paragraph_keeps_the_fused_order(team: _Team, model: _Model) -> None:
    assert team.ask(QUERY.ljust(301, "."))["reranked"] is False
    assert model.seen == []
    assert team.ask(QUERY.ljust(300, "."))["reranked"] is True


NOTES = ("Release marker is on the board", "The front desk serves lunch", "Lunch vouchers expired")


@pytest.fixture
def notes(
    tmp_path: Path,
    handbook: tuple[Path, str],
    provider: tuple[str, list[str], list[int]],
    reranker: tuple[str, _Model],
) -> Iterator[_Team]:
    path, env = configure(tmp_path, handbook, provider[0])
    body = json.loads(path.read_text(encoding="utf-8"))
    del body["handbooks"], body["handbook_embedding"]
    embedding = {"endpoint": provider[0], "model": "synthetic-semantic-v1", "dimension": 2}
    body["note_embedding"] = embedding
    body["note_reranker"] = {"endpoint": reranker[0], "model": "synthetic-reranker"}
    path.write_text(json.dumps(body), encoding="utf-8")
    with TestClient(build_team_app(TeamMemory.from_file(path, env))) as client:
        for text in NOTES:
            reply = client.post(
                "/v1/spaces/alpha/remember", headers=headers(env, "W"), json={"text": text}
            )
            assert reply.status_code == 201
        yield _Team(client, env)


def _notes(team: _Team, query: str, limit: int = 1) -> dict[str, Any]:
    reply = team.client.post(
        "/v1/spaces/alpha/recall",
        headers=headers(team.env, "R"),
        json={"query": query, "limit": limit},
    )
    assert reply.status_code == 200
    found: dict[str, Any] = reply.json()
    return found


def test_note_reranking_brings_up_a_note_from_below_the_limit(notes: _Team, model: _Model) -> None:
    found = _notes(notes, "release marker board")
    assert (found["mode"], found["reranked"]) == ("hybrid", True)
    assert len(found["memories"]) == 1
    # One request, with every candidate although one note was asked for.
    assert [sorted(request["documents"]) for request in model.seen] == [sorted(NOTES)]
    model.reply = {"results": [{"index": i, "relevance_score": i} for i in range(3)]}
    last = model.seen[0]["documents"][-1]
    ranked = [row["text"] for row in _notes(notes, "release marker board", 3)["memories"]]
    assert ranked.index(last) < 2
    assert sorted(ranked) == sorted(NOTES)


def test_notes_keep_the_fused_order_without_an_answer(notes: _Team, model: _Model) -> None:
    model.reply = {"results": []}
    found = _notes(notes, "release marker board")
    assert found["reranked"] is False
    assert [row["text"] for row in found["memories"]] == [NOTES[0]]


def test_a_note_search_by_words_alone_is_not_reranked(
    notes: _Team, model: _Model, provider: tuple[str, list[str], list[int]]
) -> None:
    provider[2][0] = 503
    found = _notes(notes, "release marker board")
    assert (found["mode"], found["reranked"]) == ("lexical_only", False)
    assert model.seen == []


def test_a_note_reranker_needs_a_note_model_and_loopback(
    tmp_path: Path, handbook: tuple[Path, str]
) -> None:
    path, env = configure(tmp_path, handbook, "http://127.0.0.1:9/v1")
    body = json.loads(path.read_text(encoding="utf-8"))
    body["note_reranker"] = {"endpoint": "http://10.0.0.1:9/v1", "model": "m"}
    path.write_text(json.dumps(body), encoding="utf-8")
    with pytest.raises(ValueError, match="needs a note embedding model"):
        TeamMemory.from_file(path, env)
    embedding = {"endpoint": "http://127.0.0.1:9/v1", "model": "m", "dimension": 2}
    body["note_embedding"] = embedding
    path.write_text(json.dumps(body), encoding="utf-8")
    with pytest.raises(ValueError, match="loopback"):
        TeamMemory.from_file(path, env)


def test_only_a_loopback_reranker_with_a_handbook_is_accepted(
    tmp_path: Path, handbook: tuple[Path, str]
) -> None:
    with pytest.raises(ValueError, match="loopback"):
        _start(tmp_path, handbook, "http://127.0.0.1:9/v1", "http://10.0.0.1:9/v1")
    path, env = configure(tmp_path, handbook, "http://127.0.0.1:9/v1")
    body = json.loads(path.read_text(encoding="utf-8"))
    del body["handbooks"], body["handbook_embedding"]
    body["handbook_reranker"] = {"endpoint": "http://127.0.0.1:9/v1", "model": "m"}
    path.write_text(json.dumps(body), encoding="utf-8")
    with pytest.raises(ValueError, match="needs handbook sources"):
        TeamMemory.from_file(path, env)
