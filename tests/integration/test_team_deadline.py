"""One deadline covers a whole team recall, and a wait for a model blocks nobody else."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from starlette.testclient import TestClient

from morgan_brain.surfaces.team_memory import TeamMemory, build_team_app
from tests.integration.test_team_handbook import configure, handbook, headers

__all__ = ["handbook"]  # Shared fixture.

SECONDS = 1.0


@dataclass
class _Models:
    """Embeddings and reranking on one loopback server, each as slow as the test asks."""

    endpoint: str = ""
    embedding_wait: float = 0.0
    rerank_wait: float = 0.0
    paths: list[str] = field(default_factory=list)

    def answer(self, path: str, request: dict[str, Any]) -> dict[str, Any]:
        self.paths.append(path)
        if path.endswith("/rerank"):
            time.sleep(self.rerank_wait)
            count = len(request["documents"])
            return {"results": [{"index": i, "relevance_score": i} for i in range(count)]}
        time.sleep(self.embedding_wait)
        count = len(request["input"])
        return {"data": [{"index": i, "embedding": [1.0, 0.5]} for i in range(count)]}


@pytest.fixture
def models() -> Iterator[_Models]:
    state = _Models()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            body = json.dumps(state.answer(self.path, request)).encode()
            try:
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except OSError:  # The caller stopped waiting.
                pass

        def log_message(self, format: str, *args: object) -> None:
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        state.endpoint = f"http://127.0.0.1:{server.server_port}/v1"
        yield state
        server.shutdown()


@dataclass
class _Team:
    http: TestClient
    env: dict[str, str]

    def remember(self, text: str, **extra: str) -> tuple[int, dict[str, Any]]:
        return self._post("remember", "W", {"text": text, **extra})

    def recall(self, query: str) -> tuple[float, dict[str, Any]]:
        started = time.monotonic()
        status, found = self._post("recall", "R", {"query": query})
        assert status == 200, found
        return time.monotonic() - started, found

    def _post(self, operation: str, key: str, body: dict[str, str]) -> tuple[int, dict[str, Any]]:
        reply = self.http.post(
            f"/v1/spaces/alpha/{operation}", json=body, headers=headers(self.env, key)
        )
        return reply.status_code, reply.json()


@pytest.fixture
def team(tmp_path: Path, handbook: tuple[Path, str], models: _Models) -> Iterator[_Team]:
    path, env = configure(tmp_path, handbook, models.endpoint)
    body = json.loads(path.read_text(encoding="utf-8"))
    model = {"endpoint": models.endpoint, "model": "synthetic"}
    body |= {
        "note_embedding": model | {"dimension": 2},
        "handbook_reranker": model,
        "recall_deadline_seconds": SECONDS,
    }
    path.write_text(json.dumps(body), encoding="utf-8")
    with TestClient(build_team_app(TeamMemory.from_file(path, env))) as http:
        yield _Team(http, env)


def test_slow_models_and_slow_writes_leave_a_useful_answer_in_time(
    team: _Team, models: _Models
) -> None:
    assert team.remember("The release marker is kept for a week")[0] == 201
    models.embedding_wait = models.rerank_wait = 3
    with ThreadPoolExecutor(max_workers=2) as pool:
        writes = [pool.submit(team.remember, f"slow write {i}") for i in range(2)]
        time.sleep(0.2)
        elapsed, found = team.recall("release marker")
        assert elapsed < SECONDS + 0.5
        assert not any(write.done() for write in writes)
        assert all(write.result()[0] == 201 for write in writes)
    assert found["mode"] == found["handbook"]["mode"] == "lexical_only"
    assert found["handbook"]["reranked"] is False
    assert [row["text"] for row in found["memories"]] == ["The release marker is kept for a week"]
    assert found["handbook"]["matches"][0]["heading"] == "Restore"


def test_a_reranker_cut_short_by_the_deadline_is_asked_again(team: _Team, models: _Models) -> None:
    team.recall("release or lunch")  # Prepares the handbook index.
    models.rerank_wait = 3
    elapsed, found = team.recall("release or lunch")
    assert elapsed < SECONDS + 0.5
    assert (found["handbook"]["mode"], found["handbook"]["reranked"]) == ("hybrid", False)
    models.rerank_wait = 0
    assert team.recall("release or lunch")[1]["handbook"]["reranked"] is True


def test_one_delivery_sent_twice_at_once_is_stored_once(team: _Team, models: _Models) -> None:
    models.embedding_wait = 0.3
    with ThreadPoolExecutor(max_workers=4) as pool:
        same = [
            pool.submit(team.remember, "The marker moved", request_id="delivery-1")
            for _ in range(3)
        ]
        other = pool.submit(team.remember, "Another text", request_id="delivery-1")
        replies = [write.result() for write in same]
        statuses = {status for status, _ in replies} | {other.result()[0]}
    ids = {reply["memory_id"] for status, reply in replies if status == 201}
    if other.result()[0] == 201:  # It was stored first: every other text is the conflict.
        assert {status for status, _ in replies} == {409}
    else:
        assert (len(ids), statuses) == (1, {201, 409})
        assert [status for status, _ in replies] == [201] * 3
