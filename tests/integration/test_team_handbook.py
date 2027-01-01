"""Git evidence and local model retrieval through the existing team access boundary."""

from __future__ import annotations

import json
import secrets
import subprocess
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from starlette.testclient import TestClient

from morgan_brain.slack_team import _render_results
from morgan_brain.surfaces import team_models
from morgan_brain.surfaces.team_memory import TeamMemory, build_team_app
from morgan_brain.team_handbook import (
    MAX_CHUNKS,
    MAX_FILES,
    HandbookEmbedding,
    HandbookSource,
    load_handbooks,
)


def git(root: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(root), *args], text=True, stderr=subprocess.PIPE
    ).strip()


@pytest.fixture
def handbook(tmp_path: Path) -> tuple[Path, str]:
    root = tmp_path / "handbook"
    root.mkdir()
    git(root, "init", "-q")
    git(root, "config", "user.name", "Synthetic Test")
    git(root, "config", "user.email", "test@example.test")
    (root / "Guide.md").write_text(
        "# Restore\nRollback uses the previous release marker.\n"
        "# Cafeteria\nAsk at the front desk for lunch vouchers.\n",
        encoding="utf-8",
    )
    git(root, "add", "Guide.md")
    git(root, "commit", "-qm", "pin handbook")
    return root, git(root, "rev-parse", "HEAD")


@pytest.fixture
def provider() -> Iterator[tuple[str, list[str], list[int]]]:
    seen: list[str] = []
    status = [200]

    def vector(text: str) -> list[int]:
        if status[0] == 206:
            return [10**400, 1]
        return [0, 1] if "Cafeteria" in text else [1, 0]

    class Embeddings(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert self.path == "/v1/embeddings"
            assert request["model"] == "synthetic-semantic-v1"
            assert self.headers.get("Authorization") is None
            texts = request["input"]
            seen.extend(texts)
            body = json.dumps(
                {
                    "data": [
                        {
                            "index": 0 if status[0] == 207 else i,
                            "embedding": vector(text),
                        }
                        for i, text in enumerate(texts)
                    ][::-1]
                }
            ).encode()
            self.send_response(status[0])
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with ThreadingHTTPServer(("127.0.0.1", 0), Embeddings) as model:
        worker = threading.Thread(target=model.serve_forever, daemon=True)
        worker.start()
        try:
            yield f"http://127.0.0.1:{model.server_port}/v1", seen, status
        finally:
            model.shutdown()
            worker.join(timeout=2)


def configure(tmp: Path, handbook: tuple[Path, str], endpoint: str) -> tuple[Path, dict[str, str]]:
    root, revision = handbook
    env = {f"MORGAN_TEAM_KEY_{name}": secrets.token_urlsafe(32) for name in ("R", "W", "B")}
    body: dict[str, Any] = {
        "version": 1,
        "data_dir": str(tmp / "storage"),
        "spaces": ["alpha", "beta"],
        "agents": {
            "reader": {"token_env": "MORGAN_TEAM_KEY_R", "grants": {"alpha": ["read"]}},
            "writer": {"token_env": "MORGAN_TEAM_KEY_W", "grants": {"alpha": ["write"]}},
            "other": {"token_env": "MORGAN_TEAM_KEY_B", "grants": {"beta": ["read"]}},
        },
        "handbook_embedding": {"endpoint": endpoint, "model": "synthetic-semantic-v1"},
        "handbooks": {
            "alpha": [
                {
                    "name": "runbook",
                    "checkout": str(root),
                    "commit": revision,
                    "files": ["Guide.md"],
                }
            ]
        },
    }
    path = tmp / "team.json"
    path.write_text(json.dumps(body), encoding="utf-8")
    return path, env


def headers(env: dict[str, str], agent: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {env[f'MORGAN_TEAM_KEY_{agent}']}"}


async def test_reload_reuses_only_the_same_validated_handbook_and_models(
    tmp_path: Path, handbook: tuple[Path, str]
) -> None:
    cfg, env = configure(tmp_path, handbook, "http://127.0.0.1:1/v1")
    app = build_team_app(TeamMemory.from_file(cfg, env))
    body = json.loads(cfg.read_text(encoding="utf-8"))
    with patch.object(team_models, "HandbookIndex", wraps=team_models.HandbookIndex) as build:
        body["agents"]["reader"]["grants"] = {"beta": ["read"]}
        cfg.write_text(json.dumps(body), encoding="utf-8")
        assert await app.state.reload(cfg, env)
        build.assert_not_called()

        root, _ = handbook
        git(root, "commit", "--allow-empty", "-qm", "same text, different pin")
        body["handbooks"]["alpha"][0]["commit"] = git(root, "rev-parse", "HEAD")
        cfg.write_text(json.dumps(body), encoding="utf-8")
        assert await app.state.reload(cfg, env)
        build.assert_called_once()

        body["handbook_reranker"] = {"endpoint": "http://127.0.0.1:2/v1", "model": "rank"}
        cfg.write_text(json.dumps(body), encoding="utf-8")
        assert await app.state.reload(cfg, env)
        assert build.call_count == 2

        root.rename(tmp_path / "offline")
        assert not await app.state.reload(cfg, env)


def test_same_recall_cites_handbook_and_preserves_acl(
    tmp_path: Path,
    handbook: tuple[Path, str],
    provider: tuple[str, list[str], list[int]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    endpoint, seen, status = provider
    root, commit = handbook
    (root / "Guide.md").write_text("# Uncommitted draft", encoding="utf-8")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("NO_PROXY", "")
    cfg, env = configure(tmp_path, handbook, endpoint)
    service = TeamMemory.from_file(cfg, env)
    with TestClient(build_team_app(service)) as client:
        assert seen == []
        recall = "/v1/spaces/alpha/recall"
        query = {"query": "undo deploy", "limit": 1}  # No shared terms with the desired section.
        assert client.post(recall, json=query, headers=headers(env, "B")).status_code == 403
        assert client.post(recall, json=query, headers=headers(env, "W")).status_code == 403
        other = client.post("/v1/spaces/beta/recall", json=query, headers=headers(env, "B"))
        assert other.json() == {"space": "beta", "memories": []}
        assert seen == []  # Denials and unrelated spaces never reach the embedder.
        saved = client.post(
            "/v1/spaces/alpha/remember",
            json={"text": "undo deploy is reserved for the release captain"},
            headers=headers(env, "W"),
        )
        assert saved.status_code == 201
        found = client.post(recall, json=query, headers=headers(env, "R"))
        assert found.status_code == 200, found.text
        response = found.json()
        assert response["memories"][0]["memory_id"] == saved.json()["memory_id"]
        assert response["handbook"] == {
            "mode": "hybrid",
            "matches": [
                {
                    "source": "runbook",
                    "commit": commit,
                    "path": "Guide.md",
                    "heading": "Restore",
                    "first_line": 1,
                    "last_line": 2,
                    "text": "# Restore\nRollback uses the previous release marker.",
                }
            ],
        }
        assert f"Guide.md:1-2 @ {commit[:12]}" in _render_results(response)[1]
        assert len(seen) == 3
        assert seen[-1] == "undo deploy"

        status[0] = 401
        fallback = client.post(
            recall, json={"query": "release", "limit": 1}, headers=headers(env, "R")
        )
        assert fallback.json()["handbook"]["mode"] == "lexical_only"
        assert fallback.json()["handbook"]["matches"][0]["heading"] == "Restore"
        assert fallback.json()["memories"][0]["memory_id"] == saved.json()["memory_id"]


def test_model_off_on_first_recall_keeps_lexical_lookup(
    tmp_path: Path,
    handbook: tuple[Path, str],
    provider: tuple[str, list[str], list[int]],
) -> None:
    endpoint, seen, status = provider
    status[0] = 401
    cfg, env = configure(tmp_path, handbook, endpoint)
    with TestClient(build_team_app(TeamMemory.from_file(cfg, env))) as client:
        assert seen == []
        found = client.post(
            "/v1/spaces/alpha/recall", headers=headers(env, "R"), json={"query": "vouchers"}
        )
    assert found.json()["handbook"]["mode"] == "lexical_only"
    assert found.json()["handbook"]["matches"][0]["heading"] == "Cafeteria"
    assert len(seen) == 2


@pytest.mark.parametrize("file", ["../Guide.md", "missing.md", "Guide.*", "Guide.md/other.md"])
def test_snapshot_does_not_accept_globs_traversal_or_missing_paths(
    handbook: tuple[Path, str], file: str
) -> None:
    root, revision = handbook
    with pytest.raises(ValueError):
        load_handbooks(
            [HandbookSource(name="runbook", checkout=str(root), commit=revision, files=[file])]
        )


def test_snapshot_rejects_nonregular_file_and_mutable_ref(handbook: tuple[Path, str]) -> None:
    root, _ = handbook
    (root / "Alias.md").symlink_to("Guide.md")
    git(root, "add", "Alias.md")
    git(root, "commit", "-qm", "add symlink")
    for rev in ("HEAD", git(root, "rev-parse", "HEAD")):
        with pytest.raises(ValueError):
            load_handbooks(
                [HandbookSource(name="runbook", checkout=str(root), commit=rev, files=["Alias.md"])]
            )


@pytest.mark.parametrize(
    "url",
    [
        "https://example.test/v1",
        "http://localhost:1234/v1",
        "http://127.0.0.1:85/v1?q=1",
        "http://127.0.0.1:85/v1#fragment",
        "http://operator@127.0.0.1:85/v1",
        "http://127.0.0.1:85/v1/",
        "http://[::1]:0/v1",
    ],
)
def test_provider_is_explicit_loopback_only(url: str) -> None:
    with pytest.raises(ValueError):
        HandbookEmbedding(endpoint=url, model="baseline").local_endpoint()


@pytest.mark.parametrize("url", ["http://127.0.0.1:85/v1", "http://[::1]:8082/v1"])
def test_canonical_loopback_urls_are_supported(url: str) -> None:
    assert HandbookEmbedding(endpoint=url, model="baseline").local_endpoint() == url


def test_exact_ticket_survives_semantic_and_lexical_distractors(
    tmp_path: Path,
    handbook: tuple[Path, str],
    provider: tuple[str, list[str], list[int]],
) -> None:
    endpoint, seen, status = provider
    root, _ = handbook
    (root / "Guide.md").write_text(
        "# OPS-1420\nOld gateway packet loss report.\n# Cafeteria OPS-142\nPage on call.\n",
        encoding="utf-8",
    )
    git(root, "add", "Guide.md")
    git(root, "commit", "-qm", "competing incident numbers")
    cfg, env = configure(tmp_path, (root, git(root, "rev-parse", "HEAD")), endpoint)
    query = {"query": "ops-142 old gateway packet loss report", "limit": 1}
    with TestClient(build_team_app(TeamMemory.from_file(cfg, env))) as client:
        for code, mode in [(200, "hybrid"), (401, "lexical_only")]:
            status[0] = code
            result = client.post(
                "/v1/spaces/alpha/recall", headers=headers(env, "R"), json=query
            ).json()["handbook"]
            assert result["mode"] == mode
            assert result["matches"][0]["heading"] == "Cafeteria OPS-142"
        for lookup, expected in [("OPS-9999", []), ("OPS-1420", ["OPS-1420"])]:
            response = client.post(
                "/v1/spaces/alpha/recall", headers=headers(env, "R"), json={"query": lookup}
            ).json()
            assert [hit["heading"] for hit in response["handbook"]["matches"]] == expected
    assert seen.count(query["query"]) == 2


def test_git_citations_count_only_lf(
    handbook: tuple[Path, str],
) -> None:
    root, _ = handbook
    (root / "Guide.md").write_text(
        "# Intro\nOne line with a Unicode separator\u2028but no Git newline.\n"
        "# Restart\nStart again.\n",
        encoding="utf-8",
    )
    git(root, "add", "Guide.md")
    git(root, "commit", "-qm", "Git line numbering")
    chunks = load_handbooks(
        [
            HandbookSource(
                name="runbook",
                checkout=str(root),
                commit=git(root, "rev-parse", "HEAD"),
                files=["Guide.md"],
            )
        ]
    )
    assert [(chunk.first_line, chunk.last_line) for chunk in chunks] == [(1, 2), (3, 4)]
    assert "\u2028" in chunks[0].text


@pytest.mark.parametrize("already_prepared", [False, True])
def test_bad_model_numbers_do_not_hide_notes(
    tmp_path: Path,
    handbook: tuple[Path, str],
    provider: tuple[str, list[str], list[int]],
    already_prepared: bool,
) -> None:
    endpoint, seen, status = provider
    cfg, env = configure(tmp_path, handbook, endpoint)
    with TestClient(build_team_app(TeamMemory.from_file(cfg, env))) as client:
        lookup = {"query": "release"}
        recall = "/v1/spaces/alpha/recall"
        saved = client.post(
            "/v1/spaces/alpha/remember",
            headers=headers(env, "W"),
            json={"text": "release owner is the duty captain"},
        )
        assert seen == []
        if already_prepared:
            assert (
                client.post(recall, headers=headers(env, "R"), json=lookup).json()["handbook"][
                    "mode"
                ]
                == "hybrid"
            )
        status[0] = 206  # A syntactically valid JSON integer too large for a vector.
        response = client.post(recall, headers=headers(env, "R"), json=lookup)
        assert response.status_code == 200
        returned = response.json()
        assert returned["handbook"]["mode"] == "lexical_only"
        assert returned["handbook"]["matches"][0]["heading"] == "Restore"
        assert returned["memories"][0]["memory_id"] == saved.json()["memory_id"]


def test_retryable_outage_does_not_hold_the_note_lock(
    tmp_path: Path,
    handbook: tuple[Path, str],
    provider: tuple[str, list[str], list[int]],
) -> None:
    endpoint, seen, status = provider
    cfg, env = configure(tmp_path, handbook, endpoint)
    with TestClient(build_team_app(TeamMemory.from_file(cfg, env))) as client:
        recall = "/v1/spaces/alpha/recall"
        lookup = {"query": "release"}
        assert (
            client.post(recall, headers=headers(env, "R"), json=lookup).json()["handbook"]["mode"]
            == "hybrid"
        )
        status[0] = 503
        with ThreadPoolExecutor(max_workers=1) as pool:
            started = time.monotonic()
            pending = pool.submit(client.post, recall, headers=headers(env, "R"), json=lookup)
            while len(seen) <= 3 and time.monotonic() - started < 1:
                time.sleep(0.01)
            assert len(seen) > 3
            saved = client.post(
                "/v1/spaces/alpha/remember",
                headers=headers(env, "W"),
                json={"text": "concurrent release note"},
            )
            assert saved.status_code == 201
            second = client.post(recall, headers=headers(env, "R"), json=lookup).json()
            assert second["handbook"]["mode"] == "lexical_only"
            assert second["memories"][0]["memory_id"] == saved.json()["memory_id"]
            assert not pending.done()
            response = pending.result(timeout=5)
            assert time.monotonic() - started < 5
            assert response.status_code == 200
            assert response.json()["handbook"]["mode"] == "lexical_only"


def test_code_fences_do_not_create_citation_headings(handbook: tuple[Path, str]) -> None:
    root, _ = handbook
    (root / "Guide.md").write_text(
        "# Restore\n````shell\n# not a heading\n```\n"
        "# still not a heading\n~~~~\n````\n"
        "~~~text\n# another comment\n~~~\n# Verify\nCheck the marker.\n",
        encoding="utf-8",
    )
    git(root, "add", "Guide.md")
    git(root, "commit", "-qm", "Markdown fences")
    chunks = load_handbooks(
        [
            HandbookSource(
                name="runbook",
                checkout=str(root),
                commit=git(root, "rev-parse", "HEAD"),
                files=["Guide.md"],
            )
        ]
    )
    assert [(c.heading, c.first_line, c.last_line) for c in chunks] == [
        ("Restore", 1, 10),
        ("Verify", 11, 12),
    ]


def test_team_handbook_section_limit_from_pinned_git(
    tmp_path: Path,
    handbook: tuple[Path, str],
    provider: tuple[str, list[str], list[int]],
) -> None:
    endpoint, seen, _ = provider
    root, _ = handbook
    # One file cannot hold the whole budget, so the count must run across files.
    half = MAX_CHUNKS // 2
    for sections in (MAX_CHUNKS, MAX_CHUNKS + 1):
        for name, count in (("Guide.md", half), ("More.md", sections - half)):
            (root / name).write_text(
                "".join(f"# Section {i}\nBody.\n" for i in range(count)), encoding="utf-8"
            )
        git(root, "add", "Guide.md", "More.md")
        git(root, "commit", "-qm", f"Pin {sections} sections")
        cfg, env = configure(tmp_path, (root, git(root, "rev-parse", "HEAD")), endpoint)
        body = json.loads(cfg.read_text(encoding="utf-8"))
        body["handbooks"]["alpha"][0]["files"] = ["Guide.md", "More.md"]
        cfg.write_text(json.dumps(body), encoding="utf-8")
        if sections == MAX_CHUNKS:
            TeamMemory.from_file(cfg, env)
        else:
            with pytest.raises(ValueError, match="too many sections"):
                TeamMemory.from_file(cfg, env)
    assert seen == []


def test_team_handbook_file_limit_counts_every_space(
    tmp_path: Path,
    handbook: tuple[Path, str],
    provider: tuple[str, list[str], list[int]],
) -> None:
    endpoint, _, _ = provider
    root, _ = handbook
    names = [f"Page{i}.md" for i in range(MAX_FILES)]
    for name in names:
        (root / name).write_text(f"# {name}\nBody.\n", encoding="utf-8")
    git(root, "add", "--", ".")
    git(root, "commit", "-qm", "Pin the largest file list")
    cfg, env = configure(tmp_path, (root, git(root, "rev-parse", "HEAD")), endpoint)
    body = json.loads(cfg.read_text(encoding="utf-8"))
    source = body["handbooks"]["alpha"][0]
    source["files"] = names
    cfg.write_text(json.dumps(body), encoding="utf-8")
    TeamMemory.from_file(cfg, env)
    body["handbooks"]["beta"] = [source | {"files": ["Guide.md"]}]
    cfg.write_text(json.dumps(body), encoding="utf-8")
    with pytest.raises(ValueError, match=f"between 1 and {MAX_FILES} total"):
        TeamMemory.from_file(cfg, env)


def test_duplicate_provider_rows_fall_back_without_hiding_notes(
    tmp_path: Path,
    handbook: tuple[Path, str],
    provider: tuple[str, list[str], list[int]],
) -> None:
    endpoint, seen, status = provider
    cfg, env = configure(tmp_path, handbook, endpoint)
    with TestClient(build_team_app(TeamMemory.from_file(cfg, env))) as client:
        saved = client.post(
            "/v1/spaces/alpha/remember",
            headers=headers(env, "W"),
            json={"text": "release owner is the duty captain"},
        )
        status[0] = 207  # Two response rows have the same input index.
        response = client.post(
            "/v1/spaces/alpha/recall",
            headers=headers(env, "R"),
            json={"query": "release"},
        )
        assert response.status_code == 200
        result = response.json()
        assert len(seen) == 2  # Cold batch rejected before any query embedding.
        assert result["handbook"]["mode"] == "lexical_only"
        assert result["handbook"]["matches"][0]["heading"] == "Restore"
        assert result["memories"][0]["memory_id"] == saved.json()["memory_id"]


def test_a_slow_model_still_finishes_the_handbook_index(
    tmp_path: Path, handbook: tuple[Path, str]
) -> None:
    """A tenth of a second a section: a busy CPU, not a broken model."""

    class Slow(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            texts = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["input"]
            time.sleep(0.1 * len(texts))
            body = json.dumps(
                {"data": [{"index": i, "embedding": [1, 0]} for i in range(len(texts))]}
            ).encode()
            try:
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except OSError:  # The caller stopped waiting.
                pass

    root, _ = handbook
    (root / "Guide.md").write_text(
        "".join(f"# Section {i}\nBody.\n" for i in range(16)), encoding="utf-8"
    )
    git(root, "add", "Guide.md")
    git(root, "commit", "-qm", "Pin 16 sections")
    with ThreadingHTTPServer(("127.0.0.1", 0), Slow) as model:
        threading.Thread(target=model.serve_forever, daemon=True).start()
        cfg, env = configure(
            tmp_path,
            (root, git(root, "rev-parse", "HEAD")),
            f"http://127.0.0.1:{model.server_port}/v1",
        )
        with TestClient(build_team_app(TeamMemory.from_file(cfg, env))) as client:
            found = client.post(
                "/v1/spaces/alpha/recall", headers=headers(env, "R"), json={"query": "body"}
            ).json()
        model.shutdown()
    assert found["handbook"]["mode"] == "hybrid"


def test_decisions_are_listed_and_dated_through_the_access_boundary(
    tmp_path: Path,
    handbook: tuple[Path, str],
    provider: tuple[str, list[str], list[int]],
) -> None:
    root, _ = handbook
    header = "---\ndecision: {}\nstatus: accepted\neffective: {}\nsupersedes: {}\n---\n"
    pages = [("DEC-1", "2026-03-01", ""), ("DEC-2", "2026-05-01", "DEC-1")]
    for name, effective, old in pages:
        (root / f"{name}.md").write_text(
            header.format(name, effective, old) + f"# Review rule {name}\nReview by two people.\n",
            encoding="utf-8",
        )
    git(root, "add", ".")
    git(root, "commit", "-qm", "Two decisions")
    cfg, env = configure(tmp_path, (root, git(root, "rev-parse", "HEAD")), provider[0])
    body = json.loads(cfg.read_text(encoding="utf-8"))
    body["handbooks"]["alpha"][0]["files"] += ["DEC-1.md", "DEC-2.md"]
    cfg.write_text(json.dumps(body), encoding="utf-8")
    alpha, beta = "/v1/spaces/alpha/", "/v1/spaces/beta/"
    with TestClient(build_team_app(TeamMemory.from_file(cfg, env))) as client:
        for denied in ("W", "B"):
            reply = client.post(alpha + "decisions", json={}, headers=headers(env, denied))
            assert reply.status_code == 403
        reply = client.post(beta + "decisions", json={}, headers=headers(env, "B"))
        assert (reply.status_code, reply.json()) == (404, {"error": "no_handbook"})
        for limit in (0, 21, "3"):
            reply = client.post(
                alpha + "decisions", json={"limit": limit}, headers=headers(env, "R")
            )
            assert reply.status_code == 400
        listed = client.post(alpha + "decisions", json={}, headers=headers(env, "R")).json()
        assert [row["decision"] for row in listed["decisions"]] == ["DEC-2", "DEC-1"]
        assert listed["decisions"][0]["title"] == "Review rule DEC-2"

        query = {"query": "review rule", "as_of": "2026-04-01T00:00:00Z"}
        past = client.post(alpha + "recall", json=query, headers=headers(env, "R")).json()
        assert {row["path"] for row in past["handbook"]["matches"]} == {"DEC-1.md"}
        assert past["handbook"]["withheld_documents"]["no_decision_metadata"] == 1
        now = client.post(
            alpha + "recall", json={"query": "review rule"}, headers=headers(env, "R")
        ).json()
        assert now["handbook"]["matches"][0]["path"] == "DEC-2.md"
