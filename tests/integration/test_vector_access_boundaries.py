"""Actual sqlite-vec and team routes, with disposable data and controlled embeddings."""

from __future__ import annotations

import json
import secrets
from pathlib import Path
from typing import Any

import httpx
import pytest

from morgan_brain.composition import build_memory_context
from morgan_brain.config import Settings
from morgan_brain.memory.store.db import open_db
from morgan_brain.memory.store.fts import FtsIndex
from morgan_brain.memory.store.vectors import SqliteVectorIndex, VectorRecord
from morgan_brain.models import Memory, MemoryQuery, Scope
from tests.integration.test_team_enterprise_config import (
    _deny,
    _deny_file,
    _reload,
    _serve,
)
from tests.integration.test_team_note_embeddings import Model, model

__all__ = ["model"]  # Shared deterministic loopback provider fixture.


async def test_vector_top_k_and_scores_are_invariant_to_other_users_and_projects(
    tmp_path: Path,
) -> None:
    conn = open_db(str(tmp_path / "vectors.db"))
    try:
        index = SqliteVectorIndex(conn, dim=4)
        for name, vector in (("first", [0.9, 0.3, 0, 0]), ("second", [0.7, 0.6, 0, 0])):
            await index.upsert(
                VectorRecord(id=name, user_id="alice", project="work", vector=vector)
            )

        async def ranked():
            return await index.search(user_id="alice", project="work", vector=[1, 0, 0, 0], top_k=2)

        baseline = await ranked()
        assert [h.id for h in baseline] == ["first", "second"]
        # All 96 forbidden candidates are closer than either permitted candidate.
        for user, project in (("bob", "work"), ("alice", "family"), ("alice", "personal")):
            for n in range(32):
                await index.upsert(
                    VectorRecord(
                        id=f"{user}-{project}-{n}",
                        user_id=user,
                        project=project,
                        vector=[1, 0, 0, 0],
                    )
                )
        assert await ranked() == baseline
        foreign = await index.search(
            user_id="charlie", project="work", vector=[1, 0, 0, 0], top_k=2
        )
        assert foreign == []
        assert conn.execute("SELECT count(*) FROM vec_items").fetchone()[0] == 98
    finally:
        conn.close()


async def test_local_gate_scopes_results_without_treating_labels_as_acl(tmp_path: Path) -> None:
    settings = Settings(data_dir=str(tmp_path / "memory"), embedding_backend="hash")
    ctx = build_memory_context(settings, trust_env=False)
    try:
        entries = [
            ("a-work", "alice", "work", Scope.PRIVATE),
            ("a-work-shared", "alice", "work", Scope.SHARED),
            ("a-personal", "alice", "personal", Scope.PRIVATE),
            ("a-family", "alice", "family", Scope.PRIVATE),
            ("a-product", "alice", "product", Scope.SHARED),
            ("b-work", "bob", "work", Scope.PRIVATE),
        ]
        for identity, user, project, scope in entries:
            await ctx.gate.store(
                Memory(
                    id=identity,
                    user_id=user,
                    project=project,
                    scope=scope,
                    content="Common synthetic release marker",
                )
            )
        request = MemoryQuery(user_id="alice", project="work", text="release marker", top_k=8)
        one = await ctx.gate.recall(request)
        assert {row.id for row in one.memories} == {"a-work", "a-work-shared"}
        assert all(row.user_id == "alice" and row.project == "work" for row in one.memories)
        both = await ctx.gate.recall(request.model_copy(update={"include_personal": True}))
        assert {row.id for row in both.memories} == {"a-work", "a-work-shared", "a-personal"}
        all_projects = await ctx.gate.recall(request.model_copy(update={"all_projects": True}))
        assert {r.id for r in all_projects.memories} == {entry[0] for entry in entries[:5]}
        assert (
            await ctx.gate.recall(request.model_copy(update={"user_id": "charlie"}))
        ).memories == []
        # The local gate scopes the caller-supplied owner, not an authenticated human grant.
        assert {
            r.id
            for r in (await ctx.gate.recall(request.model_copy(update={"user_id": "bob"}))).memories
        } == {"b-work"}
    finally:
        ctx.conn.close()


def test_shared_database_fts_returns_only_scope_but_corpus_stats_are_shared(tmp_path: Path) -> None:
    conn = open_db(str(tmp_path / "fts.db"))
    try:
        index = FtsIndex(conn)
        index.add("allowed-alpha", "alpha", user_id="alice", project="work")
        index.add("allowed-beta", "beta", user_id="alice", project="work")

        def rank() -> list[str]:
            return index.search("alpha beta", user_id="alice", project="work", top_k=2)

        # Document the limitation, not a security boundary: foreign-only writes change IDF.
        for n in range(10):
            index.add(f"foreign-beta-{n}", "beta", user_id="bob", project="work")
        assert rank() == ["allowed-alpha", "allowed-beta"]
        for n in range(40):
            index.add(f"foreign-alpha-{n}", "alpha", user_id="alice", project="family")
        assert rank() == ["allowed-beta", "allowed-alpha"]
        assert set(rank()) == {"allowed-alpha", "allowed-beta"}
    finally:
        conn.close()


def _vector(text: str) -> list[float]:
    # Distinct known near-neighbour scores; independent of natural-language quality.
    if text == "undo deploy" or text.startswith("Foreign"):
        return [1, 0, 0, 0, 0, 0, 0, 0]
    if text.startswith("Rollback"):
        return [0.9, 0.3, 0, 0, 0, 0, 0, 0]
    if text.startswith("Recovery"):
        return [0.7, 0.6, 0, 0, 0, 0, 0, 0]
    return [0, 1, 0, 0, 0, 0, 0, 0]


def test_team_hybrid_access_and_revocation_do_not_mix_contexts(
    tmp_path: Path,
    model: Model,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(model, "vector", _vector)
    names = ("writer", "reader", "family", "personal", "product")
    env = {f"MORGAN_TEAM_KEY_{name.upper()}": secrets.token_urlsafe(32) for name in names}
    root = tmp_path / "spaces"
    config, revocations = tmp_path / "team.json", _deny_file(tmp_path)
    _deny(revocations, [])
    data: dict[str, Any] = {
        "version": 1,
        "data_dir": str(root),
        "spaces": ["work", "family", "personal", "product"],
        "agents": {
            name: {"token_env": f"MORGAN_TEAM_KEY_{name.upper()}", "grants": {space: perms}}
            for name, space, perms in (
                ("writer", "work", ["read", "write"]),
                ("reader", "work", []),
                ("family", "family", ["read", "write"]),
                ("personal", "personal", ["read", "write"]),
                ("product", "product", ["write"]),
            )
        },
        "teams": {"work-readers": {"members": ["reader"], "grants": {"work": ["read"]}}},
        "note_embedding": {"endpoint": model.endpoint, "model": model.name, "dimension": 8},
    }
    data["agents"]["reader"]["grants"] = {}
    config.write_text(json.dumps(data), encoding="utf-8")
    log = tmp_path / "server.log"
    query = {"query": "undo deploy", "limit": 2}

    def auth(name: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {env[f'MORGAN_TEAM_KEY_{name.upper()}']}"}

    with (
        _serve(config, env, revocations=revocations) as (origin, process),
        httpx.Client(base_url=origin, trust_env=False, timeout=15) as api,
    ):

        def call(name: str, space: str, action: str, payload: dict[str, Any]):
            return api.post(f"/v1/spaces/{space}/{action}", headers=auth(name), json=payload)

        permitted = []
        for text in ("Rollback previous marker", "Recovery previous build"):
            reply = call("writer", "work", "remember", {"text": text})
            assert reply.status_code == 201
            permitted.append(reply.json()["memory_id"])
        before = call("reader", "work", "recall", query)
        assert before.status_code == 200 and before.json()["mode"] == "hybrid"
        assert [r["memory_id"] for r in before.json()["memories"]] == permitted
        foreign_ids = []
        for space in ("family", "personal", "product"):
            for n in range(6):
                reply = call(space, space, "remember", {"text": f"Foreign undo deploy {space} {n}"})
                assert reply.status_code == 201
                foreign_ids.append(reply.json()["memory_id"])
        after = call("reader", "work", "recall", query)
        assert after.content == before.content
        assert call("writer", "work", "recall", query).json() == before.json()
        assert len(list(root.glob("*/morgan.db"))) == 4
        # Exact evidence cannot escape the selected physical space either.
        source = call("reader", "work", "evidence", {"ids": foreign_ids[:1]})
        assert source.json()["records"] == [] and source.json()["missing_ids"] == foreign_ids[:1]

        asked = len(model.seen)
        for name, space, action, payload in (
            ("reader", "family", "recall", query),
            ("reader", "missing", "recall", query),
            ("reader", "work", "remember", {"text": "Denied write"}),
            ("product", "product", "recall", query),
            ("family", "work", "recall", query),
        ):
            denied = call(name, space, action, payload)
            assert (denied.status_code, denied.json()) == (403, {"error": "space_access_denied"})
        for payload in (
            {**query, "all_projects": True},
            {**query, "limit": 21},
            {**query, "limit": 0},
            {**query, "query": "x" * 4001},
            {**query, "user_id": "other"},
            {**query, "include_personal": True},
        ):
            assert call("reader", "work", "recall", payload).status_code == 400
        oversized = api.post(
            "/v1/spaces/work/recall",
            headers=auth("reader") | {"Content-Type": "application/json"},
            content=b" " * 65537,
        )
        assert oversized.status_code == 413
        assert len(model.seen) == asked

        # Remove inherited read grant; valid reload stops additional requests without data loss.
        data.pop("teams")
        data["agents"]["reader"]["grants"] = {"personal": ["read"]}
        config.write_text(json.dumps(data), encoding="utf-8")
        _reload(process, log, "team-memory.reloaded")
        assert call("reader", "work", "recall", query).status_code == 403
        now_personal = call("reader", "personal", "recall", query)
        assert now_personal.status_code == 200 and now_personal.json()["mode"] == "hybrid"
        assert all(
            "Foreign undo deploy personal" in r["text"] for r in now_personal.json()["memories"]
        )
        assert len(now_personal.json()["memories"]) == 2
        assert call("writer", "work", "recall", query).json() == before.json()
        # A valid deny-list update takes effect even when a mixed roster reload is invalid.
        data["version"] = 99
        config.write_text(json.dumps(data), encoding="utf-8")
        _deny(revocations, ["writer"])
        _reload(process, log, "team-memory.reload-refused")
        asked = len(model.seen)
        assert call("writer", "work", "recall", query).status_code == 401
        assert call("writer", "work", "remember", {"text": "Revoked"}).status_code == 401
        assert len(model.seen) == asked

    # Restart with the retained independent deny file and a newer valid reader grant.
    data["version"] = 1
    data["agents"]["reader"]["grants"] = {"work": ["read"]}
    config.write_text(json.dumps(data), encoding="utf-8")
    with (
        _serve(config, env, revocations=revocations) as (origin, _),
        httpx.Client(base_url=origin, trust_env=False, timeout=15) as api,
    ):
        retained = api.post("/v1/spaces/work/recall", headers=auth("reader"), json=query)
        assert retained.json() == before.json()
        assert (
            api.post("/v1/spaces/work/recall", headers=auth("writer"), json=query).status_code
            == 401
        )
        assert (
            api.post("/v1/spaces/family/recall", headers=auth("reader"), json=query).status_code
            == 403
        )


async def test_local_hybrid_rank_can_shift_without_disclosing_foreign_rows(
    tmp_path: Path,
    model: Model,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def vectors(text: str) -> list[float]:
        pairs = {"alpha": (0.9, 0.3), "beta": (0.7, 0.6)}
        return [*pairs.get(text, (1, 0)), 0, 0, 0, 0, 0, 0]

    monkeypatch.setattr(model, "vector", vectors)
    settings = Settings(
        data_dir=str(tmp_path / "local"),
        embedding_backend="provider",
        embedding_endpoint=model.endpoint,
        embedding_model=model.name,
        embedding_dim=8,
        embedding_query_prefix="",
    )
    ctx = build_memory_context(settings, trust_env=False)
    try:
        for identity, text in (("a", "alpha"), ("b", "beta"), ("c", "neutral")):
            await ctx.gate.store(Memory(id=identity, user_id="alice", project="work", content=text))
        query = MemoryQuery(user_id="alice", project="work", text="alpha beta", top_k=3)

        async def ranks() -> list[str]:
            found = await ctx.gate.recall(query)
            assert all(row.user_id == "alice" and row.project == "work" for row in found.memories)
            return [row.id for row in found.memories]

        for n in range(10):
            await ctx.gate.store(
                Memory(id=f"foreign-beta-{n}", user_id="bob", project="work", content="beta")
            )
        first = await ranks()
        for n in range(40):
            await ctx.gate.store(
                Memory(id=f"foreign-alpha-{n}", user_id="alice", project="family", content="alpha")
            )
        second = await ranks()
        assert first == ["a", "b", "c"]
        assert second == ["b", "a", "c"]
    finally:
        ctx.conn.close()
