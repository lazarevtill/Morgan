"""Deterministic checks for J, with synthetic sections and in-process providers."""

import asyncio
import hashlib
import json
import secrets
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import httpx
import structlog
from morgan_brain import team_handbook as h
from morgan_brain.surfaces import team_memory

observed = []


def check(got, expected):
    if got != expected:
        raise AssertionError((got, expected))
    observed.append(got)


def page(text, path="", space="a"):
    return h.Chunk(space, space * 40, path, "", 1, 1, text)


def lexical():
    # On CPython 3.12 these tie with sum(). A running += puts the second first.
    close = h._LexicalIndex((page("a b " + 8 * "c "), page(8 * "a " + "b c")))
    check(close.rank("c b a"), ([0, 1], [0, 0]))
    tied = h._LexicalIndex((page("quartz"),) * 12)
    check(tied.rank("QUARTZ"), (list(range(12)), [0] * 12))
    check(h._LexicalIndex(()).rank("IO-1"), ([], []))
    terms = h._LexicalIndex(
        (
            page("IO-1 io-1 IO-11 Stra\u00dfe", "Guide/Blue.md"),
            page("IO-11 \u03c3\u03c2", "Other.md"),
            page("io-1-suffix IO_1", "IO-2.md"),
        )
    )
    check(terms.rank("!._"), ([], [0, 0, 0]))
    check(terms.rank("STRASSE strasse"), ([0], [0, 0, 0]))
    check(terms.rank("\u03a3\u03a3"), ([1], [0, 0, 0]))
    check(terms.rank("blue"), ([0], [0, 0, 0]))
    check(terms.rank("io-1 IO-1 io-11 io-2")[1], [2, 1, 1])
    check(terms.rank("io-1")[1], [1, 0, 0])


async def grants(tmp):
    keys = {s: "MORGAN_TEAM_KEY_" + s.upper() for s in ("reader", "lead")}
    env = {k: secrets.token_urlsafe(32) for k in keys.values()}
    roster = {
        "version": 1,
        "data_dir": str(tmp / "store"),
        "spaces": ["a", "b"],
        "agents": {
            "reader": {"token_env": keys["reader"], "grants": {"a": ["write"]}},
            "lead": {"token_env": keys["lead"], "grants": {"b": ["read"]}},
        },
        "teams": {"crew": {"members": ["lead", "reader"], "grants": {"a": ["read"]}}},
    }
    path = tmp / "team.json"
    path.write_text(json.dumps(roster))
    rows = {
        s: (page(s + " IO-7", "guide.md", s), page(s + " backup", "mirror.md", s))
        for s in roster["spaces"]
    }
    model = Mock(
        embed_batch=AsyncMock(return_value=[[1, 0], [0, 1]]),
        embed=AsyncMock(return_value=[1, 1]),
    )
    reverse = Mock(order=AsyncMock(return_value=[1, 0]))
    indexes = {s: h.HandbookIndex(pages, model, reverse) for s, pages in rows.items()}
    service = team_memory.TeamMemory.from_file(path, env)
    service.handbooks.update(indexes)
    app = team_memory.build_team_app(service)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://local"
    ) as client:

        async def ask(agent, space, query, order, mode="hybrid"):
            before = len(model.mock_calls), len(reverse.mock_calls)
            response = await client.post(
                f"/v1/spaces/{space}/recall",
                headers={"Authorization": "Bearer " + env[keys[agent]]},
                json={"query": query, "limit": 8},
            )
            if order is None:
                check(
                    (response.status_code, response.json()), (403, {"error": "space_access_denied"})
                )
                check((len(model.mock_calls), len(reverse.mock_calls)), before)
                return
            handbook = {
                "matches": [rows[space][i].payload() for i in order],
                "mode": mode,
                "reranked": mode == "hybrid" and len(order) > 1,
            }
            check(response.status_code, 200)
            check(response.json(), {"space": space, "memories": [], "handbook": handbook})

        await ask("reader", "b", "IO-7", None)
        await ask("reader", "a", "unseen", [1, 0])
        await ask("lead", "a", "IO-7 and backup", [0, 1])
        await ask("lead", "b", " IO-7 ", [0])
        await ask("lead", "b", "IO-777", [])
        model.embed.side_effect = TimeoutError
        await ask("reader", "a", "backup", [1], "lexical_only")
        await ask("reader", "a", "unseen", [], "lexical_only")
        check(model.embed.await_count, 5)
        roster["teams"]["crew"]["members"] = ["lead"]
        path.write_text(json.dumps(roster))
        with patch.object(team_memory, "handbook_indexes", return_value=indexes):
            check(await app.state.reload(path, env), True)
        await ask("reader", "a", "IO-7", None)
        await ask("lead", "b", "IO-7", [0], "lexical_only")


if __name__ == "__main__":
    check(Path(h.__file__).resolve().is_relative_to(Path.cwd()), True)
    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(50))
    lexical()
    with tempfile.TemporaryDirectory() as td:
        asyncio.run(grants(Path(td)))
    print(len(observed), hashlib.sha256(json.dumps(observed, sort_keys=True).encode()).hexdigest())
