"""Independent ASGI acceptance controls for S. Run inside the requested source tree."""

import asyncio
import hashlib
import json
import secrets
import shutil
import sqlite3
import sys
import tempfile
from contextlib import ExitStack, closing, nullcontext
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import httpx
import structlog
from morgan_brain.memory import module
from morgan_brain.memory.gate import MemoryGate
from morgan_brain.models import Memory
from morgan_brain.surfaces import team_storage
from morgan_brain.surfaces.team_memory import TeamMemory, build_team_app


def require(ok, check):
    if not ok:
        raise AssertionError(check)


require(Path(team_storage.__file__).resolve().is_relative_to(Path.cwd()), "wrong checkout")
require(sys.argv[1] in ("main", "one"), "expected main or one")
baseline = sys.argv[1] == "main"
structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(50))
spaces = "new empty appid version partial private side busy absent retired wrong foreign failure race portable".split()
refused = (503, {"error": "team_store_unavailable"})
observations = []
counts = {}


async def run(tmp):
    token = secrets.token_urlsafe(32)
    cfg = tmp / "team.json"
    root = tmp / "deployment"
    cfg.write_text(
        json.dumps(
            dict(
                version=1,
                data_dir=str(root),
                spaces=spaces,
                agents={
                    "reader": dict(
                        token_env="MORGAN_TEAM_KEY_READER",
                        grants={s: ["read", "write"] for s in spaces},
                    )
                },
            )
        )
    )
    service = TeamMemory.from_file(cfg, {"MORGAN_TEAM_KEY_READER": token})
    store = service.storage
    transport = httpx.ASGITransport(app=build_team_app(service))
    async with httpx.AsyncClient(
        transport=transport, base_url="http://team", headers={"Authorization": "Bearer " + token}
    ) as client:

        async def seed(s):
            r = await client.post(f"/v1/spaces/{s}/remember", json={"text": "Synthetic " + s})
            require(r.status_code == 201, "seed response")
            return r.json()["memory_id"]

        async def request(s, label, expected=refused, ids=None, portable=False):
            opened = []
            traces = []
            original = sqlite3.connect

            def track(*args, **kwargs):
                require(
                    kwargs.get("uri") and str(args[0]).endswith("?mode=ro"), "read-only SQLite URI"
                )
                c = original(*args, **kwargs)
                opened.append(c)
                c.set_trace_callback(traces.append)
                return c

            ledger = root / "spaces.json"
            before = ledger.read_bytes()
            with patch.object(sqlite3, "connect", track):
                response = await client.post(
                    f"/v1/spaces/{s}/evidence",
                    json={"ids": ids or ["missing"], "portable_namespace": portable},
                )
            for c in opened:
                try:
                    c.execute("SELECT 1")
                except sqlite3.ProgrammingError as e:
                    require("closed" in str(e), "exception on closed connection")
                else:
                    raise AssertionError("unclosed " + label)
            require(all(("quick_check" not in q.lower() for q in traces)), "unexpected full scan")
            require(
                before == ledger.read_bytes() or label == "retire-during-read", "ledger changed"
            )
            counts[label] = len(opened)
            actual = (response.status_code, response.json())
            if expected is not None:
                require(actual == expected, "unexpected status or content")
                observations.append((label, actual))
            else:
                require(response.status_code == 200, "read failed")
            return actual[1]

        for s in ["new", "empty"]:
            path = store.path(s)
            if s == "empty":
                store.create(s)
                before = path.read_bytes()
            await request(s, s, (200, {"space": s, "records": [], "missing_ids": ["missing"]}))
            await request(s, s + "-portable", portable=True)
            if s == "empty":
                require(
                    before == path.read_bytes()
                    and (not any((p.exists() for p in team_storage.sidecars(path)))),
                    "provisioned database changed",
                )
            else:
                require(not path.exists(), "new space created")
        for s, sql in [
            ("appid", "PRAGMA application_id=9"),
            ("version", "PRAGMA user_version=1"),
            ("partial", "CREATE TABLE memories(id TEXT)"),
        ]:
            p = store.create(s)
            with closing(sqlite3.connect(p)) as c:
                c.execute(sql)
            before = p.read_bytes()
            await request(s, s)
            require(before == p.read_bytes(), "malformed database changed")
        for s in ["private", "side"]:
            p = store.create(s)
            check = p if s == "private" else p.with_name("morgan.db-journal")
            if s == "side":
                check.touch(mode=0o600)
            check.chmod(0o640)
            try:
                await request(s, s)
            finally:
                check.chmod(0o600)
            require(counts[s] == 0, "file privacy check")
        p = store.create("busy")
        with closing(sqlite3.connect(p)) as c:
            c.execute("BEGIN EXCLUSIVE")
            try:
                await request("busy", "busy")
            finally:
                c.rollback()
        await request(
            "busy", "released", (200, {"space": "busy", "records": [], "missing_ids": ["missing"]})
        )
        p = store.create("absent")
        p.rename(p.with_name("parked.db"))
        await request("absent", "absent")
        require(not p.exists(), "missing database recreated")
        store.create("retired")
        store.retire("retired")
        await request("retired", "retired")
        alt = team_storage.TeamStorage.prepare(tmp / "other", frozenset(["foreign"]))
        for s, source in [("wrong", store.path("empty")), ("foreign", alt.create("foreign"))]:
            p = store.create(s)
            p.rename(p.with_name("parked.db"))
            shutil.copy2(source, p)
            await request(s, s)

        mid = await seed("failure")
        called = []

        async def injected(*a, **kw):
            called.append(1)
            raise sqlite3.OperationalError("synthetic interruption")

        with patch.object(MemoryGate, "evidence", injected):
            await request("failure", "error", ids=[mid])
        require(called == [1], "failure injection")
        require(
            (await request("failure", "retry", None, [mid]))["records"][0]["text"]
            == "Synthetic failure",
            "read after failure",
        )
        require(counts["retry"] == (3 if baseline else 1), "retry connections")

        mid = await seed("portable")
        identity = team_storage._identity
        hits = []

        def retiring(conn, s):
            found = identity(conn, s)
            if not hits:
                store.retire(s)
            hits.append(1)
            return found

        with patch.object(team_storage, "_identity", retiring):
            await request("portable", "retire-during-read", ids=[mid], portable=True)
        require(hits and "portable" in store.retired(), "ledger retirement")

        await seed("race")
        ctx = service._open("race", reading=False)
        with closing(ctx.conn), ExitStack() as pending:
            require(ctx.conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal", "WAL fixture")
            # Stage the write only after Gate preparation, release its real commit at identity.
            original_write = module.write_transaction

            def hold(c):
                if c is ctx.conn and not c.in_transaction:
                    return nullcontext(pending.enter_context(original_write(c)))
                return original_write(c)

            with patch.object(module, "write_transaction", hold):
                await ctx.gate.store(
                    Memory(
                        id="just-committed",
                        user_id="team",
                        project="race",
                        source="user_stated",
                        effective_at=datetime(2025, 1, 1, tzinfo=UTC),
                        author_id="reader",
                        scope="shared",
                        content="Synthetic later",
                    )
                )
            require(ctx.conn.in_transaction, "writer staging")
            snapshots = []

            def publish(conn, space):
                found = identity(conn, space)
                snapshots.append(conn.in_transaction)
                if len(snapshots) == 1:
                    pending.close()
                return found

            ids = ["just-committed"]
            with patch.object(team_storage, "_identity", publish):
                race = await request("race", "race", None, ids)
            require(snapshots and (not ctx.conn.in_transaction), "writer commit")
            again = await request("race", "following", None, ids)
            require(
                again["records"][0]["text"] == "Synthetic later" and (not again["missing_ids"]),
                "next read visibility",
            )
            if baseline:
                require(race == again, "baseline visibility")
            else:
                require(
                    snapshots[0] and race == {"space": "race", "records": [], "missing_ids": ids},
                    "pinned read visibility",
                )
            print(
                "transaction at identity",
                snapshots,
                "concurrent commit visible on same request",
                bool(race["records"]),
            )
    require(counts["new"] == counts["new-portable"] == 0, "new space opens")
    require(
        counts["empty"] == counts["empty-portable"] == (2 if baseline else 1), "provisioned opens"
    )
    if not baseline:
        require(all((n <= 1 for n in counts.values())), "extra SQLite connection")
    print("connection counts", counts)
    digest = hashlib.sha256(json.dumps(observations, sort_keys=True).encode()).hexdigest()
    require(
        digest == "79db3b4f3418c4767ca3b5918ba9b5d58b91718711ee2b8f0d43f127ee316fc6",
        "fixed response digest",
    )
    print(len(observations), "fixed responses", digest)


with tempfile.TemporaryDirectory() as td:
    asyncio.run(run(Path(td)))
