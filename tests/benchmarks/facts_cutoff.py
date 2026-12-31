"""Measure facts argument handling on isolated synthetic data, with assertions enabled."""

import asyncio
import json
import os
import sys
from contextlib import chdir, closing, redirect_stderr, redirect_stdout
from datetime import UTC, datetime, timedelta
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from mcp.shared.memory import create_connected_server_and_client_session

from morgan_brain import composition
from morgan_brain.config import settings_for
from morgan_brain.memory.gate import MemoryGate
from morgan_brain.models import Memory, TemporalFact
from morgan_brain.surfaces.cli.__main__ import main
from morgan_brain.surfaces.mcp_server import build_server

T = datetime(2025, 1, 1, tzinfo=UTC)
U = timedelta(microseconds=1)
LEFT = "2025-01-01T05:44:59.999999+05:45"
RIGHT = "2024-12-31T20:30:00-03:30"
CASES = [
    (None, {}, "new fm"),
    ("2024-12-31T23:59:59.999997Z", {}, ""),
    ("2024-12-31T23:59:59.999998Z", {}, "old fa"),
    (LEFT, {}, "old fb"),
    (RIGHT, {}, "new"),
    ("2025-01-01T00:00:00.000001Z", {}, "new fm"),
    (LEFT, {"subject": "status"}, "old"),
    (RIGHT, {"subject": "fb"}, ""),
    (LEFT, {"all_projects": True}, "old fb other"),
    ("", {}, None),
    ("2025-01-01T00:00:00", {}, None),
    ("invalid", {}, None),
]
opens = []


async def seed(gate, reverse):
    for i, (key, parents) in enumerate(zip("abcm", ["", "a", "a", "bc"], strict=True)):
        await gate.store(
            Memory(
                id=key,
                content=key,
                user_id="u",
                project="p",
                author_id="u",
                source="user_stated",
                created_at=T + (i - 2) * U,
                revises_event_ids=list(parents),
            )
        )
    rows = [["fa", "fb", "fm"], ["old", "new"], ["other", "guest"]]
    for keys in reversed(rows) if reverse else rows:
        for key in keys:
            links = [key[-1]] if key.startswith("f") else []
            fact = TemporalFact(
                id=key,
                subject=key if links else "status",
                predicate="is",
                user_id="v" if key == "guest" else "u",
                object=key,
                project="q" if key == "other" else "p",
                support_event_ids=links,
                source="agent_inferred" if links else "user_stated",
            )
            offset = {"fb": -1, "fm": 1, "new": 0}.get(key, -2)
            await gate.upsert_fact(fact, now=T + offset * U)


def cli(options):
    args = ["facts", "--json"]
    for k, v in options.items():
        args.append("--" + k.replace("_", "-"))
        if v is not True:
            args.append(v)
    out, err = StringIO(), StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        try:
            status = main(args)
        except SystemExit as exc:
            status = exc.code
    return status, json.loads(out.getvalue() or "{}"), err.getvalue().splitlines()[-1:]


async def observe(client, surface, options):
    opens.clear()
    with patch.object(
        MemoryGate, "current_facts", autospec=True, side_effect=MemoryGate.current_facts
    ) as calls:
        if surface == "cli":
            code, data, errors = await asyncio.to_thread(cli, options)
        else:
            result = await client.call_tool("facts", options)
            code, data = int(result.isError), result.structuredContent or {}
            errors = [result.content[0].text] if code else []
    error = (data.get("error") or next(iter(errors), "")) if code else ""
    return code, data, error, calls


async def check_case(client, gate, advertised, index):
    stamp, filters, expected = CASES[index]
    options = {"project": "p", **filters}
    if stamp is not None:
        options["effective_at"] = stamp
    if expected is not None:
        at = datetime.fromisoformat(stamp) if stamp else None
        facts = await gate.current_facts(user_id="u", project="p", effective_at=at, **filters)
        assert sorted(f.id for f in facts) == sorted(expected.split())
    for surface in ("cli", "mcp"):
        code, data, error, calls = await observe(client, surface, options)
        ids = sorted(f["id"] for f in data.get("facts", []))
        print(index, surface, code, ids, len(opens), calls.await_count, error)
        if stamp is not None and not advertised:
            continue  # Record how the baseline handles a time argument that it does not advertise.
        if expected is None:
            assert code and "timezone" in error and not ids and not opens and not calls.called
            continue
        assert not code and ids == sorted(expected.split())
        assert len(opens) == calls.await_count == 1
        assert calls.call_args.kwargs.get("effective_at") == at
        if stamp is None:
            assert "effective_at" not in data
        else:
            assert data["effective_at"] == at.isoformat()
        assert data["project"] == "p" and data["all_projects"] == filters.get("all_projects", False)
        for row in data["facts"]:
            state = "current" if row["id"].startswith("f") else "intrinsic"
            assert row["support_state"] == state


async def run(reverse):
    ctx = composition.build_memory_context(settings_for("cli"))
    with closing(ctx.conn):
        await seed(ctx.gate, reverse)
        generation = ctx.gate.data_version()
        async with create_connected_server_and_client_session(build_server().mcp) as client:
            tool = next(t for t in (await client.list_tools()).tools if t.name == "facts")
            advertised = "effective_at" in tool.inputSchema["properties"]
            assert tool.annotations.readOnlyHint
            print("reverse", reverse, "advertised", advertised)
            for index in range(len(CASES)):
                await check_case(client, ctx.gate, advertised, index)
        assert generation == ctx.gate.data_version()


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    assert Path(composition.__file__).resolve().is_relative_to(Path.cwd())
    sys.addaudithook(
        lambda event, args: opens.append(event) if event == "sqlite3.connect" else None
    )
    with TemporaryDirectory(prefix="facts-cutoff-") as root, chdir(root):
        os.environ.update(
            HOME=root,
            XDG_CONFIG_HOME=root,
            MORGAN_EMBEDDING_BACKEND="none",
            MORGAN_OWNER_USER_ID="u",
        )
        for reverse in (False, True):
            os.environ["MORGAN_DATA_DIR"] = str(Path(root) / str(reverse))
            asyncio.run(run(reverse))
